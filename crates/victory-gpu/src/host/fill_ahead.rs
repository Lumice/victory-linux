use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Fills are looked up by the 64 KiB of title memory they read.
const PIECE: usize = 1 << 16;
/// A fill is checked against flights that land this many frames after
/// it at most (flights are settled at 256 lists in the air, and by
/// every present that waits).
const KEEP: u64 = 16;
/// Pieces held back (fills reading them wait) before all fills wait.
const HELD_MAX: usize = 8;

/// More than `HELD_MAX` pieces had a miss: every fill waits.
static WAIT: AtomicBool = AtomicBool::new(false);
/// Whether `HELD` has any piece (a cheap look before the lock).
static ANY_HELD: AtomicBool = AtomicBool::new(false);
/// The pieces where a flight changed bytes a fill had read ahead of
/// it: fills that read them wait.
static HELD: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// Since the last frame line: fills that read ahead; landings' writes
/// that touched one's piece. Since the start: fills that read bytes a
/// flight then changed; fills not compared because the title had
/// rewritten their bytes since.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The fingerprint of the title memory a fill reads.
fn print(src: usize, len: usize) -> u64 {
    crate::texture::fingerprint(src as u64, len as u64)
}

#[derive(Default)]
struct Piece {
    /// The frame its old fills were last dropped in.
    pruned: u64,
    /// From, to, frame, and the number of the last submission started
    /// when it read: the flights in the air then have that number or
    /// a lower one, and only their writes can be ones it missed; and
    /// the fingerprint of the bytes it read.
    fills: Vec<(usize, usize, u64, u64, u64)>,
}

/// The lowest submission number among the flights the landing thread
/// is landing now; 0: not known (a landing by another way), and then
/// every write counts. (Run 211: a read of frame 1381 was taken for
/// missed because shaders wrote the same 80 bytes in frame 1397, in a
/// flight sent sixteen frames after it.)
static LANDING: AtomicU64 = AtomicU64::new(0);

pub(super) fn landing(first: u64) {
    LANDING.store(first, Relaxed);
}

static READ: Mutex<Option<HashMap<usize, Piece>>> = Mutex::new(None);

/// Whether a fill of `len` bytes at `src` may read ahead of flights.
pub(super) fn on(src: usize, len: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_FILL_WAIT").is_none_or(|v| v != "1")) || WAIT.load(Relaxed) {
        return false;
    }
    if len == 0 || !ANY_HELD.load(Relaxed) {
        return true;
    }
    let held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(held) = held.as_ref() else { return true };
    !(src / PIECE..=(src + len - 1) / PIECE).any(|piece| held.contains(&piece))
}

/// Fills that read `[from, to)` wait from now on (or every fill, past
/// `HELD_MAX` pieces). True the first time anything is held.
fn hold(from: usize, to: usize) -> bool {
    let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
    let held = held.get_or_insert_with(HashSet::new);
    let first = held.is_empty();
    held.extend(from / PIECE..=(to - 1) / PIECE);
    ANY_HELD.store(true, Relaxed);
    if held.len() > HELD_MAX && !WAIT.swap(true, Relaxed) {
        tracing::warn!(
            "fills of upload memory read ahead of flights that changed their bytes in {} pieces of 64 KiB: every fill \
             waits for flights again from here on, as with VICTORY_FILL_WAIT=1",
            held.len()
        );
    }
    first
}

/// A fill reads `len` bytes at `src` ahead of flights that may write
/// them.
pub(super) fn read(src: usize, len: usize) {
    if len == 0 {
        return;
    }
    COUNT[0].fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let print = print(src, len);
    let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
    let map = read.get_or_insert_with(HashMap::new);
    for piece in src / PIECE..=(src + len - 1) / PIECE {
        let p = map.entry(piece).or_default();
        if p.pruned != frame {
            p.pruned = frame;
            p.fills.retain(|f| f.2 + KEEP >= frame);
        }
        p.fills.push((src, src + len, frame, super::STARTED.load(Relaxed), print));
    }
}

/// A landing is about to put `new` into title memory at `at`: bytes
/// shaders wrote, merged into the title's.
pub(crate) fn wrote(at: usize, new: &[u8]) {
    if new.is_empty() || WAIT.load(Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    let landing = LANDING.load(Relaxed);
    let mut hits: Vec<(usize, usize, u64, u64)> = {
        let read = READ.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = read.as_ref() else { return };
        let end = at + new.len();
        (at / PIECE..=(end - 1) / PIECE)
            .filter_map(|piece| map.get(&piece))
            .flat_map(|p| p.fills.iter().copied())
            .filter(|f| f.0 < end && f.1 > at && f.2 + KEEP >= frame && (landing == 0 || landing <= f.3))
            .map(|f| (f.0, f.1, f.2, f.4))
            .collect()
    };
    if hits.is_empty() {
        return;
    }
    // A fill that spans pieces is kept in each of them.
    hits.sort_unstable();
    hits.dedup();
    COUNT[1].fetch_add(1, Relaxed);
    let mut now = Vec::new();
    for (from, to, read_in, print_then) in hits {
        // The title rewrote the bytes since the fill (or a landing before
        // this one did, and was compared then): what is there now is not
        // what the fill read, so it cannot tell a miss.
        if print(from, to - from) != print_then {
            COUNT[3].fetch_add(1, Relaxed);
            continue;
        }
        let (a, b) = (from.max(at), to.min(at + new.len()));
        now.clear();
        now.resize(b - a, 0);
        // Title memory as it is: what the fill read. Not there: nothing
        // to say.
        if !super::read_into(a as *const u8, &mut now) || now[..] == new[a - at..b - at] {
            continue;
        }
        let n = COUNT[2].fetch_add(1, Relaxed) + 1;
        let first = now.iter().zip(&new[a - at..b - at]).position(|(x, y)| x != y).unwrap_or(0);
        if hold(from, to) {
            tracing::warn!(
                "a fill of upload memory read {} bytes at {from:#x} in frame {read_in} ahead of a flight whose shaders changed \
                 them (first at {:#x}, landed in frame {frame}): the lists of that submission drew with the bytes from before. \
                 Fills that read its 64 KiB wait for flights from here on; past {HELD_MAX} such pieces, every fill does \
                 ({n} such fills)",
                to - from,
                a + first
            );
        }
    }
}

/// With the frame line.
pub(super) fn line(frames: f64) {
    let [ahead, looked] = [0, 1].map(|i| COUNT[i].swap(0, Relaxed));
    if ahead == 0 && looked == 0 {
        return;
    }
    let kept = {
        let frame = crate::frame::current();
        let mut read = READ.lock().unwrap_or_else(|e| e.into_inner());
        read.as_mut().map_or(0, |map| {
            map.retain(|_, p| {
                p.fills.retain(|f| f.2 + KEEP >= frame);
                !p.fills.is_empty()
            });
            map.values().map(|p| p.fills.len()).sum::<usize>()
        })
    };
    tracing::info!(
        "fills of upload memory that read title memory flights may write, not waited for (VICTORY_FILL_WAIT=1 waits): {:.1} per \
         frame; {:.1} landings' writes per frame fell in the same 64 KiB as one and were compared with it; fills that read \
         bytes a flight then changed, since the start: {} ({} pieces of 64 KiB held back{}); fills not compared because the \
         title had rewritten their bytes since: {}; {kept} fills kept to check",
        ahead as f64 / frames,
        looked as f64 / frames,
        COUNT[2].load(Relaxed),
        HELD.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, HashSet::len),
        if WAIT.load(Relaxed) { ", every fill waits again" } else { "" },
        COUNT[3].load(Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(at: usize) -> bool {
        HELD.lock().unwrap().as_ref().is_some_and(|h| h.contains(&(at / PIECE)))
    }

    /// One test: the module's state is shared by the whole process.
    #[test]
    fn only_real_misses_hold_fills_back() {
        const LEN: usize = 480;
        // Three pieces of 64 KiB of their own, one per case.
        let mut memory = vec![0u8; 4 * PIECE];
        let start = memory.as_ptr() as usize;
        let base = start.next_multiple_of(PIECE) - start;
        let at = |i: usize| start + base + i * PIECE;
        let (rewritten, missed, same) = (at(0), at(1), at(2));
        for i in 0..3 {
            memory[base + i * PIECE..][..LEN].fill(1);
        }

        // The title rewrites the bytes after the fill, then a flight's
        // shaders land other bytes there: the fill read the 1s, nothing
        // can be said, and nothing is held back (this used to turn
        // waiting on for good).
        read(rewritten, LEN);
        memory[base..][..LEN].fill(2);
        wrote(rewritten, &[3; LEN]);
        assert!(!held(rewritten), "a rewrite by the title is not a miss");
        assert!(on(rewritten, LEN));

        // Nothing rewrote them and the shaders changed them: a miss;
        // fills of that piece wait, fills elsewhere do not.
        read(missed, LEN);
        wrote(missed, &[3; LEN]);
        assert!(held(missed), "a real miss holds its piece back");
        assert!(!on(missed, LEN));
        assert!(on(same, LEN));
        assert!(!WAIT.load(Relaxed), "one piece does not make every fill wait");

        // The shaders wrote what was there already: no miss.
        read(same, LEN);
        wrote(same, &[1; LEN]);
        assert!(!held(same));
        assert!(on(same, LEN));
    }
}
