//! Stale-copy detector (`VICTORY_STALE_CHECK=1`; off by default): a
//! diagnostic that asks, at the moment a submission is sent to the card,
//! whether the host copies of title memory it reads still hold what title
//! memory holds.
//!
//! Host copies ([`crate::shadow`]) are brought up to date by their refreshes
//! at submission, and textures ([`crate::texture`]) are detiled when their
//! memory was written. Both lean on write watching, and both leave parts
//! alone by design: buffers read through directly indexed heaps keep what
//! their first use copied, and textures read that way are not refreshed per
//! draw. A copy that is stale on some frames and current on others shows a
//! picture that flickers while the draws stay the same (the cell-window yard
//! flicker, `victory-trial/briefs/yard-flicker-next.md`).
//!
//! What it checks, only inside its time window ([`Config`]):
//! - **Read checks**, at every submission: 4 KiB blocks sampled from the
//!   ranges the submission's refreshes covered (the bytes its draws are known
//!   to read), title memory against the copy's CPU side. A copy that differs
//!   right after its own refresh is "read stale".
//! - **Hot blocks**: every block found stale once is checked again at the
//!   first submission of each frame and at every submission that refreshes
//!   its copy, so each frame gets one status per hot block (`frames.jsonl`).
//! - **Sweep**, once a frame: a rotating sample of every live copy (one 4 KiB
//!   block per 64 KiB page, the block moving each pass), bounded by bytes.
//! - **Textures**: a sampled fingerprint of the bytes each detile read
//!   (two 256-byte samples per 64 KiB page, taken from process start), against
//!   title memory now: at submissions that refresh the texture, and in the
//!   sweep for the others.
//!
//! Ranges the submission itself changes are left out: destinations of the
//! title's buffer copies run on the CPU (`Step::Copy`), ranges shaders or GPU
//! copies write (`Step::GpuWrite`, `Step::GpuCopy`) and ranges of flights not
//! copied back yet (the copy's pending ranges). A difference that is gone
//! when both sides are read again is "transient" (another thread was writing)
//! and not reported as stale.
//!
//! "Stale but fixed before use" is a hot block found stale at a submission
//! that did not read it, then found current at the next submission that
//! refreshed it. "Read stale" is a block that differs at a submission whose
//! refreshes covered it. A block of a copy no submission refreshes (read
//! through a heap) shows only frame-start statuses, with its copy's last
//! refresh frame.
//!
//! shortcut: the card's side of copies in VRAM is not read back: what is
//! compared is the CPU side, which `Host::card_before` sends up in full
//! before every submission. Pipelines are named by the draw or dispatch
//! recorded last on the thread that asked for the refresh (refreshes asked
//! while binding, before the draw, go to the previous draw's pipeline).
//!
//! Output (`VICTORY_STALE_OUT`, default `Z:\out\stale` = `runs/<id>/stale/`):
//! `frames.jsonl` (one line per presented frame in the window), `hot.json`
//! (the hot blocks and textures with their counters, rewritten every 5 s and
//! at the end), and a summary line in the console every 5 s.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// The unit compared.
pub(crate) const BLOCK: usize = 4096;
/// The write watch's page, and the fingerprint's.
const PAGE: usize = 64 << 10;
/// Bytes of one fingerprint sample.
const SAMPLE: usize = 256;

/// Settings, from the environment.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Config {
    /// The window, in milliseconds of `crate::host::now_ms` (the time base
    /// of `VICTORY_SHOT_AT`).
    pub(crate) from_ms: u64,
    pub(crate) until_ms: u64,
    /// Blocks the read checks may compare per submission and per frame.
    pub(crate) read_blocks: usize,
    pub(crate) read_blocks_frame: usize,
    /// Blocks the sweep compares per frame.
    pub(crate) sweep_blocks: usize,
    /// Most hot blocks and hot textures tracked.
    pub(crate) hot_max: usize,
    pub(crate) tex_hot_max: usize,
    /// Fingerprint samples the texture checks may read per submission, and
    /// the texture sweep per frame.
    pub(crate) tex_samples: usize,
    pub(crate) tex_sweep_samples: usize,
    /// `VICTORY_STALE_PIPELINES`: only refreshes asked under these pipelines
    /// (16/32-hex pipeline or stage hashes) count as reads, and the sweep
    /// looks only at copies they read. Empty: all.
    pub(crate) pipelines: Vec<String>,
    /// Most events written per frame line.
    pub(crate) events_frame: usize,
}

impl Config {
    /// From `get` (the environment), `None` unless `VICTORY_STALE_CHECK=1`.
    pub(crate) fn parse(get: impl Fn(&str) -> Option<String>) -> Option<Config> {
        if get("VICTORY_STALE_CHECK").as_deref().map(str::trim) != Some("1") {
            return None;
        }
        let num = |key: &str, default: f64| -> f64 {
            get(key)
                .and_then(|v| v.trim().trim_end_matches(['s', 'S']).parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(default)
        };
        let from = num("VICTORY_STALE_FROM", 240.0);
        let secs = num("VICTORY_STALE_SECS", 60.0);
        let count = |key: &str, default: usize| num(key, default as f64) as usize;
        let pipelines = get("VICTORY_STALE_PIPELINES")
            .map(|v| {
                v.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace())
                    .map(str::trim)
                    .filter(|h| {
                        (h.len() == 16 || h.len() == 32) && h.bytes().all(|b| b.is_ascii_hexdigit())
                    })
                    .map(str::to_ascii_lowercase)
                    .collect()
            })
            .unwrap_or_default();
        let read_mb = num("VICTORY_STALE_READ_MB", 2.0);
        Some(Config {
            from_ms: (from * 1000.0) as u64,
            until_ms: ((from + secs) * 1000.0) as u64,
            read_blocks: ((read_mb * 1024.0 * 1024.0) as usize / BLOCK).max(1),
            read_blocks_frame: ((num("VICTORY_STALE_READ_FRAME_MB", 8.0) * 1024.0 * 1024.0)
                as usize
                / BLOCK)
                .max(1),
            sweep_blocks: ((num("VICTORY_STALE_SWEEP_MB", 8.0) * 1024.0 * 1024.0) as usize
                / BLOCK)
                .max(1),
            hot_max: count("VICTORY_STALE_HOT", 256).max(1),
            tex_hot_max: count("VICTORY_STALE_TEX_HOT", 64).max(1),
            tex_samples: count("VICTORY_STALE_TEX_SAMPLES", 4096).max(1),
            tex_sweep_samples: count("VICTORY_STALE_TEX_SWEEP_SAMPLES", 8192).max(1),
            pipelines,
            events_frame: count("VICTORY_STALE_EVENTS", 48),
        })
    }

    /// Whether `ms` lies in the window.
    pub(crate) fn inside(&self, ms: u64) -> bool {
        ms >= self.from_ms && ms < self.until_ms
    }

    /// Whether pipelines are named for refreshes at `ms`: from 2 s before
    /// the window, so its first frames know who reads what.
    pub(crate) fn attributes(&self, ms: u64) -> bool {
        ms + 2000 >= self.from_ms && ms < self.until_ms
    }
}

/// Bytes that differ between two slices of the same length.
pub(crate) fn count_diff(a: &[u8], b: &[u8]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    let mut n = 0;
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        let d = u64::from_ne_bytes(x.try_into().unwrap_or([0; 8]))
            ^ u64::from_ne_bytes(y.try_into().unwrap_or([0; 8]));
        if d != 0 {
            // A byte differs when any of its bits does.
            let mut m = d;
            m |= m >> 4;
            m |= m >> 2;
            m |= m >> 1;
            n += (m & 0x0101_0101_0101_0101).count_ones() as usize;
        }
    }
    n + ra.iter().zip(rb).filter(|(x, y)| x != y).count()
}

/// `[from, to)` cut into pieces inside 4 KiB blocks, leaving out every
/// range of `skip` (each `[a, b)`, in any order).
pub(crate) fn pieces(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = from;
    while at < to {
        let end = ((at / BLOCK + 1) * BLOCK).min(to);
        // The block's part outside `skip`: [at, end) minus the ranges.
        let mut parts = vec![(at, end)];
        for &(a, b) in skip {
            if b <= at || a >= end {
                continue;
            }
            let mut next = Vec::with_capacity(parts.len() + 1);
            for (x, y) in parts {
                if b <= x || a >= y {
                    next.push((x, y));
                    continue;
                }
                if a > x {
                    next.push((x, a));
                }
                if b < y {
                    next.push((b, y));
                }
            }
            parts = next;
        }
        out.extend(parts.into_iter().filter(|(x, y)| y > x));
        at = end;
    }
    out
}

/// Which of `n` pieces a read check takes with room for `room`: all when
/// they fit, else the first, the last and `room - 2` spread evenly, moved
/// along by `turn` so that later submissions take others.
pub(crate) fn pick(n: usize, room: usize, turn: usize) -> Vec<usize> {
    if n <= room {
        return (0..n).collect();
    }
    match room {
        0 => Vec::new(),
        1 => vec![turn % n],
        _ => {
            let mut out = vec![0, n - 1];
            let middle = room - 2;
            if middle > 0 && n > 2 {
                let inner = n - 2;
                let step = inner as f64 / middle as f64;
                let shift = turn % inner.max(1);
                for k in 0..middle {
                    let i = 1 + (((k as f64 * step) as usize + shift) % inner);
                    if !out.contains(&i) {
                        out.push(i);
                    }
                }
            }
            out.sort_unstable();
            out
        }
    }
}

/// Where the fingerprint of `len` bytes samples: two [`SAMPLE`]-byte
/// stretches per 64 KiB page (its start and its middle), cut to `len`.
pub(crate) fn print_spots(len: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut page = 0;
    while page < len {
        let end = (page + PAGE).min(len);
        for at in [page, page + (end - page) / 2] {
            let to = (at + SAMPLE).min(end);
            if to > at && out.last().is_none_or(|&(_, e)| e <= at) {
                out.push((at, to));
            }
        }
        page += PAGE;
    }
    out
}

/// A cheap 32-bit hash of a sample (FNV-1a over words).
pub(crate) fn sample_hash(bytes: &[u8]) -> u32 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let words = bytes.chunks_exact(8);
    let rest = words.remainder();
    for w in words {
        h ^= u64::from_ne_bytes(w.try_into().unwrap_or([0; 8]));
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in rest {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (h ^ (h >> 32)) as u32
}

/// The fingerprint of `bytes` (one hash per spot of [`print_spots`]).
pub(crate) fn fingerprint(bytes: &[u8]) -> Vec<u32> {
    print_spots(bytes.len())
        .into_iter()
        .map(|(a, b)| sample_hash(&bytes[a..b]))
        .collect()
}

/// The fingerprint of `len` bytes read through `read(offset, room)`, and
/// how many spots could not be read (`read` false: the spot is `u32::MAX`,
/// which [`print_diff`] leaves out).
pub(crate) fn fingerprint_with(
    len: usize,
    mut read: impl FnMut(usize, &mut [u8]) -> bool,
) -> (Vec<u32>, usize) {
    let mut room = [0u8; SAMPLE];
    let mut unread = 0;
    let print = print_spots(len)
        .into_iter()
        .map(|(a, b)| {
            let room = &mut room[..b - a];
            if read(a, room) {
                sample_hash(room)
            } else {
                unread += 1;
                u32::MAX
            }
        })
        .collect();
    (print, unread)
}

/// The 64 KiB pages whose fingerprint spots differ (unreadable spots on
/// either side are left out), as page numbers.
pub(crate) fn print_diff(was: &[u32], now: &[u32], len: usize) -> Vec<usize> {
    let spots = print_spots(len);
    let mut pages: Vec<usize> = Vec::new();
    for ((&(at, _), &a), &b) in spots.iter().zip(was).zip(now) {
        if a != b && a != u32::MAX && b != u32::MAX {
            let page = at / PAGE;
            if pages.last() != Some(&page) {
                pages.push(page);
            }
        }
    }
    pages
}

/// What a hot block or texture showed in a frame, by precedence (a later
/// variant replaces an earlier one).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Seen {
    /// Not checked in the frame.
    Unchecked,
    /// The copy is gone or its memory could not be read.
    Gone,
    /// Current, at a check where the submission did not read it.
    Fresh,
    /// Current at a submission that read it.
    ReadFresh,
    /// Stale at a check where the submission did not read it.
    Stale,
    /// Stale at a submission that read it.
    ReadStale,
}

impl Seen {
    pub(crate) fn letter(self) -> char {
        match self {
            Seen::Unchecked => '-',
            Seen::Gone => 'x',
            Seen::Fresh => '.',
            Seen::ReadFresh => 'r',
            Seen::Stale => 's',
            Seen::ReadStale => 'R',
        }
    }

    pub(crate) fn of(stale: bool, read: bool) -> Seen {
        match (stale, read) {
            (false, false) => Seen::Fresh,
            (false, true) => Seen::ReadFresh,
            (true, false) => Seen::Stale,
            (true, true) => Seen::ReadStale,
        }
    }

    pub(crate) fn stale(self) -> bool {
        matches!(self, Seen::Stale | Seen::ReadStale)
    }
}

/// Counters of one hot block or texture.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pub(crate) first_stale_frame: u64,
    pub(crate) last_stale_frame: u64,
    pub(crate) checks: u64,
    pub(crate) stale_unread: u64,
    pub(crate) stale_read: u64,
    pub(crate) fresh: u64,
    /// Stale at a check that did not read it, then current at the next
    /// check that did: "stale but fixed before use".
    pub(crate) fixed_before_use: u64,
    /// The most bytes (or texture pages) found differing at once.
    pub(crate) most: usize,
    /// Frames with any stale check, and frames checked at all.
    pub(crate) frames_stale: u64,
    pub(crate) frames_checked: u64,
    /// The last check's outcome, and this frame's.
    pub(crate) last: Option<Seen>,
    pub(crate) now: Option<Seen>,
}

impl Tally {
    /// One check in `frame`.
    pub(crate) fn note(&mut self, frame: u64, stale: bool, read: bool, differing: usize) {
        self.checks += 1;
        if stale {
            if self.first_stale_frame == 0 {
                self.first_stale_frame = frame;
            }
            self.last_stale_frame = frame;
            self.most = self.most.max(differing);
            if read {
                self.stale_read += 1;
            } else {
                self.stale_unread += 1;
            }
        } else {
            self.fresh += 1;
            if read && self.last == Some(Seen::Stale) {
                self.fixed_before_use += 1;
            }
        }
        let seen = Seen::of(stale, read);
        self.last = Some(seen);
        self.now = Some(self.now.map_or(seen, |n| n.max(seen)));
    }

    /// The copy or memory is gone or unreadable at a check in this frame.
    pub(crate) fn gone(&mut self) {
        self.now = Some(self.now.map_or(Seen::Gone, |n| n.max(Seen::Gone)));
    }

    /// Ends the frame: its letter.
    pub(crate) fn end_frame(&mut self) -> char {
        let now = self.now.take().unwrap_or(Seen::Unchecked);
        if now != Seen::Unchecked && now != Seen::Gone {
            self.frames_checked += 1;
            if now.stale() {
                self.frames_stale += 1;
            }
        }
        now.letter()
    }
}

/// Totals of the checks, for the summary lines.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Totals {
    pub(crate) submissions: u64,
    pub(crate) read_blocks: u64,
    pub(crate) read_stale: u64,
    pub(crate) hot_checks: u64,
    pub(crate) hot_stale: u64,
    pub(crate) sweep_blocks: u64,
    pub(crate) sweep_stale: u64,
    pub(crate) transient: u64,
    pub(crate) unreadable: u64,
    pub(crate) tex_checks: u64,
    pub(crate) tex_read_stale: u64,
    pub(crate) tex_sweep_checks: u64,
    pub(crate) tex_sweep_stale: u64,
    pub(crate) bytes_compared: u64,
    pub(crate) us: u64,
    pub(crate) frames: u64,
}

impl Totals {
    fn add(&mut self, o: &Totals) {
        self.submissions += o.submissions;
        self.read_blocks += o.read_blocks;
        self.read_stale += o.read_stale;
        self.hot_checks += o.hot_checks;
        self.hot_stale += o.hot_stale;
        self.sweep_blocks += o.sweep_blocks;
        self.sweep_stale += o.sweep_stale;
        self.transient += o.transient;
        self.unreadable += o.unreadable;
        self.tex_checks += o.tex_checks;
        self.tex_read_stale += o.tex_read_stale;
        self.tex_sweep_checks += o.tex_sweep_checks;
        self.tex_sweep_stale += o.tex_sweep_stale;
        self.bytes_compared += o.bytes_compared;
        self.us += o.us;
        self.frames += o.frames;
    }
}

/// Escapes a string for a JSON string literal.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The settings, once.
pub(crate) fn config() -> Option<&'static Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let config = Config::parse(|k| std::env::var(k).ok());
            if let Some(c) = &config {
                tracing::info!(
                    from_s = c.from_ms as f64 / 1000.0,
                    until_s = c.until_ms as f64 / 1000.0,
                    read_mb_per_submission = (c.read_blocks * BLOCK) >> 20,
                    read_mb_per_frame = (c.read_blocks_frame * BLOCK) >> 20,
                    sweep_mb_per_frame = (c.sweep_blocks * BLOCK) >> 20,
                    hot = c.hot_max,
                    pipelines = c.pipelines.len(),
                    "stale-copy detector on (VICTORY_STALE_CHECK=1): copies and textures are compared with title memory \
                     at each submission inside the window; output in stale/"
                );
            }
            config
        })
        .as_ref()
}

/// Whether the detector is on at all.
pub(crate) fn on() -> bool {
    config().is_some()
}

/// Inside the window (set at each present).
static WINDOW: AtomicBool = AtomicBool::new(false);
/// Pipelines are noted for refreshes (set at each present).
static ATTRIBUTING: AtomicBool = AtomicBool::new(false);
/// The frame being recorded (the last present's number + 1).
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether refreshes should name their pipelines now.
pub(crate) fn attributing() -> bool {
    ATTRIBUTING.load(Relaxed)
}

/// Whether the checks run now.
pub(crate) fn checking() -> bool {
    WINDOW.load(Relaxed)
}

#[cfg(windows)]
pub(crate) use glue::*;

#[cfg(windows)]
mod glue {
    use std::collections::{HashMap, HashSet};
    use std::io::Write as _;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{Arc, Mutex, Weak};

    use super::*;
    use crate::object::This;
    use crate::shadow::Shadow;

    thread_local! {
        /// The pipeline of the draw or dispatch this thread recorded last.
        static CURRENT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The pipelines this thread has seen named ([`Readers::names`]).
        static NAMED: std::cell::RefCell<HashSet<usize>> = std::cell::RefCell::new(HashSet::new());
    }

    /// A draw or dispatch of `pipeline` is being recorded on this thread.
    /// It is named here, while it is surely alive: a refresh asked later
    /// may come long after (shortcut: a pipeline let go and another made
    /// at its address keeps the first one's name).
    pub(crate) fn note_pipeline(pipeline: This) {
        if !attributing() {
            return;
        }
        let at = pipeline as usize;
        CURRENT.set(at);
        if NAMED.with_borrow(|n| n.contains(&at)) {
            return;
        }
        let Some(config) = config() else { return };
        {
            let mut guard = READERS.lock().unwrap_or_else(|e| e.into_inner());
            let readers = guard.get_or_insert_with(Readers::default);
            readers.names.entry(at).or_insert_with(|| {
                let (label, hashes) = crate::pipeline::stale_label(pipeline);
                let chosen = config.pipelines.is_empty()
                    || config.pipelines.iter().any(|p| {
                        hashes
                            .iter()
                            .any(|h| h.eq_ignore_ascii_case(p) || h.starts_with(p.as_str()))
                    });
                Named { label, chosen }
            });
        }
        NAMED.with_borrow_mut(|n| n.insert(at));
    }

    /// A pipeline as the output names it, and whether
    /// `VICTORY_STALE_PIPELINES` chose it.
    struct Named {
        label: String,
        chosen: bool,
    }

    /// Who asked for refreshes of each copy: per copy number, per pipeline,
    /// the span of title memory it asked for.
    #[derive(Default)]
    struct Readers {
        by_copy: HashMap<u64, Vec<(usize, usize, usize)>>,
        names: HashMap<usize, Named>,
    }

    static READERS: Mutex<Option<Readers>> = Mutex::new(None);

    /// Most pipelines noted per copy.
    const READERS_PER_COPY: usize = 24;

    /// `shadow`'s `[address, address + len)` is to be refreshed for the
    /// draw recorded last on this thread.
    pub(crate) fn note_read(shadow: &Shadow, address: u64, len: u64) {
        if !attributing() {
            return;
        }
        let pipeline = CURRENT.get();
        let mut guard = READERS.lock().unwrap_or_else(|e| e.into_inner());
        let readers = guard.get_or_insert_with(Readers::default);
        // A refresh before any draw on this thread (or of a pipeline not
        // chosen) names no reader.
        if !readers.names.get(&pipeline).is_some_and(|n| n.chosen) {
            return;
        }
        let (from, to) = (address as usize, (address + len.max(1)) as usize);
        let list = readers.by_copy.entry(shadow.id()).or_default();
        if let Some(r) = list.iter_mut().find(|r| r.0 == pipeline) {
            r.1 = r.1.min(from);
            r.2 = r.2.max(to);
        } else if list.len() < READERS_PER_COPY {
            list.push((pipeline, from, to));
        }
    }

    /// The pipelines that asked for `[from, to)` of copy `id`, as labels.
    fn readers_of(id: u64, from: usize, to: usize) -> Vec<String> {
        let guard = READERS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(readers) = guard.as_ref() else {
            return Vec::new();
        };
        let Some(list) = readers.by_copy.get(&id) else {
            return Vec::new();
        };
        list.iter()
            .filter(|r| r.1 < to && r.2 > from)
            .filter_map(|r| readers.names.get(&r.0).map(|n| n.label.clone()))
            .collect()
    }

    /// Whether a chosen pipeline (`VICTORY_STALE_PIPELINES`) asked for any
    /// of copy `id`; always with no list.
    fn chosen_reads(id: u64) -> bool {
        let Some(config) = config() else { return false };
        if config.pipelines.is_empty() {
            return true;
        }
        READERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|r| r.by_copy.contains_key(&id))
    }

    /// A hot block.
    struct Hot {
        shadow: Weak<Shadow>,
        copy: u64,
        from: usize,
        to: usize,
        tally: Tally,
        readers: Vec<String>,
        /// The frame of its last event: one event a frame at most.
        event_frame: u64,
    }

    /// A texture whose sent bytes were found to differ.
    struct TexHot {
        staging: usize,
        memory: usize,
        len: usize,
        tally: Tally,
        last_detile_frame: u64,
    }

    /// What a detile read, for the texture checks.
    struct Print {
        memory: usize,
        len: usize,
        print: Vec<u32>,
        frame: u64,
    }

    /// Fingerprints by staging buffer (its address).
    static PRINTS: Mutex<Option<HashMap<usize, Print>>> = Mutex::new(None);
    /// Most fingerprints kept.
    const PRINTS_MOST: usize = 65_536;

    /// A texture's staging buffer at `staging` was detiled from `tiled`,
    /// title memory at `memory`.
    pub(crate) fn detiled(staging: usize, memory: usize, tiled: &[u8]) {
        if !on() {
            return;
        }
        let print = fingerprint(tiled);
        let frame = FRAME.load(Relaxed);
        let mut guard = PRINTS.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        if map.len() >= PRINTS_MOST && !map.contains_key(&staging) {
            return;
        }
        map.insert(
            staging,
            Print {
                memory,
                len: tiled.len(),
                print,
                frame,
            },
        );
    }

    /// The staging buffer at `staging` is let go.
    pub(crate) fn unstaged(staging: usize) {
        if !on() {
            return;
        }
        if let Some(map) = PRINTS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&staging);
        }
    }

    /// What a submission reads and changes, gathered by `Host::submit_with`.
    #[derive(Default)]
    pub(crate) struct Sending {
        /// Refreshed ranges (copy, address, bytes).
        pub(crate) refreshed: Vec<(Arc<Shadow>, usize, usize)>,
        /// Title memory the submission changes (absolute `[from, to)`).
        pub(crate) changed: Vec<(usize, usize)>,
        /// Textures it refreshes: (staging address, memory, bytes).
        pub(crate) textures: Vec<(usize, usize, usize)>,
    }

    #[derive(Default)]
    struct State {
        frame: u64,
        submissions_in_frame: u64,
        read_room_frame: usize,
        turn: usize,
        hot: Vec<Hot>,
        hot_at: HashMap<(u64, usize), usize>,
        tex: Vec<TexHot>,
        tex_at: HashMap<usize, usize>,
        last_refresh: HashMap<u64, u64>,
        events: Vec<String>,
        events_dropped: u64,
        sweep_due: bool,
        sweep_cursor: (u64, usize),
        sweep_pass: usize,
        tex_cursor: usize,
        period: Totals,
        total: Totals,
        last_summary_ms: u64,
        frames_file: Option<std::fs::File>,
        folder: Option<std::path::PathBuf>,
        opened: bool,
        ended: bool,
        room: Vec<u8>,
        copy_room: Vec<u8>,
    }

    static STATE: Mutex<Option<State>> = Mutex::new(None);

    fn wall_ms() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64)
    }

    /// Outcome of comparing one piece.
    enum Found {
        Fresh,
        Stale { differing: usize, moving: bool },
        Transient,
        Unreadable,
    }

    impl State {
        fn open(&mut self) {
            if self.opened {
                return;
            }
            self.opened = true;
            let folder = std::env::var_os("VICTORY_STALE_OUT")
                .filter(|v| !v.is_empty())
                .map_or_else(
                    || std::path::PathBuf::from(r"Z:\out\stale"),
                    std::path::PathBuf::from,
                );
            match std::fs::create_dir_all(&folder)
                .and_then(|()| std::fs::File::create(folder.join("frames.jsonl")))
            {
                Ok(file) => {
                    self.frames_file = Some(file);
                    self.folder = Some(folder);
                }
                Err(e) => {
                    tracing::warn!(error = %e, folder = %folder.display(), "stale-copy detector: no output folder")
                }
            }
            self.room = vec![0; BLOCK];
            self.copy_room = vec![0; BLOCK];
        }

        /// Compares `[from, to)` (inside one block) of `shadow` with title
        /// memory, reading both again if they differ.
        fn compare(&mut self, shadow: &Shadow, from: usize, to: usize) -> Found {
            let n = to - from;
            let (title, copy) = (&mut self.room[..n], &mut self.copy_room[..n]);
            if !shadow.stale_read_copy(from, copy) {
                return Found::Unreadable;
            }
            if !crate::host::read_into(from as *const u8, title) {
                return Found::Unreadable;
            }
            self.period.bytes_compared += n as u64;
            if title == copy {
                return Found::Fresh;
            }
            let first = count_diff(title, copy);
            let was = sample_hash(title);
            // Again: another thread may have been writing either side.
            if !shadow.stale_read_copy(from, copy)
                || !crate::host::read_into(from as *const u8, title)
            {
                return Found::Unreadable;
            }
            if title == copy {
                return Found::Transient;
            }
            let moving = sample_hash(title) != was;
            Found::Stale {
                differing: first.max(count_diff(title, copy)),
                moving,
            }
        }

        fn event(&mut self, text: String) {
            let most = config().map_or(0, |c| c.events_frame);
            if self.events.len() < most {
                self.events.push(text);
            } else {
                self.events_dropped += 1;
            }
        }

        /// A stale piece found by `kind` ("read", "sweep"): an event, and a
        /// hot block from now on.
        fn found_stale(
            &mut self,
            kind: &str,
            shadow: &Arc<Shadow>,
            from: usize,
            to: usize,
            differing: usize,
            moving: bool,
        ) {
            let copy = shadow.id();
            let block = from / BLOCK * BLOCK;
            let readers = readers_of(copy, from, to);
            let last_refresh = self.last_refresh.get(&copy).copied().unwrap_or(0);
            let (start, len) = shadow.span();
            let fresh = !self.hot_at.contains_key(&(copy, block));
            if let Some(&i) = self.hot_at.get(&(copy, block)) {
                if self.hot[i].event_frame == self.frame {
                    return;
                }
                self.hot[i].event_frame = self.frame;
            }
            self.event(format!(
                "{{\"kind\":{},\"copy\":{copy},\"addr\":\"{from:#x}\",\"bytes\":{},\"differing\":{differing},\"moving\":{moving},\
                 \"copy_start\":\"{start:#x}\",\"copy_bytes\":{len},\"window\":{},\"card\":{},\"gpu_written\":{},\
                 \"last_refresh_frame\":{last_refresh},\"new\":{fresh},\"pipelines\":[{}]}}",
                json_str(kind),
                to - from,
                shadow.is_window(),
                shadow.carded(),
                shadow.written(),
                readers.iter().map(|r| json_str(r)).collect::<Vec<_>>().join(",")
            ));
            if fresh && self.hot.len() < config().map_or(0, |c| c.hot_max) {
                self.hot_at.insert((copy, block), self.hot.len());
                self.hot.push(Hot {
                    shadow: Arc::downgrade(shadow),
                    copy,
                    from: block,
                    to: block + BLOCK,
                    tally: Tally::default(),
                    readers,
                    event_frame: self.frame,
                });
            }
        }

        /// Checks hot block `i`; `read`: the submission refreshes it.
        fn check_hot(&mut self, i: usize, changed: &[(usize, usize)], read: bool) {
            let frame = self.frame;
            let Some(shadow) = self.hot[i].shadow.upgrade() else {
                self.hot[i].tally.gone();
                return;
            };
            let (mut skip, from, to) = (changed.to_vec(), self.hot[i].from, self.hot[i].to);
            let (start, len) = shadow.span();
            let (from, to) = (from.max(start as usize), to.min((start + len) as usize));
            skip.extend(shadow.stale_pending());
            let mut stale = false;
            let mut differing = 0;
            let mut any = false;
            for (a, b) in pieces(from, to, &skip) {
                self.period.hot_checks += 1;
                match self.compare(&shadow, a, b) {
                    Found::Fresh => any = true,
                    Found::Transient => {
                        any = true;
                        self.period.transient += 1;
                    }
                    Found::Stale { differing: d, .. } => {
                        any = true;
                        stale = true;
                        differing += d;
                    }
                    Found::Unreadable => self.period.unreadable += 1,
                }
            }
            if !any {
                self.hot[i].tally.gone();
                return;
            }
            if stale {
                self.period.hot_stale += 1;
            }
            self.hot[i].tally.note(frame, stale, read, differing);
        }

        /// The read checks and the hot blocks of one submission.
        fn at_send(&mut self, sending: &Sending, config: &Config) {
            self.period.submissions += 1;
            self.submissions_in_frame += 1;
            let frame = self.frame;
            // Refreshed spans by copy, and the last refresh of each copy.
            let mut read_spans: HashMap<u64, Vec<(usize, usize)>> = HashMap::new();
            for (shadow, address, len) in &sending.refreshed {
                self.last_refresh.insert(shadow.id(), frame);
                read_spans
                    .entry(shadow.id())
                    .or_default()
                    .push((*address, address + len));
            }
            // 1. Read checks.
            let mut room = config.read_blocks.min(self.read_room_frame);
            let n = sending.refreshed.len();
            let turn = self.turn;
            self.turn = self.turn.wrapping_add(1);
            let mut seen: HashSet<(u64, usize)> = HashSet::new();
            for k in 0..n {
                if room == 0 {
                    break;
                }
                let (shadow, address, len) = &sending.refreshed[(k + turn) % n];
                if !config.pipelines.is_empty() && !chosen_reads(shadow.id()) {
                    continue;
                }
                let (start, span) = shadow.span();
                let (from, to) = (
                    (*address).max(start as usize),
                    (address + len).min((start + span) as usize),
                );
                let mut skip = sending.changed.clone();
                skip.extend(shadow.stale_pending());
                let all = pieces(from, to, &skip);
                // Ranges left per refresh: at least the first and last block.
                let share = (room / (n - k).max(1)).max(2).min(room);
                for i in pick(all.len(), share, turn) {
                    let (a, b) = all[i];
                    if !seen.insert((shadow.id(), a / BLOCK)) || room == 0 {
                        continue;
                    }
                    room -= 1;
                    self.read_room_frame = self.read_room_frame.saturating_sub(1);
                    self.period.read_blocks += 1;
                    match self.compare(shadow, a, b) {
                        Found::Stale { differing, moving } => {
                            self.period.read_stale += 1;
                            self.found_stale("read", shadow, a, b, differing, moving);
                        }
                        Found::Transient => self.period.transient += 1,
                        Found::Unreadable => self.period.unreadable += 1,
                        Found::Fresh => {}
                    }
                }
            }
            // 2. Hot blocks: all at the frame's first submission, the ones
            // whose copy it refreshes at the others.
            let first = self.submissions_in_frame == 1;
            for i in 0..self.hot.len() {
                let (copy, from, to) = (self.hot[i].copy, self.hot[i].from, self.hot[i].to);
                let read = read_spans
                    .get(&copy)
                    .is_some_and(|s| s.iter().any(|&(a, b)| a < to && b > from));
                if first || read {
                    self.check_hot(i, &sending.changed, read);
                }
            }
            // 3. Textures the submission refreshes.
            let mut samples = config.tex_samples;
            for &(staging, memory, len) in &sending.textures {
                if samples == 0 {
                    break;
                }
                samples = samples.saturating_sub(print_spots(len).len());
                self.check_texture(staging, memory, len, true, sending);
            }
            // 4. The sweep, once a frame.
            if self.sweep_due {
                self.sweep_due = false;
                self.sweep(config, sending);
                self.sweep_textures(config, sending);
            }
        }

        /// Compares a texture's last detile with title memory now.
        fn check_texture(
            &mut self,
            staging: usize,
            memory: usize,
            len: usize,
            read: bool,
            sending: &Sending,
        ) {
            let print = {
                let guard = PRINTS.lock().unwrap_or_else(|e| e.into_inner());
                match guard.as_ref().and_then(|m| m.get(&staging)) {
                    Some(p) if p.memory == memory && p.len == len => {
                        Some((p.print.clone(), p.frame))
                    }
                    _ => None,
                }
            };
            let Some((was, detile_frame)) = print else {
                return;
            };
            // Memory this submission's CPU copies write is not judged.
            if sending
                .changed
                .iter()
                .any(|&(a, b)| a < memory + len && b > memory)
            {
                return;
            }
            if read {
                self.period.tex_checks += 1;
            } else {
                self.period.tex_sweep_checks += 1;
            }
            let (now, unread) = fingerprint_with(len, |at, room| {
                crate::host::read_into((memory + at) as *const u8, room)
            });
            if unread == now.len() {
                if let Some(&i) = self.tex_at.get(&memory) {
                    self.tex[i].tally.gone();
                }
                return;
            }
            let pages = print_diff(&was, &now, len);
            let stale = !pages.is_empty();
            let frame = self.frame;
            if stale {
                if read {
                    self.period.tex_read_stale += 1;
                } else {
                    self.period.tex_sweep_stale += 1;
                }
                let fresh = !self.tex_at.contains_key(&memory);
                self.event(format!(
                    "{{\"kind\":{},\"texture\":\"{memory:#x}\",\"bytes\":{len},\"pages_differing\":{},\"pages\":{},\
                     \"last_detile_frame\":{detile_frame},\"new\":{fresh}}}",
                    json_str(if read { "texture-read" } else { "texture-sweep" }),
                    pages.len(),
                    len.div_ceil(PAGE)
                ));
                if fresh && self.tex.len() < config().map_or(0, |c| c.tex_hot_max) {
                    self.tex_at.insert(memory, self.tex.len());
                    self.tex.push(TexHot {
                        staging,
                        memory,
                        len,
                        tally: Tally::default(),
                        last_detile_frame: detile_frame,
                    });
                }
            }
            if let Some(&i) = self.tex_at.get(&memory) {
                self.tex[i].last_detile_frame = detile_frame;
                self.tex[i].tally.note(frame, stale, read, pages.len());
            }
        }

        /// One frame's share of the sweep over every live copy.
        fn sweep(&mut self, config: &Config, sending: &Sending) {
            let mut copies = crate::shadow::live_copies();
            copies.sort_unstable_by_key(|s| s.span().0);
            if copies.is_empty() {
                return;
            }
            let mut room = config.sweep_blocks;
            let (cursor_start, cursor_offset) = self.sweep_cursor;
            let mut i = copies.partition_point(|s| s.span().0 < cursor_start);
            let mut offset = if copies.get(i).is_some_and(|s| s.span().0 == cursor_start) {
                cursor_offset
            } else {
                0
            };
            let mut visited = 0;
            while room > 0 && visited <= copies.len() {
                if i >= copies.len() {
                    i = 0;
                    offset = 0;
                    self.sweep_pass += 1;
                }
                visited += 1;
                let shadow = copies[i].clone();
                if !config.pipelines.is_empty() && !chosen_reads(shadow.id()) {
                    i += 1;
                    offset = 0;
                    continue;
                }
                let (start, len) = shadow.span();
                let mut skip = sending.changed.clone();
                skip.extend(shadow.stale_pending());
                // One block per 64 KiB page, the block moving each pass.
                let shift = (self.sweep_pass % (PAGE / BLOCK)) * BLOCK;
                let page0 = start as usize / PAGE * PAGE;
                let end = (start + len) as usize;
                let mut page = page0 + offset;
                while page < end && room > 0 {
                    let block = page + shift;
                    let (from, to) = (block.max(start as usize), (block + BLOCK).min(end));
                    if from < to {
                        for (a, b) in pieces(from, to, &skip) {
                            room = room.saturating_sub(1);
                            self.period.sweep_blocks += 1;
                            match self.compare(&shadow, a, b) {
                                Found::Stale { differing, moving } => {
                                    self.period.sweep_stale += 1;
                                    self.found_stale("sweep", &shadow, a, b, differing, moving);
                                }
                                Found::Transient => self.period.transient += 1,
                                Found::Unreadable => self.period.unreadable += 1,
                                Found::Fresh => {}
                            }
                        }
                    }
                    page += PAGE;
                }
                if page < end {
                    offset = page - page0;
                    break;
                }
                i += 1;
                offset = 0;
            }
            // Past the last copy: the next frame wraps and starts a pass.
            self.sweep_cursor = (copies.get(i).map_or(u64::MAX, |s| s.span().0), offset);
        }

        /// One frame's share of the texture sweep (every fingerprint),
        /// and the hot textures.
        fn sweep_textures(&mut self, config: &Config, sending: &Sending) {
            let all: Vec<(usize, usize, usize)> = {
                let guard = PRINTS.lock().unwrap_or_else(|e| e.into_inner());
                let Some(map) = guard.as_ref() else { return };
                let mut all: Vec<(usize, usize, usize)> =
                    map.iter().map(|(&s, p)| (s, p.memory, p.len)).collect();
                all.sort_unstable_by_key(|t| t.1);
                all
            };
            let hot: Vec<(usize, usize, usize)> = self
                .tex
                .iter()
                .map(|t| (t.staging, t.memory, t.len))
                .collect();
            for (staging, memory, len) in hot {
                self.check_texture(staging, memory, len, false, sending);
            }
            if all.is_empty() {
                return;
            }
            let mut samples = config.tex_sweep_samples;
            let mut i = self.tex_cursor.min(all.len());
            let mut walked = 0;
            while samples > 0 && walked < all.len() {
                if i >= all.len() {
                    i = 0;
                }
                let (staging, memory, len) = all[i];
                if !self.tex_at.contains_key(&memory) {
                    samples = samples.saturating_sub(print_spots(len).len());
                    self.check_texture(staging, memory, len, false, sending);
                }
                i += 1;
                walked += 1;
            }
            self.tex_cursor = i;
        }

        /// The frame `frame` was presented: its line.
        fn end_frame(&mut self, frame: u64, config: &Config) {
            let now_ms = crate::host::now_ms();
            self.period.frames += 1;
            let hot: String = self.hot.iter_mut().map(|h| h.tally.end_frame()).collect();
            let tex: String = self.tex.iter_mut().map(|t| t.tally.end_frame()).collect();
            let events = std::mem::take(&mut self.events);
            let line = format!(
                "{{\"frame\":{frame},\"t_ms\":{now_ms},\"wall_ms\":{},\"submissions\":{},\"hot\":{},\"tex\":{},\
                 \"read_stale_hot\":{},\"stale_hot\":{},\"events_dropped\":{},\"events\":[{}]}}\n",
                wall_ms(),
                self.submissions_in_frame,
                json_str(&hot),
                json_str(&tex),
                hot.chars().filter(|&c| c == 'R').count(),
                hot.chars().filter(|&c| c == 'R' || c == 's').count(),
                self.events_dropped,
                events.join(",")
            );
            self.events_dropped = 0;
            if let Some(file) = self.frames_file.as_mut() {
                let _ = file.write_all(line.as_bytes());
            }
            self.submissions_in_frame = 0;
            self.read_room_frame = config.read_blocks_frame;
            self.sweep_due = true;
            if now_ms.saturating_sub(self.last_summary_ms) >= 5000 {
                self.summary(now_ms, false);
            }
        }

        fn summary(&mut self, now_ms: u64, last: bool) {
            self.last_summary_ms = now_ms;
            let p = self.period;
            self.total.add(&p);
            self.period = Totals::default();
            let frames = p.frames.max(1) as f64;
            // The copies stale on most frames, with who reads them.
            let mut worst: Vec<&Hot> = self
                .hot
                .iter()
                .filter(|h| h.tally.frames_stale > 0)
                .collect();
            worst.sort_unstable_by_key(|h| std::cmp::Reverse(h.tally.frames_stale));
            let top: Vec<String> = worst
                .iter()
                .take(5)
                .map(|h| {
                    format!(
                        "copy {} {:#x} stale {}/{} frames (read stale {}, fixed before use {}) by {}",
                        h.copy,
                        h.from,
                        h.tally.frames_stale,
                        h.tally.frames_checked,
                        h.tally.stale_read,
                        h.tally.fixed_before_use,
                        h.readers.first().map_or("?", String::as_str)
                    )
                })
                .collect();
            tracing::info!(
                frames = p.frames,
                submissions = p.submissions,
                read_blocks = p.read_blocks,
                read_stale = p.read_stale,
                hot = self.hot.len(),
                hot_checks = p.hot_checks,
                hot_stale = p.hot_stale,
                sweep_blocks = p.sweep_blocks,
                sweep_stale = p.sweep_stale,
                transient = p.transient,
                unreadable = p.unreadable,
                textures_checked = p.tex_checks + p.tex_sweep_checks,
                textures_read_stale = p.tex_read_stale,
                textures_sweep_stale = p.tex_sweep_stale,
                hot_textures = self.tex.len(),
                mb_compared_per_frame = format_args!("{:.1}", p.bytes_compared as f64 / frames / 1e6),
                ms_per_frame = format_args!("{:.2}", p.us as f64 / frames / 1000.0),
                last,
                top = ?top,
                "stale-copy detector (VICTORY_STALE_CHECK=1), since the last line"
            );
            self.write_hot();
        }

        fn write_hot(&self) {
            let Some(folder) = self.folder.as_ref() else {
                return;
            };
            let tally = |t: &Tally| {
                format!(
                    "\"checks\":{},\"frames_checked\":{},\"frames_stale\":{},\"stale_read\":{},\"stale_unread\":{},\
                     \"fresh\":{},\"fixed_before_use\":{},\"most_differing\":{},\"first_stale_frame\":{},\"last_stale_frame\":{}",
                    t.checks,
                    t.frames_checked,
                    t.frames_stale,
                    t.stale_read,
                    t.stale_unread,
                    t.fresh,
                    t.fixed_before_use,
                    t.most,
                    t.first_stale_frame,
                    t.last_stale_frame
                )
            };
            let hot: Vec<String> = self
                .hot
                .iter()
                .enumerate()
                .map(|(i, h)| {
                    let (start, len, window, card, written) = h.shadow.upgrade().map_or((0, 0, false, false, false), |s| {
                        let (a, b) = s.span();
                        (a, b, s.is_window(), s.carded(), s.written())
                    });
                    format!(
                        "{{\"i\":{i},\"copy\":{},\"addr\":\"{:#x}\",\"bytes\":{},\"copy_start\":\"{start:#x}\",\"copy_bytes\":{len},\
                         \"window\":{window},\"card\":{card},\"gpu_written\":{written},\"last_refresh_frame\":{},{},\"pipelines\":[{}]}}",
                        h.copy,
                        h.from,
                        h.to - h.from,
                        self.last_refresh.get(&h.copy).copied().unwrap_or(0),
                        tally(&h.tally),
                        h.readers.iter().map(|r| json_str(r)).collect::<Vec<_>>().join(",")
                    )
                })
                .collect();
            let tex: Vec<String> = self
                .tex
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    format!(
                        "{{\"i\":{i},\"texture\":\"{:#x}\",\"bytes\":{},\"last_detile_frame\":{},{}}}",
                        t.memory,
                        t.len,
                        t.last_detile_frame,
                        tally(&t.tally)
                    )
                })
                .collect();
            let t = &self.total;
            let text = format!(
                "{{\"frames\":{},\"submissions\":{},\"read_blocks\":{},\"read_stale\":{},\"sweep_blocks\":{},\"sweep_stale\":{},\
                 \"transient\":{},\"unreadable\":{},\"texture_checks\":{},\"texture_read_stale\":{},\"texture_sweep_stale\":{},\
                 \"mb_compared\":{:.1},\"ms_total\":{:.1},\"ended\":{},\"hot\":[\n{}\n],\"textures\":[\n{}\n]}}\n",
                t.frames,
                t.submissions,
                t.read_blocks,
                t.read_stale,
                t.sweep_blocks,
                t.sweep_stale,
                t.transient,
                t.unreadable,
                t.tex_checks + t.tex_sweep_checks,
                t.tex_read_stale,
                t.tex_sweep_stale,
                t.bytes_compared as f64 / 1e6,
                t.us as f64 / 1000.0,
                self.ended,
                hot.join(",\n"),
                tex.join(",\n")
            );
            let _ = std::fs::write(folder.join("hot.json"), text);
        }
    }

    /// At every present (frame `frame` was presented).
    pub(crate) fn present(frame: u64) {
        let Some(config) = config() else { return };
        let now = crate::host::now_ms();
        FRAME.store(frame + 1, Relaxed);
        ATTRIBUTING.store(config.attributes(now), Relaxed);
        let was = WINDOW.load(Relaxed);
        let inside = config.inside(now);
        if !was && !inside {
            return;
        }
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(State::default);
        if state.ended {
            WINDOW.store(false, Relaxed);
            return;
        }
        let started = std::time::Instant::now();
        state.open();
        if was {
            state.end_frame(frame, config);
        } else {
            state.read_room_frame = config.read_blocks_frame;
            state.sweep_due = true;
            state.last_summary_ms = now;
        }
        state.frame = frame + 1;
        state.period.us += started.elapsed().as_micros() as u64;
        if !inside {
            state.ended = true;
            state.summary(now, true);
            tracing::info!(frame, "stale-copy detector: window over");
        }
        WINDOW.store(inside, Relaxed);
    }

    /// At a submission's send, after its refreshes and the card's sends.
    pub(crate) fn at_send(sending: &Sending) {
        let Some(config) = config() else { return };
        let started = std::time::Instant::now();
        let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = guard.get_or_insert_with(State::default);
        if state.ended || !state.opened {
            return;
        }
        state.at_send(sending, config);
        state.period.us += started.elapsed().as_micros() as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| {
            pairs
                .iter()
                .find(|(a, _)| *a == k)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn config_is_off_unless_asked() {
        assert!(Config::parse(env(&[])).is_none());
        assert!(Config::parse(env(&[("VICTORY_STALE_CHECK", "0")])).is_none());
        let c = Config::parse(env(&[("VICTORY_STALE_CHECK", "1")])).expect("on");
        assert_eq!((c.from_ms, c.until_ms), (240_000, 300_000));
        assert_eq!(c.sweep_blocks, 8 * 256);
        assert!(c.pipelines.is_empty());
    }

    #[test]
    fn config_reads_window_and_pipelines() {
        let c = Config::parse(env(&[
            ("VICTORY_STALE_CHECK", "1"),
            ("VICTORY_STALE_FROM", "245s"),
            ("VICTORY_STALE_SECS", "50"),
            ("VICTORY_STALE_SWEEP_MB", "2"),
            (
                "VICTORY_STALE_PIPELINES",
                "82C662E759048D02, nothex,596a57e1ab785527c720c39d47924869;abc",
            ),
        ]))
        .expect("on");
        assert_eq!((c.from_ms, c.until_ms), (245_000, 295_000));
        assert_eq!(c.sweep_blocks, 512);
        assert_eq!(
            c.pipelines,
            vec![
                "82c662e759048d02".to_string(),
                "596a57e1ab785527c720c39d47924869".to_string()
            ]
        );
        assert!(c.inside(245_000) && c.inside(294_999) && !c.inside(295_000) && !c.inside(244_999));
        assert!(c.attributes(243_000) && !c.attributes(242_999));
    }

    #[test]
    fn count_diff_counts_bytes() {
        let a: Vec<u8> = (0..4099u32).map(|i| (i * 7) as u8).collect();
        assert_eq!(count_diff(&a, &a), 0);
        let mut b = a.clone();
        for at in [0usize, 1, 8, 15, 4096, 4098] {
            b[at] ^= 0x01;
        }
        b[9] ^= 0x80;
        assert_eq!(count_diff(&a, &b), 7);
    }

    #[test]
    fn pieces_stay_in_blocks_and_skip_ranges() {
        assert_eq!(pieces(100, 100, &[]), vec![]);
        assert_eq!(
            pieces(4000, 8300, &[]),
            vec![(4000, 4096), (4096, 8192), (8192, 8300)]
        );
        assert_eq!(
            pieces(0, 8192, &[(1000, 2000), (5000, 9000)]),
            vec![(0, 1000), (2000, 4096), (4096, 5000)]
        );
        assert_eq!(pieces(0, 4096, &[(0, 4096)]), vec![]);
    }

    #[test]
    fn pick_takes_ends_and_spreads() {
        assert_eq!(pick(3, 10, 0), vec![0, 1, 2]);
        assert_eq!(pick(100, 0, 0), Vec::<usize>::new());
        assert_eq!(pick(100, 1, 7), vec![7]);
        let p = pick(100, 5, 0);
        assert_eq!(p.len(), 5);
        assert_eq!((p[0], p[4]), (0, 99));
        let q = pick(100, 5, 3);
        assert_ne!(p, q, "a later turn takes other blocks");
        assert!(q.iter().all(|&i| i < 100));
    }

    #[test]
    fn fingerprint_finds_changed_pages() {
        let len = 3 * PAGE + 1000;
        let mut mem: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let was = fingerprint(&mem);
        assert_eq!(was.len(), print_spots(len).len());
        let (same, unread) = fingerprint_with(len, |at, room| {
            room.copy_from_slice(&mem[at..at + room.len()]);
            true
        });
        assert_eq!((same.clone(), unread), (was.clone(), 0));
        assert!(print_diff(&was, &same, len).is_empty());
        // A byte at the middle spot of page 1 and the first of page 3.
        mem[PAGE + PAGE / 2 + 10] ^= 0xff;
        mem[3 * PAGE] ^= 0xff;
        let now = fingerprint(&mem);
        assert_eq!(print_diff(&was, &now, len), vec![1, 3]);
        // A change between the spots is not seen (sampled).
        let mut quiet = mem.clone();
        quiet[2 * PAGE + 5000] ^= 0xff;
        assert_eq!(
            print_diff(&now, &fingerprint(&quiet), len),
            Vec::<usize>::new()
        );
        // Unreadable spots are left out.
        let (none, unread) = fingerprint_with(len, |_, _| false);
        assert_eq!(unread, none.len());
        assert!(print_diff(&was, &none, len).is_empty());
    }

    #[test]
    fn small_textures_have_spots() {
        assert_eq!(print_spots(100), vec![(0, 100)]);
        assert_eq!(print_spots(1000), vec![(0, 256), (500, 756)]);
        assert!(print_spots(0).is_empty());
    }

    #[test]
    fn tally_tells_read_stale_from_fixed_before_use() {
        let mut t = Tally::default();
        // Frame 10: stale at the frame-start check, current when read.
        t.note(10, true, false, 64);
        t.note(10, false, true, 0);
        assert_eq!(t.end_frame(), 's');
        assert_eq!(t.fixed_before_use, 1);
        assert_eq!(t.stale_read, 0);
        // Frame 11: stale where it is read.
        t.note(11, false, false, 0);
        t.note(11, true, true, 128);
        assert_eq!(t.end_frame(), 'R');
        assert_eq!(t.stale_read, 1);
        assert_eq!(t.most, 128);
        // Frame 12: current when read; frame 13 not checked.
        t.note(12, false, true, 0);
        assert_eq!(t.end_frame(), 'r');
        assert_eq!(t.end_frame(), '-');
        t.gone();
        assert_eq!(t.end_frame(), 'x');
        assert_eq!((t.first_stale_frame, t.last_stale_frame), (10, 11));
        assert_eq!((t.frames_stale, t.frames_checked), (2, 3));
        assert_eq!(t.fixed_before_use, 1, "a read after a read is not a fix");
    }

    #[test]
    fn json_strings_are_escaped() {
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }
}
