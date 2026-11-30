//! The refresh prefilter (`VICTORY_REFRESH_PREFILTER`; off by default).
//!
//! A refresh that compares ([`crate::shadow`]'s `VICTORY_REFRESH_COMPARE=1`)
//! reads every 4 KiB part of title memory written since its copy took it
//! and compares it with the copy's bytes: in the 1080p cell about 129 MB a
//! frame of written parts to find 8 MB that differ (run
//! ge-meeyao-next15-q12-deny-r1). The title read lands in a 64 KiB buffer of
//! the thread's, which stays in the core's cache; the copy's side does not,
//! so the compare reads a second 129 MB from memory.
//!
//! With the prefilter each copy in the card's memory keeps, per 4 KiB part
//! of title memory, a 128-bit hash of the bytes its CPU side holds there,
//! made when a refresh last compared or took the part. A refresh hashes the
//! part it has just read (in the cache) and, when the hash is the one kept,
//! leaves the part alone without reading the copy's side. Any other hash, or
//! none, is compared byte for byte as before and the hash kept afterwards.
//!
//! **What makes a skip right.** The hash is NH (UMAC, Black, Halevi,
//! Krawczyk, Krovetz and Rogaway, CRYPTO 1999) twice, with two independent
//! keys of random words drawn at start: for any two different 4 KiB parts,
//! NH with one random key gives the same 64 bits with probability at most
//! 2^-32 (NH is 2^-w-almost-universal on strings of one length, w = 32), so
//! two keys at most 2^-64, whatever the bytes are, as long as they do not
//! depend on the keys (nothing of the title's reads them). At 0.5 million
//! parts a second that is one wrong skip in about 10^10 hours.
//!
//! **What keeps the kept hash the copy's.** Only copies in the card's
//! memory take part: their CPU side is written by our code alone (the card
//! never writes it; it is a copy source only). Every write to it outside the
//! compare forgets the parts it touches, before the write and again after
//! ([`PartTable::forget`]): a refresh that looked a part up before the write
//! fails to keep its hash afterwards (the part's number moved on,
//! [`PartTable::keep`]), and one after it finds no hash and compares. The
//! compare keeps a hash only when it put the very bytes it hashed into the
//! copy, or found them equal there.

use std::sync::atomic::{AtomicU64, Ordering};

/// The part hashed and skipped: the kernel's page, the step a compare takes.
pub(crate) const PART: usize = 4096;
const WORDS: usize = PART / 4;

/// What `VICTORY_REFRESH_PREFILTER` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Unset or `0`: no hashes, the compare as before.
    Off,
    /// `1`: parts whose hash is the one kept are not compared.
    On,
    /// `check`: as `On`, and one matching part in [`CHECK_EVERY`] is
    /// compared all the same; a part found different is said in the log and
    /// taken.
    Check,
    /// `dry`: every part is hashed and compared; the log says how much `On`
    /// would have skipped and whether a hash ever matched different bytes.
    Dry,
}

/// The mode from the switch's value.
pub(crate) fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => Mode::On,
        Some("check") => Mode::Check,
        Some("dry") => Mode::Dry,
        _ => Mode::Off,
    }
}

/// `VICTORY_REFRESH_PREFILTER`, read once.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("VICTORY_REFRESH_PREFILTER").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "refreshes that compare skip 4 KiB parts whose 128-bit hash is the one kept for the copy's bytes (VICTORY_REFRESH_PREFILTER)"
            );
        }
        mode
    })
}

/// With [`Mode::Check`]: one matching part in this many is compared too.
pub(crate) const CHECK_EVERY: u64 = 16;

/// What to do with one whole part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Leave it: the hash is the one kept.
    Skip,
    /// Compare it with the copy. `matched`: the hash was the one kept (a
    /// check, or a dry run), so a difference is a wrong match.
    Compare { matched: bool },
}

/// The verdict for a part whose hash is `now`, the kept one `kept`; `tick`
/// counts the matches so far (for [`Mode::Check`]).
pub(crate) fn verdict(mode: Mode, kept: Option<[u64; 2]>, now: [u64; 2], tick: u64) -> Verdict {
    let matched = kept == Some(now);
    match mode {
        Mode::On | Mode::Check if matched && !(mode == Mode::Check && tick.is_multiple_of(CHECK_EVERY)) => Verdict::Skip,
        _ => Verdict::Compare { matched },
    }
}

/// The two NH keys, one word per word of a part, drawn at start.
struct Keys([[u32; WORDS]; 2]);

fn keys() -> &'static Keys {
    static KEYS: std::sync::OnceLock<Box<Keys>> = std::sync::OnceLock::new();
    KEYS.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        // The standard library's random hasher keys come from the system's
        // randomness; two of them seed the words.
        let seed = |salt: u64| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(salt);
            h.finish()
        };
        Box::new(Keys([0, 1].map(|k| words(seed(k) ^ seed(k + 2).rotate_left(32)))))
    })
}

/// `WORDS` words from a 64-bit seed (splitmix64).
fn words(mut seed: u64) -> [u32; WORDS] {
    let mut out = [0u32; WORDS];
    for pair in out.chunks_exact_mut(2) {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        pair[0] = z as u32;
        pair[1] = (z >> 32) as u32;
    }
    out
}

/// The part's 128-bit hash (NH under each key).
pub(crate) fn hash(part: &[u8; PART]) -> [u64; 2] {
    hash_with(part, keys())
}

fn hash_with(part: &[u8; PART], keys: &Keys) -> [u64; 2] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2.
        return unsafe { hash_avx2(part, keys) };
    }
    hash_plain(part, keys)
}

/// NH: the sum, mod 2^64, over the part's pairs of 32-bit words (each
/// 8-byte lane, low word first), of (word + key) times (next word + next
/// key), each sum mod 2^32.
fn hash_plain(part: &[u8; PART], keys: &Keys) -> [u64; 2] {
    let mut out = [0u64; 2];
    for (h, key) in out.iter_mut().zip(&keys.0) {
        let mut acc = 0u64;
        for (lane, k) in part.chunks_exact(8).zip(key.chunks_exact(2)) {
            let lo = u32::from_le_bytes([lane[0], lane[1], lane[2], lane[3]]).wrapping_add(k[0]);
            let hi = u32::from_le_bytes([lane[4], lane[5], lane[6], lane[7]]).wrapping_add(k[1]);
            acc = acc.wrapping_add(u64::from(lo) * u64::from(hi));
        }
        *h = acc;
    }
    out
}

/// [`hash_plain`], 32 bytes a step.
///
/// # Safety
/// AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hash_avx2(part: &[u8; PART], keys: &Keys) -> [u64; 2] {
    use std::arch::x86_64::*;
    let (p, k0, k1) = (part.as_ptr(), keys.0[0].as_ptr().cast::<u8>(), keys.0[1].as_ptr().cast::<u8>());
    let (mut a0, mut a1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
    let mut i = 0;
    while i < PART {
        // SAFETY: `i + 32 <= PART`, inside the part and both keys (PART bytes each).
        unsafe {
            let m = _mm256_loadu_si256(p.add(i).cast());
            let x0 = _mm256_add_epi32(m, _mm256_loadu_si256(k0.add(i).cast()));
            let x1 = _mm256_add_epi32(m, _mm256_loadu_si256(k1.add(i).cast()));
            a0 = _mm256_add_epi64(a0, _mm256_mul_epu32(x0, _mm256_srli_epi64::<32>(x0)));
            a1 = _mm256_add_epi64(a1, _mm256_mul_epu32(x1, _mm256_srli_epi64::<32>(x1)));
        }
        i += 32;
    }
    let lanes = |a: __m256i| {
        let mut l = [0u64; 4];
        // SAFETY: 32 bytes of room.
        unsafe { _mm256_storeu_si256(l.as_mut_ptr().cast(), a) };
        l.iter().fold(0u64, |s, &x| s.wrapping_add(x))
    };
    [lanes(a0), lanes(a1)]
}

/// Per 4 KiB part of a copy's title range: the hash of the bytes the copy
/// holds there, if known, behind a number that moves on with every change
/// (a sequence lock per part).
pub(crate) struct PartTable {
    /// The title address of part 0 (the copy's start, down to 4 KiB).
    base: usize,
    slots: Box<[Slot]>,
}

#[derive(Default)]
struct Slot {
    /// The number times four, plus [`VALID`] while the hash is the copy's,
    /// plus [`WRITING`] while one thread puts a hash in (no other may then).
    state: AtomicU64,
    hash: [AtomicU64; 2],
    /// The frame a refresh last looked the part up in, plus 1.
    looked: AtomicU64,
}

/// [`Slot::state`]'s bits.
const VALID: u64 = 1;
const WRITING: u64 = 2;

/// `state` with its number moved on and no hash, `WRITING` kept.
fn moved_on(state: u64) -> u64 {
    (((state >> 2) + 1) << 2) | (state & WRITING)
}

impl PartTable {
    /// The table for a copy of title memory `[start, start + len)`, no
    /// hash known.
    pub(crate) fn new(start: usize, len: usize) -> PartTable {
        let base = start / PART * PART;
        let parts = (start + len).div_ceil(PART) - base / PART;
        PartTable {
            base,
            slots: (0..parts).map(|_| Slot::default()).collect(),
        }
    }

    /// The part at title address `at` (4 KiB-aligned), if the copy has it.
    pub(crate) fn index(&self, at: usize) -> Option<usize> {
        let i = at.checked_sub(self.base)? / PART;
        (at.is_multiple_of(PART) && i < self.slots.len()).then_some(i)
    }

    /// Part `i`'s number now, and the hash if one is kept. `frame` is the
    /// current frame: whether the part was looked up in it already is the
    /// second answer.
    pub(crate) fn look(&self, i: usize, frame: u64) -> (u64, Option<[u64; 2]>, bool) {
        let slot = &self.slots[i];
        let again = slot.looked.swap(frame + 1, Ordering::Relaxed) == frame + 1;
        let s = slot.state.load(Ordering::Acquire);
        if s & (VALID | WRITING) != VALID {
            return (s, None, again);
        }
        let hash = [slot.hash[0].load(Ordering::Relaxed), slot.hash[1].load(Ordering::Relaxed)];
        std::sync::atomic::fence(Ordering::Acquire);
        let now = slot.state.load(Ordering::Relaxed);
        if now != s {
            return (now, None, again);
        }
        (s, Some(hash), again)
    }

    /// Keeps `hash` for part `i` if its number is still `seen` (what
    /// [`PartTable::look`] said before the copy's bytes were compared and
    /// taken). Whether it was kept: not if anything forgot the part since.
    pub(crate) fn keep(&self, i: usize, seen: u64, hash: [u64; 2]) -> bool {
        let slot = &self.slots[i];
        if seen & WRITING != 0 {
            return false;
        }
        // Claim: the next number, no hash, and the slot is this thread's
        // while the words change (a second writer would mix its words in).
        let claimed = (((seen >> 2) + 1) << 2) | WRITING;
        if slot.state.compare_exchange(seen, claimed, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            return false;
        }
        std::sync::atomic::fence(Ordering::Release);
        slot.hash[0].store(hash[0], Ordering::Relaxed);
        slot.hash[1].store(hash[1], Ordering::Relaxed);
        let done = (claimed & !WRITING) | VALID;
        if slot.state.compare_exchange(claimed, done, Ordering::Release, Ordering::Relaxed).is_ok() {
            return true;
        }
        // Forgotten meanwhile: let the slot go, with no hash.
        let mut s = slot.state.load(Ordering::Relaxed);
        while let Err(now) = slot.state.compare_exchange_weak(s, moved_on(s) & !WRITING, Ordering::AcqRel, Ordering::Relaxed) {
            s = now;
        }
        false
    }

    /// The copy's bytes for title addresses `[from, to)` change outside a
    /// compare: their parts' hashes are forgotten and their numbers move on.
    pub(crate) fn forget(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let first = from.saturating_sub(self.base) / PART;
        let end = (to.saturating_sub(self.base)).div_ceil(PART).min(self.slots.len());
        for slot in self.slots.get(first..end).unwrap_or_default() {
            let mut s = slot.state.load(Ordering::Relaxed);
            while let Err(now) = slot.state.compare_exchange_weak(s, moved_on(s), Ordering::AcqRel, Ordering::Relaxed) {
                s = now;
            }
        }
    }

    /// The table's memory, for the log.
    pub(crate) fn bytes(&self) -> usize {
        self.slots.len() * std::mem::size_of::<Slot>()
    }
}

/// Since the last frame-rate line: whole parts hashed, skipped, compared
/// with no hash kept, compared with another hash kept, compared although
/// they matched (checks and dry runs), of those found different (wrong
/// matches), taken, looked up a second time in one frame; parts not whole
/// (compared as before); hashes not kept (forgotten meanwhile).
pub(crate) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(crate) const HASHED: usize = 0;
pub(crate) const SKIPPED: usize = 1;
pub(crate) const NO_HASH: usize = 2;
pub(crate) const OTHER_HASH: usize = 3;
pub(crate) const MATCH_COMPARED: usize = 4;
pub(crate) const WRONG: usize = 5;
pub(crate) const TAKEN: usize = 6;
pub(crate) const AGAIN: usize = 7;
pub(crate) const NOT_WHOLE: usize = 8;
pub(crate) const NOT_KEPT: usize = 9;

/// Wrong matches since the start (never reset).
pub(crate) static WRONG_EVER: AtomicU64 = AtomicU64::new(0);

/// [`STATS`], taken.
pub(crate) fn take_stats() -> [u64; 10] {
    std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(seed: u64) -> Box<[u8; PART]> {
        let w = words(seed);
        let mut p = Box::new([0u8; PART]);
        for (b, w) in p.chunks_exact_mut(4).zip(w) {
            b.copy_from_slice(&w.to_le_bytes());
        }
        p
    }

    #[test]
    fn the_mode_follows_the_switch() {
        assert_eq!(parse_mode(None), Mode::Off);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("1")), Mode::On);
        assert_eq!(parse_mode(Some(" check ")), Mode::Check);
        assert_eq!(parse_mode(Some("dry")), Mode::Dry);
        assert_eq!(parse_mode(Some("yes")), Mode::Off);
    }

    /// Only a match skips, never in a dry run, and a check compares one
    /// match in `CHECK_EVERY`.
    #[test]
    fn only_a_kept_match_skips() {
        let (a, b) = ([1u64, 2], [1u64, 3]);
        for mode in [Mode::On, Mode::Check, Mode::Dry, Mode::Off] {
            assert_eq!(verdict(mode, None, a, 1), Verdict::Compare { matched: false }, "{mode:?}");
            assert_eq!(verdict(mode, Some(b), a, 1), Verdict::Compare { matched: false }, "{mode:?}");
        }
        assert_eq!(verdict(Mode::On, Some(a), a, 0), Verdict::Skip);
        assert_eq!(verdict(Mode::On, Some(a), a, 1), Verdict::Skip);
        assert_eq!(verdict(Mode::Dry, Some(a), a, 1), Verdict::Compare { matched: true });
        assert_eq!(verdict(Mode::Off, Some(a), a, 1), Verdict::Compare { matched: true });
        let checked = (0..CHECK_EVERY * 4).filter(|&t| verdict(Mode::Check, Some(a), a, t) != Verdict::Skip).count();
        assert_eq!(checked as u64, 4);
    }

    #[test]
    fn the_vector_hash_is_the_plain_one() {
        let keys = Keys([words(11), words(12)]);
        for seed in 0..20 {
            let p = part(seed);
            let plain = hash_plain(&p, &keys);
            assert_eq!(hash_with(&p, &keys), plain);
        }
        let zero = Box::new([0u8; PART]);
        assert_eq!(hash_with(&zero, &keys), hash_plain(&zero, &keys));
    }

    /// Changes of the kinds the title makes: one bit anywhere, one word,
    /// two neighbouring words swapped, the part shifted by a byte; every one
    /// gives another hash.
    #[test]
    fn small_changes_change_the_hash() {
        let p = part(7);
        let h = hash(&p);
        let differs = |q: &[u8; PART]| hash(q) != h;
        for at in (0..PART).step_by(61) {
            for bit in [0u8, 3, 7] {
                let mut q = p.clone();
                q[at] ^= 1 << bit;
                assert!(differs(&q), "bit {bit} of byte {at}");
            }
        }
        for w in (0..WORDS - 1).step_by(37) {
            let mut q = p.clone();
            let (a, b) = (w * 4, (w + 1) * 4);
            let first: [u8; 4] = q[a..a + 4].try_into().unwrap();
            q.copy_within(b..b + 4, a);
            q[b..b + 4].copy_from_slice(&first);
            if q[..] != p[..] {
                assert!(differs(&q), "words {w} and {} swapped", w + 1);
            }
        }
        let mut shifted = p.clone();
        shifted.copy_within(0..PART - 1, 1);
        assert!(differs(&shifted));
        assert_eq!(hash(&p), h, "the same bytes, the same hash");
    }

    #[test]
    fn parts_are_found_by_address() {
        let t = PartTable::new(0x1_0800, 0x3000);
        // 0x10000..0x14000: four parts.
        assert_eq!(t.slots.len(), 4);
        assert_eq!(t.index(0x1_0000), Some(0));
        assert_eq!(t.index(0x1_3000), Some(3));
        assert_eq!(t.index(0x1_4000), None);
        assert_eq!(t.index(0x1_0800), None, "not on a part's start");
        assert_eq!(t.index(0xf000), None);
    }

    /// A hash is kept only if nothing forgot the part between the look and
    /// the keep, and a forget drops it.
    #[test]
    fn a_forget_between_look_and_keep_wins() {
        let t = PartTable::new(0, 4 * PART);
        let (n, kept, again) = t.look(1, 5);
        assert!(kept.is_none() && !again);
        assert!(t.keep(1, n, [9, 9]));
        let (n, kept, again) = t.look(1, 5);
        assert_eq!(kept, Some([9, 9]));
        assert!(again, "second look in frame 5");
        assert!(!t.look(1, 6).2);
        // Looked up, then the copy's bytes change, then the keep.
        t.forget(PART, PART + 1);
        assert!(!t.keep(1, n, [1, 1]), "forgotten after the look");
        assert_eq!(t.look(1, 6).1, None);
        // Neighbours untouched by a forget of part 1 alone.
        let (n2, _, _) = t.look(2, 6);
        assert!(t.keep(2, n2, [2, 2]));
        t.forget(PART, 2 * PART);
        assert_eq!(t.look(2, 6).1, Some([2, 2]));
        // A range over parts 1-3, cut to the table.
        t.forget(PART + 5, 100 * PART);
        assert_eq!(t.look(2, 6).1, None);
        t.forget(0, 0);
    }

    /// Many threads keeping and forgetting one part: a hash read is always
    /// one that was kept whole (never half of two).
    #[test]
    fn a_hash_is_never_torn() {
        let t = std::sync::Arc::new(PartTable::new(0, PART));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for w in 0..3u64 {
            let (t, stop) = (t.clone(), stop.clone());
            threads.push(std::thread::spawn(move || {
                let mut v = w;
                while !stop.load(Ordering::Relaxed) {
                    let (n, _, _) = t.look(0, 0);
                    v = v.wrapping_add(3);
                    t.keep(0, n, [v, !v]);
                    if v % 5 == 0 {
                        t.forget(0, 1);
                    }
                }
            }));
        }
        for _ in 0..200_000 {
            if let (_, Some([a, b]), _) = t.look(0, 0) {
                assert_eq!(a, !b, "torn hash");
            }
        }
        stop.store(true, Ordering::Relaxed);
        for th in threads {
            th.join().unwrap();
        }
    }
}
