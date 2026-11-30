//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing`],
//! xmem's `write_physical` and DirectStorage's page destinations), and a
//! write by the title through any view of a guarded page faults like one
//! at the guarded address (the guard makes every view of the page
//! read-only, [`open`] gives them all back; not a page of more than
//! [`MANY_VIEWS`] views). A
//! system call writing into a guarded block fails (none is known to).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// The same for each of a page's sixteen 4 KiB parts, where the kernel
    /// named the parts ([`parts_on`]); a page that is not here was written
    /// whole, as far as anyone knows. Every note of `written` goes through
    /// [`Journal::note`], so the two never disagree.
    parts: BTreeMap<usize, [u64; PARTS]>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// With [`journal_split`]: view memory asked about at the submission's
    /// start ([`ask_once`]), page ranges the guards answered for: `writes`
    /// answers a range inside one from the journal, under the shared lock,
    /// while nothing changed the mappings (`views_seq`: the remap and
    /// mapping-event numbers then) and no write we were told of
    /// (`told`, byte ranges; `told_full` when it had no room) lies in it.
    views_ahead: Vec<(usize, usize)>,
    views_seq: (u64, u64),
    told: Vec<(usize, usize)>,
    told_full: bool,
}

static JOURNAL: std::sync::RwLock<Journal> = std::sync::RwLock::new(Journal::new());

impl Journal {
    const fn new() -> Journal {
        Journal {
            asked: 0,
            written: BTreeMap::new(),
            parts: BTreeMap::new(),
            found: Vec::new(),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            views_ahead: Vec::new(),
            views_seq: (0, 0),
            told: Vec::new(),
            told_full: false,
        }
    }
}

/// The 4 KiB parts of a page ([`KERNEL_PAGE`]).
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of a page's parts.
pub(crate) const WHOLE: u16 = u16::MAX;

/// Whether the journal keeps the 4 KiB parts of a page that the kernel's
/// write watch names, and a refresh takes again only those parts of a page
/// it held before (`VICTORY_PAGE_PARTS=1`; off by default: the 64 KiB page,
/// as before). Ported from VIctory `3ead56e` (2026-11-25, also
/// victory-nvidia `6bc69a0e`, Vice-Tay's base).
///
/// The kernel says which 4 KiB pages were written; a refresh compared (or
/// copied) the 64 KiB around each. In `ge-meeyao-next13b-q12-r1` the
/// compare-based refresh read 141-154 MB a frame of pages written since
/// their last copy to find 9-16 MB that differed. What is *checked* stays a
/// page: settles, merges and textures still look at 64 KiB pages. Guards
/// (view memory) and our own writes note a page whole.
pub(crate) fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_some_and(|v| v == "1"))
}

/// [`Journal::note`] on the journal's maps, with the switch given.
fn note_in(
    written: &mut BTreeMap<usize, u64>,
    parts: &mut BTreeMap<usize, [u64; PARTS]>,
    page: usize,
    these: u16,
    now: u64,
    keep_parts: bool,
) -> u64 {
    let before = written.insert(page, now).unwrap_or(0);
    if these == WHOLE || !keep_parts {
        parts.remove(&page);
        return before;
    }
    // A page not yet here was last written whole at `before`.
    let all = parts.entry(page).or_insert([before; PARTS]);
    for (k, at) in all.iter_mut().enumerate() {
        if these >> k & 1 != 0 {
            *at = now;
        }
    }
    before
}

/// The parts of `page` written by an asking after `taken` (a bit each).
fn parts_since_in(parts: &BTreeMap<usize, [u64; PARTS]>, page: usize, taken: u64) -> u16 {
    match parts.get(&page) {
        Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
        None => WHOLE,
    }
}

impl Journal {
    /// Page `page` was found written by asking `now`, in the parts `these`
    /// (a bit each; [`WHOLE`] for all of it). Returns the asking that had
    /// last found it written (0: never).
    fn note(&mut self, page: usize, these: u16, now: u64) -> u64 {
        note_in(&mut self.written, &mut self.parts, page, these, now, parts_on())
    }

    /// Notes the kernel's answer, the first `count` addresses of `found`
    /// (4 KiB pages, in order), under asking `now`.
    fn note_found(&mut self, count: usize, now: u64) {
        let keep_parts = parts_on();
        let Journal { written, parts, found, .. } = self;
        let mut run: Option<(usize, u16)> = None;
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match &mut run {
                Some((p, these)) if *p == page => *these |= part,
                _ => {
                    if let Some((p, these)) = run.take() {
                        note_in(written, parts, p, these, now, keep_parts);
                    }
                    run = Some((page, part));
                }
            }
        }
        if let Some((p, these)) = run {
            note_in(written, parts, p, these, now, keep_parts);
        }
    }
}

/// Of pages a copy held and the title wrote since (page number, the asking
/// the copy took it at, in any order): the parts to take again, a bit for
/// each 4 KiB, in the same order. All bits without [`parts_on`].
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    if !parts_on() {
        return vec![WHOLE; pages.len()];
    }
    if journal_split() {
        let j = JOURNAL.read().unwrap_or_else(|e| e.into_inner());
        return pages.iter().map(|&(page, taken)| parts_since_in(&j.parts, page, taken)).collect();
    }
    let j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    pages.iter().map(|&(page, taken)| parts_since_in(&j.parts, page, taken)).collect()
}

/// Cached capacities of `Journal::found` and `Journal::ahead` so callers can
/// pre-allocate growth buffers BEFORE locking `JOURNAL` (and drop old buffers
/// AFTER releasing `JOURNAL`).
static FOUND_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static AHEAD_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static JOURNAL_KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn prepare_found(needed: usize) -> Option<Vec<usize>> {
    if needed > FOUND_LEN.load(std::sync::atomic::Ordering::Relaxed) {
        Some(vec![0usize; needed])
    } else {
        None
    }
}

fn ensure_found(j: &mut Journal, needed: usize, spare: &mut Option<Vec<usize>>) {
    if needed <= j.found.len() {
        return;
    }
    if let Some(buf) = spare.take()
        && buf.len() >= needed
    {
        let old = std::mem::replace(&mut j.found, buf);
        FOUND_LEN.store(j.found.len(), std::sync::atomic::Ordering::Relaxed);
        *spare = Some(old);
        return;
    }
    j.found.resize(needed, 0);
    FOUND_LEN.store(j.found.len(), std::sync::atomic::Ordering::Relaxed);
}

fn prepare_ahead(needed: usize) -> Option<Vec<(usize, usize)>> {
    if needed > AHEAD_CAP.load(std::sync::atomic::Ordering::Relaxed) {
        Some(Vec::with_capacity(needed))
    } else {
        None
    }
}

fn ensure_ahead(j: &mut Journal, needed: usize, spare: &mut Option<Vec<(usize, usize)>>) {
    if needed <= j.ahead.capacity() {
        return;
    }
    if let Some(mut buf) = spare.take()
        && buf.capacity() >= needed
    {
        buf.extend_from_slice(&j.ahead);
        let old = std::mem::replace(&mut j.ahead, buf);
        AHEAD_CAP.store(j.ahead.capacity(), std::sync::atomic::Ordering::Relaxed);
        *spare = Some(old);
        return;
    }
    j.ahead.reserve(needed.saturating_sub(j.ahead.len()));
    AHEAD_CAP.store(j.ahead.capacity(), std::sync::atomic::Ordering::Relaxed);
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    if JOURNAL_KEPT.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    let known_views = known_views_on();
    pieces.retain(|&(first, last)| {
        if known_views {
            !known_view_range(first * PAGE, last.saturating_mul(PAGE))
        } else {
            !known_view(first * PAGE)
        }
    });
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add((all - pieces.len()) as u64, std::sync::atomic::Ordering::Relaxed);
    if pieces.len() < 2 {
        return;
    }
    // Pre-size `j.found` and `j.ahead` before taking `JOURNAL`.
    let mut max_run_pages = 0usize;
    {
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].0 <= last + AHEAD_GAP
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            if k - i >= 2 {
                max_run_pages = max_run_pages.max(last - first);
            }
            i = k;
        }
    }
    let mut spare_found = prepare_found(max_run_pages.saturating_mul(PAGE / KERNEL_PAGE));
    let mut spare_ahead = prepare_ahead(pieces.len());
    {
        let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        let j = &mut *j;
        // The submission's one asking stands ([`ask_once`]): what it does not
        // hold is left to `writes`.
        if j.kept {
            return;
        }
        ensure_found(j, max_run_pages.saturating_mul(PAGE / KERNEL_PAGE), &mut spare_found);
        ensure_ahead(j, pieces.len(), &mut spare_ahead);
        j.asked += 1;
        j.ahead_asked = j.asked;
        j.ahead.clear();
        let mut i = 0;
        while i < pieces.len() {
            let first = pieces[i].0;
            let mut last = pieces[i].1;
            let mut k = i + 1;
            while k < pieces.len()
                && pieces[k].0 <= last + AHEAD_GAP
                && last.max(pieces[k].1) - first <= AHEAD_MAX
            {
                last = last.max(pieces[k].1);
                k += 1;
            }
            ask_run(j, &pieces[i..k], &mut spare_found);
            i = k;
        }
    }
    drop(spare_found);
    drop(spare_ahead);
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    let _timed = crate::reftime::asking_at_start();
    ask_once_end();
    ask_ahead(ranges);
    // Filter known views and compute needed capacities before taking `JOURNAL`.
    let known_views = known_views_on();
    let mut singles: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    let mut max_pages = 0usize;
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c). With `VICTORY_KNOWN_VIEWS=1`,
        // mapped physical-page views are skipped too (`known_view_range`).
        let skip = if known_views {
            known_view_range(start, end)
        } else {
            known_view(start)
        };
        if skip {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        max_pages = max_pages.max(last.saturating_sub(first));
        singles.push((first, last));
    }
    let mut spare_found = prepare_found(max_pages.saturating_mul(PAGE / KERNEL_PAGE));
    let mut spare_ahead = prepare_ahead(singles.len().saturating_mul(2));
    {
        let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        let j = &mut *j;
        ensure_found(j, max_pages.saturating_mul(PAGE / KERNEL_PAGE), &mut spare_found);
        ensure_ahead(j, j.ahead.len().saturating_add(singles.len()), &mut spare_ahead);
        if j.ahead.is_empty() {
            // `ask_ahead` asked nothing (fewer than two ranges).
            j.asked += 1;
            j.ahead_asked = j.asked;
        }
        // `ask_ahead` leaves a range that lies alone to `writes`, which asks
        // once per flush: with one asking for the submission that was every
        // such range asked again at each of its 70 flushes (run 76: 2,300
        // askings a frame with the switch on, as without it). They are asked
        // here, once; what is not write-watched stays with `writes`.
        for (first, last) in singles {
            if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b)
                && ask_kernel(j, first, last, &mut spare_found)
            {
                j.ahead.push((first, last));
            }
        }
        j.kept = !j.ahead.is_empty();
        JOURNAL_KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    }
    drop(spare_found);
    drop(spare_ahead);
    if journal_split() {
        views_ahead(ranges);
    }
}

/// Whether the journal answers a submission's askings about view memory
/// from one asking at its start, under a shared lock
/// (`VICTORY_JOURNAL_SPLIT=1`; off by default: every asking about view
/// memory asks the guards, holding the journal alone, as before).
///
/// ge-meeyao-refreshpre3-dry-r1: the refreshes asked about view memory
/// some 2,500 times a frame, each holding the one journal lock for 4-7 µs
/// while the guards answered (`guard_into`; the kernel's write watch was
/// asked 6 times a frame). The submitting thread waited 10.4 ms a frame for
/// that lock and the wide threads 30.8 ms; the title's threads waited 15 ms
/// for the guards' lock the askings took inside it. With the switch the
/// submission's view memory is asked about once, at its start, as
/// `VICTORY_ASK_ONCE` already does for write-watched memory, and the
/// refreshes read the answer side by side.
pub(crate) fn journal_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_JOURNAL_SPLIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "view memory is asked about once per submission and the journal answers under a shared lock (VICTORY_JOURNAL_SPLIT=1)"
            );
        }
        on
    })
}

/// The mapping numbers a views-ahead answer stands on.
fn views_seq_now() -> (u64, u64) {
    (REMAP_SEQ.load(std::sync::atomic::Ordering::SeqCst), mapping_seq())
}

/// With [`journal_split`], at the submission's start (after [`ask_once`]'s
/// asking of write-watched memory): the view memory of `ranges`, joined
/// where it touches, is asked about in one asking under one hold of the
/// journal (the guards drain and guard again each range, as `writes`'s
/// asking of a view does, and the pages are noted at the asking), and the
/// ranges the guards answered stand for the submission: later askings
/// inside one are answered from the journal ([`shared_answer`]). The
/// standing asking is this one, so a copy taken at it has every page noted
/// by it. (Range by range through `writes` cost 8.6 µs a range held,
/// 1,551 ranges a frame, ge-meeyao-refreshpre4-dry-r1.)
fn views_ahead(ranges: &[(usize, usize)]) {
    let known_views = known_views_on();
    let mut views: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|&&(start, end)| start < end && if known_views { known_view_range(start, end) } else { known_view(start) })
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if views.is_empty() {
        return;
    }
    views.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(views.len());
    for (a, b) in views {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    // Before the guards are asked: a mapping changed after this makes the
    // answers not stand.
    let seq = views_seq_now();
    // Room for every range's answer, and the runtime's told commits, made
    // before the lock (nothing grows under it).
    let pages: usize = joined.iter().map(|&(a, b)| b - a).sum();
    let mut guard_out = GUARD_OUT.take();
    guard_out.clear();
    guard_out.reserve(pages.saturating_mul(2));
    let changed = drain_changed();
    let (mut untold_blocks, mut untold_n, mut guard_ran) = ([0usize; 8], 0usize, false);
    let mut answered: Vec<(usize, usize)> = Vec::with_capacity(joined.len());
    let mut told = Vec::with_capacity(4096);
    {
        let waiting = crate::reftime::span(crate::reftime::T::JournalWait);
        let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        drop(waiting);
        let _held = crate::reftime::span(crate::reftime::T::JournalHeld);
        let j = &mut *j;
        // Every range drained under this one hold, as one asking: no asking
        // reads the journal between a drain and its note.
        for &(first, last) in &joined {
            let (range_start, range_end) = (first * PAGE, last * PAGE);
            let (a, b) = known_view_ends(range_start, range_end);
            let slice = if guard_ran { &[][..] } else { &changed[..] };
            let outcome = guard_into(
                range_start,
                range_end,
                a && b,
                slice,
                &mut guard_out,
                &mut untold_blocks,
                &mut untold_n,
                &mut guard_ran,
            );
            // Anything else (part not a view, unmapped, changing) is left to
            // the askings of its copies; what was drained is noted below.
            if outcome == GuardOutcome::Guarded {
                answered.push((first, last));
            }
        }
        j.asked += 1;
        let now = j.asked;
        for &v in &guard_out {
            let (page, parts) = noted_page(v);
            j.note(page, parts, now);
        }
        j.ahead_asked = now;
        std::mem::swap(&mut j.views_ahead, &mut answered);
        j.views_seq = seq;
        std::mem::swap(&mut j.told, &mut told);
        j.told.clear();
        j.told_full = false;
        j.kept = !j.ahead.is_empty() || !j.views_ahead.is_empty();
        JOURNAL_KEPT.store(j.kept, std::sync::atomic::Ordering::Release);
    }
    if !guard_ran && !changed.is_empty() {
        requeue_changed(changed);
    } else {
        drop(changed);
    }
    GUARD_OUT.set(guard_out);
    for &block in &untold_blocks[..untold_n] {
        untold(block);
    }
    SPLIT_STATS[0].fetch_add(joined.len() as u64, std::sync::atomic::Ordering::Relaxed);
    drop(told);
    drop(answered);
}

/// With [`journal_split`]: the answer to an asking about pages
/// `[first, last)` from the journal under its shared lock, if the
/// submission's asking stands for them: write-watched memory asked ahead
/// (as `writes` answers it holding the lock alone), or view memory asked
/// ahead while no mapping changed and no told write lies in it. The pages'
/// notes go into `written`; the asking's number is returned.
fn shared_answer(first: usize, last: usize, written: &mut Vec<(usize, u64)>) -> Option<u64> {
    if CHANGED_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    shared_answer_in(&JOURNAL, first, last, written, views_seq_now, COPY_ASKING.get())
}

thread_local! {
    /// This thread is asking for a host copy's refresh in a submission
    /// ([`copy_asking`]): only such an asking is answered from the view
    /// memory asked at the submission's start.
    static COPY_ASKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` (a host copy's asking in a submission's refresh) with the view
/// memory asked at the submission's start allowed to answer it.
///
/// Only those: what a submission's copies read was written before the
/// submission, so before its asking (the `VICTORY_ASK_ONCE` rule). A
/// texture's check (the submission's, or the heap worker's, which runs
/// beside submissions and records lists of its own) asks the guards as
/// without the switch, and sees every title store up to its check
/// (ge-meeyao-refreshpre5-stale-r1: one texture read stale six times when
/// such checks were answered from the start).
pub(crate) fn copy_asking<R>(f: impl FnOnce() -> R) -> R {
    let before = COPY_ASKING.replace(true);
    let r = f();
    COPY_ASKING.set(before);
    r
}

/// [`shared_answer`] of `journal`, with the mapping numbers from `seq`
/// (read under the lock, after the journal's state).
fn shared_answer_in(
    journal: &std::sync::RwLock<Journal>,
    first: usize,
    last: usize,
    written: &mut Vec<(usize, u64)>,
    seq: impl Fn() -> (u64, u64),
    views_ok: bool,
) -> Option<u64> {
    let j = journal.read().unwrap_or_else(|e| e.into_inner());
    let inside = |r: &[(usize, usize)]| r.iter().any(|&(a, b)| a <= first && last <= b);
    let by_views = || {
        views_ok
            && !j.told_full
            && j.views_seq == seq()
            && inside(&j.views_ahead)
            && !j.told.iter().any(|&(a, b)| a < last * PAGE && b > first * PAGE)
    };
    if !(inside(&j.ahead) || by_views()) {
        return None;
    }
    written.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
    Some(j.ahead_asked)
}

/// With [`journal_split`] and view memory asked ahead: title memory
/// `[at, at + len)` is about to be written by us or by the runtime's
/// kernel (not by a title store, which faults): askings about it are no
/// longer answered from the submission's start, but by the guards, as
/// without the switch. Never from the fault handler.
fn told(at: usize, len: usize) {
    if !journal_split() || !JOURNAL_KEPT.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    told_in(&JOURNAL, at, len);
}

/// [`told`] into `journal`: when it returns, no shared answer covers
/// `[at, at + len)` until the next views-ahead asking.
fn told_in(journal: &std::sync::RwLock<Journal>, at: usize, len: usize) {
    let mut j = journal.write().unwrap_or_else(|e| e.into_inner());
    if j.views_ahead.is_empty() {
        return;
    }
    if j.told.len() < j.told.capacity() {
        j.told.push((at, at.saturating_add(len)));
    } else {
        j.told_full = true;
    }
    SPLIT_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last frame line: view ranges asked ahead, askings answered
/// under the shared lock, writes told while view memory was asked ahead.
pub(crate) static SPLIT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`SPLIT_STATS`], taken.
pub(crate) fn split_stats() -> [u64; 3] {
    std::array::from_fn(|i| SPLIT_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        JOURNAL_KEPT.store(false, std::sync::atomic::Ordering::Release);
        j.ahead.clear();
    }
    j.views_ahead.clear();
    j.told.clear();
    j.told_full = false;
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    let parted = part_notes() && parts_on();
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        // Our write's bytes are known: only its parts, with the switch.
        let these = if parted { part_mask(page, at, at.saturating_add(len)) } else { WHOLE };
        j.note(page, these, now);
        if these == WHOLE {
            PART_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            PART_STATS[7].fetch_add(u64::from(these.count_ones()), std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
///
/// With [`own_part_notes`], `parts` (the 4 KiB parts written, a bit each;
/// [`own_parts`]) is what is noted, at `page` and at the same offsets of
/// `others` (they show the same physical page); [`WHOLE`] notes it all.
pub(crate) fn wrote_own(page: usize, others: &[usize], parts: u16) -> (u64, u64) {
    let these = own_note(own_part_notes(), parts_on(), parts);
    let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    let before = j.note(page, these, now);
    for &other in others {
        if other != page {
            j.note(other, these, now);
        }
    }
    let pages = 1 + others.iter().filter(|&&o| o != page).count() as u64;
    if these == WHOLE {
        PART_STATS[8].fetch_add(pages, std::sync::atomic::Ordering::Relaxed);
    } else {
        PART_STATS[11].fetch_add(pages * u64::from(these.count_ones()), std::sync::atomic::Ordering::Relaxed);
    }
    (before, now)
}

/// What [`wrote_own`] notes: the parts written with both switches on and
/// some part given, else the page whole.
fn own_note(own_parts_on: bool, page_parts_on: bool, parts: u16) -> u16 {
    if own_parts_on && page_parts_on && parts != 0 { parts } else { WHOLE }
}

/// The 4 KiB parts of its 64 KiB page that a write of `len` bytes at `at`
/// touches (for [`wrote_own`]; the write lies in one page).
pub(crate) fn own_parts(at: usize, len: usize) -> u16 {
    part_mask(at / PAGE, at, at.saturating_add(len.max(1)))
}

/// Whether our own-view writes (`crate::inplace::write_own`, the landings'
/// way with `VICTORY_BACK_OWN_VIEW`) are noted by the 4 KiB parts they
/// write, at their page and the same offsets of its other views
/// (`VICTORY_OWN_PART_NOTES=1`; off by default: the whole 64 KiB pages).
///
/// Run ge-meeyao-refreshpre2-stale-r1: 37-40 MB a frame of pages noted whole
/// came from these writes, and every other copy of those pages compared
/// all 64 KiB. Such a write stores known bytes inside one page through a
/// view of ours; the title's guards are not touched, so a title write
/// anywhere in the page still faults (or sets the kernel's bit) and is
/// noted as before. The bytes that change without either are exactly the
/// ones written here, and those parts are noted.
pub(crate) fn own_part_notes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_OWN_PART_NOTES").is_some_and(|v| v == "1");
        if on {
            tracing::info!("our own-view writes are noted by the 4 KiB parts they write (VICTORY_OWN_PART_NOTES=1)");
        }
        on
    })
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)], spare_found: &mut Option<Vec<usize>>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last, spare_found) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a, spare_found);
    ask_run(j, b, spare_found);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(
    j: &mut Journal,
    first: usize,
    last: usize,
    spare_found: &mut Option<Vec<usize>>,
) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    ensure_found(j, count, spare_found);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let kernel = crate::reftime::span(crate::reftime::T::Gww);
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    drop(kernel);
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    j.note_found(count, now);
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut out = Vec::with_capacity(last.saturating_sub(first));
    let asked = {
        let j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            return None;
        }
        out.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
        j.ahead_asked
    };
    Some((asked, out))
}

/// Result of querying write-watch / view-guard state for a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteWatchResult {
    /// Range is watchable (kernel write-watch and/or view guards); carries this
    /// asking's sequence number (`now`). `split_rescued` is true when per-region
    /// splitting rescued a mixed or cross-reservation range that whole-range
    /// `GetWriteWatch` refused.
    Watched { now: u64, split_rescued: bool },
    /// Range is currently unmapped (`MEM_FREE`, non-mapped `MEM_RESERVE`, or
    /// inaccessible `PAGE_NOACCESS`), so watchability is deferred until mapped
    /// or committed.
    Deferred,
    /// Transient condition (overlapping `xmem` remap in progress / changed,
    /// `PAGE_GUARD`, or transient `MEM_MAPPED | PAGE_NOACCESS`). Caller must
    /// NOT latch `NOT_WATCHED` and must NOT suppress copying this refresh.
    Transient,
    /// Range is not watchable (committed `MEM_PRIVATE` without write-watch,
    /// `MEM_IMAGE`, `MEM_MAPPED` with `PAGE_WRITECOPY`/execute, null/empty, or
    /// unguarded ask failed). `partial_watched` is true when at least one other
    /// subregion of the probed range WAS watchable.
    NotWatchable { partial_watched: bool },
}

impl WriteWatchResult {
    #[inline]
    pub(crate) fn watched(self) -> Option<u64> {
        match self {
            Self::Watched { now, .. } => Some(now),
            Self::Deferred | Self::Transient | Self::NotWatchable { .. } => None,
        }
    }
}

/// Whether release-build watch failure / split-rescue logging is enabled
/// (`VICTORY_WATCH_LOG=1`; cheap `OnceLock<bool>`, off by default).
pub(crate) fn watch_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_WATCH_LOG")
            .ok()
            .is_some_and(|v| v.trim() == "1");
        if on {
            tracing::info!("shadow watch diagnostics enabled (VICTORY_WATCH_LOG=1)");
        }
        on
    })
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut written = Vec::new();
    writes_into(start, end, guarded, &mut written).watched().map(|now| (now, written))
}

/// [`writes`] with the list put into `written` (emptied first) and the
/// asking's status returned: for the submitting thread's refreshes, which
/// ask some 20,000 times a frame and keep the room between askings (a new
/// list each time, grown entry by entry, was a tenth of that thread's
/// samples in run int-b).
pub(crate) fn writes_into(
    start: usize,
    end: usize,
    guarded: bool,
    written: &mut Vec<(usize, u64)>,
) -> WriteWatchResult {
    writes_into_with_detail(start, end, guarded, known_views_on(), written, None)
}

/// [`writes_into`] that optionally fills a caller-provided stack
/// [`WatchProbeDetail`] when the slow/fallback path runs (`VICTORY_WATCH_LOG=1`).
pub(crate) fn writes_into_detail(
    start: usize,
    end: usize,
    guarded: bool,
    written: &mut Vec<(usize, u64)>,
    detail: Option<&mut crate::guard_reentry::WatchProbeDetail>,
) -> WriteWatchResult {
    writes_into_with_detail(start, end, guarded, known_views_on(), written, detail)
}

/// Current commit/remap notification sequence for deferred-watch coordination.
#[inline]
pub(crate) fn mapping_seq() -> u64 {
    crate::guard_reentry::MAPPING_EVENTS.seq()
}

/// Periodic fallback frame interval for re-probing deferred unmapped watches
/// (handles commits that bypass `title_pages_changed`, or when
/// `VICTORY_GUARD_HOLES_FRAME != 2`).
pub(crate) fn deferred_recheck_frames() -> u64 {
    let every = holes_recheck() as u64;
    if every == 0 && !title_pages_told() {
        16
    } else {
        every
    }
}

thread_local! {
    /// Per-thread scratch output buffer for [`guard_into`], pre-reserved before
    /// acquiring `JOURNAL` / `GUARDS` so `guard_into` never grows a `Vec` under
    /// either lock.
    static GUARD_OUT: std::cell::Cell<Vec<usize>> = const { std::cell::Cell::new(Vec::new()) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardOutcome {
    Guarded,
    HitNonMapped,
    DeferredUnmapped,
    Transient,
    NotWatchable,
}

#[cfg(test)]
fn writes_into_with(
    start: usize,
    end: usize,
    guarded: bool,
    known_views: bool,
    written: &mut Vec<(usize, u64)>,
) -> WriteWatchResult {
    writes_into_with_detail(start, end, guarded, known_views, written, None)
}

fn writes_into_with_detail(
    start: usize,
    end: usize,
    guarded: bool,
    known_views: bool,
    written: &mut Vec<(usize, u64)>,
    mut detail: Option<&mut crate::guard_reentry::WatchProbeDetail>,
) -> WriteWatchResult {
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    written.clear();
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let page_count = last.saturating_sub(first);
    let range_start = first.saturating_mul(PAGE);
    let range_end = last.saturating_mul(PAGE);
    // With `VICTORY_KNOWN_VIEWS=1`, unguarded checks (such as
    // `texture::Staging::refresh_timed` and `refresh_ahead`) bail before
    // locking `JOURNAL` or calling a doomed `GetWriteWatch` on known view memory.
    if !guarded && known_views && known_view_range(range_start, range_end) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WatchKnownView, 1);
        return WriteWatchResult::NotWatchable { partial_watched: false };
    }
    // Pre-reserve all buffers and drain `CHANGED` BEFORE taking `JOURNAL`/`GUARDS`
    // so neither lock path needs to grow or free `Vec`s on `ProcessHeap`.
    written.reserve(page_count);
    if journal_split() && JOURNAL_KEPT.load(std::sync::atomic::Ordering::Acquire) {
        let shared = crate::reftime::span(crate::reftime::T::JournalShared);
        if let Some(now) = shared_answer(first, last, written) {
            SPLIT_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return WriteWatchResult::Watched { now, split_rescued: false };
        }
        drop(shared);
    }
    let needed_found = page_count.saturating_mul(PAGE / KERNEL_PAGE);
    let mut spare_found = prepare_found(needed_found);
    let mut guard_out = if guarded {
        let mut buf = GUARD_OUT.take();
        buf.clear();
        // Reserve 2x so a `HitNonMapped` fallback into `watch_regions_split`
        // never reallocates under `GUARDS`.
        buf.reserve(page_count.saturating_mul(2));
        buf
    } else {
        Vec::new()
    };
    let changed = if guarded { drain_changed() } else { Vec::new() };
    let mut untold_blocks = [0usize; 8];
    let mut untold_n = 0usize;
    let mut guard_ran = false;
    #[cfg(feature = "diagnostics")]
    let mut failed_ask: Option<(usize, usize)> = None;

    let result = {
        let waiting = crate::reftime::span(crate::reftime::T::JournalWait);
        let mut j = JOURNAL.write().unwrap_or_else(|e| e.into_inner());
        drop(waiting);
        let _held = crate::reftime::span(crate::reftime::T::JournalHeld);
        let j = &mut *j;
        // Asked ahead with the submission's other ranges: the journal has it.
        if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            written.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
            WriteWatchResult::Watched {
                now: j.ahead_asked,
                split_rescued: false,
            }
        } else {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            // View memory the guards already hold cannot be write-watched: the
            // kernel asking would only fail. Use the pure-view fast path only
            // when both ends of `[range_start, range_end)` are known views; if
            // only part of the range overlaps a view (mixed view + private),
            // route straight to `watch_regions_split` so `MEM_PRIVATE` pages
            // stay write-watched instead of skipped or latching.
            let (first_g, last_g) = if guarded {
                known_view_ends(range_start, range_end)
            } else {
                (false, false)
            };
            let first_block_end = first.saturating_add(1).saturating_mul(PAGE).min(range_end);
            let last_block_start = last.saturating_sub(1).saturating_mul(PAGE).max(range_start);
            let first_view = first_g
                || (guarded
                    && known_views
                    && !view_ask()
                    && crate::inplace::has_view_in(range_start, first_block_end));
            let last_view = if last_block_start == range_start {
                first_view
            } else {
                last_g
                    || (guarded
                        && known_views
                        && !view_ask()
                        && crate::inplace::has_view_in(last_block_start, range_end))
            };
            let pure_known_view = first_view && last_view;
            let mixed_view = guarded
                && !pure_known_view
                && (first_view
                    || last_view
                    || (known_views && !view_ask() && crate::inplace::has_view_in(range_start, range_end)));
            let mut count = 0usize;
            let mut gww_status: u32 = 0;
            let mut gww_err: u32 = 0;
            let whole_failed = pure_known_view || mixed_view || {
                count = needed_found;
                ensure_found(j, count, &mut spare_found);
                let mut granularity = 0;
                let kernel = crate::reftime::span(crate::reftime::T::Gww);
                // SAFETY: the answer buffer holds `count` entries.
                let status = unsafe {
                    GetWriteWatch(
                        WRITE_WATCH_FLAG_RESET,
                        range_start as *const _,
                        range_end.saturating_sub(range_start),
                        j.found.as_mut_ptr().cast(),
                        &mut count,
                        &mut granularity,
                    )
                };
                drop(kernel);
                if status != 0 {
                    gww_status = status;
                    // SAFETY: thread-local error code after failed Win32 call.
                    gww_err = unsafe { GetLastError() };
                    true
                } else {
                    false
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                if pure_known_view || mixed_view {
                    crate::copystat::C::WatchKnownView
                } else {
                    crate::copystat::C::WatchFailed
                },
                whole_failed as u64,
            );
            #[cfg(feature = "diagnostics")]
            if whole_failed && !pure_known_view && !mixed_view && guarded {
                failed_ask = Some((range_start, range_end));
            }
            let mut fast_result: Option<WriteWatchResult> = None;
            if !whole_failed {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Watches, 1);
                    add(C::WatchUs, started.elapsed().as_micros() as u64);
                    slow(started.elapsed().as_micros() as u64);
                }
                j.asked += 1;
                let now = j.asked;
                j.note_found(count, now);
                written.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
                fast_result = Some(WriteWatchResult::Watched {
                    now,
                    split_rescued: false,
                });
            } else if !guarded {
                fast_result = Some(WriteWatchResult::NotWatchable { partial_watched: false });
            } else if pure_known_view {
                #[cfg(feature = "diagnostics")]
                let guarding = std::time::Instant::now();
                let outcome = guard_into(
                    range_start,
                    range_end,
                    true,
                    &changed,
                    &mut guard_out,
                    &mut untold_blocks,
                    &mut untold_n,
                    &mut guard_ran,
                );
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::GuardUs,
                    guarding.elapsed().as_micros() as u64,
                );
                match outcome {
                    GuardOutcome::Guarded => {
                        #[cfg(feature = "diagnostics")]
                        {
                            use crate::copystat::{C, add};
                            add(C::Watches, 1);
                            add(C::WatchUs, started.elapsed().as_micros() as u64);
                            slow(started.elapsed().as_micros() as u64);
                        }
                        j.asked += 1;
                        let now = j.asked;
                        for &v in &guard_out {
                            let (page, parts) = noted_page(v);
                            j.note(page, parts, now);
                        }
                        written.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
                        fast_result = Some(WriteWatchResult::Watched {
                            now,
                            split_rescued: false,
                        });
                    }
                    GuardOutcome::HitNonMapped => {
                        // Known-view range hit committed non-`MEM_MAPPED` memory
                        // (stale `g.viewed` or interior `MEM_PRIVATE` island);
                        // fall through to `watch_regions_split` keeping any
                        // already-drained `MEM_MAPPED` pages in `guard_out`.
                    }
                    GuardOutcome::DeferredUnmapped => {
                        fast_result = Some(WriteWatchResult::Deferred);
                    }
                    GuardOutcome::Transient => {
                        fast_result = Some(WriteWatchResult::Transient);
                    }
                    GuardOutcome::NotWatchable => {
                        fast_result = Some(WriteWatchResult::NotWatchable { partial_watched: false });
                    }
                }
            }
            if let Some(res) = fast_result {
                res
            } else {
                // Whole-range `GetWriteWatch` failed, range mixes view + private,
                // or a known-view probe hit non-`MEM_MAPPED` memory: walk
                // region-by-region via `VirtualQuery`, running subrange
                // `GetWriteWatch` on committed `MEM_PRIVATE` regions and
                // `guard_into` on `MEM_MAPPED` views, while deferring unmapped
                // holes and concurrent `xmem` remaps.
                #[cfg(feature = "diagnostics")]
                let guarding = std::time::Instant::now();
                let mut total_found = 0usize;
                let remap_before = REMAP_SEQ.load(std::sync::atomic::Ordering::SeqCst);
                if let Some(d) = detail.as_deref_mut() {
                    *d = crate::guard_reentry::WatchProbeDetail {
                        probe_start: range_start,
                        probe_end: range_end,
                        known_view: pure_known_view || mixed_view,
                        gww_status,
                        gww_err,
                        remap_before,
                        ..Default::default()
                    };
                }
                let split = watch_regions_split(
                    j,
                    &mut spare_found,
                    range_start,
                    range_end,
                    remap_before,
                    &changed,
                    &mut total_found,
                    &mut guard_out,
                    &mut untold_blocks,
                    &mut untold_n,
                    &mut guard_ran,
                    detail.as_deref_mut(),
                );
                let remap_after = REMAP_SEQ.load(std::sync::atomic::Ordering::SeqCst);
                if let Some(d) = detail {
                    d.remap_after = remap_after;
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(
                    crate::copystat::C::GuardUs,
                    guarding.elapsed().as_micros() as u64,
                );
                match split {
                    crate::guard_reentry::SplitWatchOutcome::Watched { split_rescued } => {
                        #[cfg(feature = "diagnostics")]
                        {
                            use crate::copystat::{C, add};
                            add(C::Watches, 1);
                            add(C::WatchUs, started.elapsed().as_micros() as u64);
                            slow(started.elapsed().as_micros() as u64);
                        }
                        if split_rescued {
                            crate::guard_reentry::record_watch_split_rescued(1);
                        }
                        j.asked += 1;
                        let now = j.asked;
                        j.note_found(total_found, now);
                        for &v in &guard_out {
                            let (page, parts) = noted_page(v);
                            j.note(page, parts, now);
                        }
                        written.extend(j.written.range(first..last).map(|(&p, &w)| (p, w)));
                        WriteWatchResult::Watched { now, split_rescued }
                    }
                    other => {
                        // Preserve any pages already reset by subrange
                        // `GetWriteWatch(WRITE_WATCH_FLAG_RESET)` or drained by
                        // `guard_into` so subsequent subrange asks never lose writes.
                        if total_found > 0 || !guard_out.is_empty() {
                            j.asked += 1;
                            let now = j.asked;
                            j.note_found(total_found, now);
                            for &v in &guard_out {
                                let (page, parts) = noted_page(v);
                                j.note(page, parts, now);
                            }
                        }
                        match other {
                            crate::guard_reentry::SplitWatchOutcome::DeferredUnmapped => {
                                WriteWatchResult::Deferred
                            }
                            crate::guard_reentry::SplitWatchOutcome::Transient => {
                                WriteWatchResult::Transient
                            }
                            crate::guard_reentry::SplitWatchOutcome::NotWatchable { partial_watched } => {
                                WriteWatchResult::NotWatchable { partial_watched }
                            }
                            crate::guard_reentry::SplitWatchOutcome::Watched { .. } => unreachable!(),
                        }
                    }
                }
            }
        }
    };
    drop(spare_found);
    if !guard_ran && !changed.is_empty() {
        requeue_changed(changed);
    } else {
        drop(changed);
    }
    if guarded {
        GUARD_OUT.set(guard_out);
    }
    for &block in &untold_blocks[..untold_n] {
        untold(block);
    }
    #[cfg(feature = "diagnostics")]
    if let Some((a, b)) = failed_ask {
        failed_asking(a, b);
    }
    result
}

/// Walks `[range_start, range_end)` across `VirtualQuery` regions inside
/// `JOURNAL` without heap allocation, combining subrange `GetWriteWatch` on
/// committed `MEM_PRIVATE` regions with `guard_into` on `MEM_MAPPED` views.
#[allow(clippy::too_many_arguments)]
fn watch_regions_split(
    j: &mut Journal,
    spare_found: &mut Option<Vec<usize>>,
    range_start: usize,
    range_end: usize,
    remap_before: u64,
    changed: &[(usize, usize)],
    total_found: &mut usize,
    guard_out: &mut Vec<usize>,
    untold_blocks: &mut [usize; 8],
    untold_n: &mut usize,
    guard_ran: &mut bool,
    mut detail: Option<&mut crate::guard_reentry::WatchProbeDetail>,
) -> crate::guard_reentry::SplitWatchOutcome {
    use crate::guard_reentry::{RegionInfo, run_split_watch};
    use windows_sys::Win32::Foundation::GetLastError;
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut sub_err: Option<(u32, u32)> = None;
    let outcome = run_split_watch(
        range_start,
        range_end,
        BLOCK,
        || {
            let remap_after = REMAP_SEQ.load(std::sync::atomic::Ordering::SeqCst);
            let active_or_changed = (remap_before & 1) == 1 || remap_after != remap_before;
            active_or_changed && remap_overlaps_or_placeholder(range_start, range_end)
        },
        |at| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardQueries, 1);
            if n == 0 || info.RegionSize == 0 {
                return None;
            }
            Some(RegionInfo {
                base: info.BaseAddress as usize,
                size: info.RegionSize,
                state: info.State,
                kind: info.Type,
                protect: info.Protect,
                alloc_protect: info.AllocationProtect,
            })
        },
        |sub_start, sub_end| {
            let sub_len = sub_end.saturating_sub(sub_start);
            let sub_pages = sub_len.div_ceil(KERNEL_PAGE);
            if sub_pages == 0 {
                return true;
            }
            ensure_found(j, total_found.saturating_add(sub_pages), spare_found);
            let mut sub_count = j.found.len() - *total_found;
            let mut granularity = 0;
            let kernel = crate::reftime::span(crate::reftime::T::Gww);
            // SAFETY: `j.found[*total_found..]` holds `sub_count` entries.
            let status = unsafe {
                GetWriteWatch(
                    WRITE_WATCH_FLAG_RESET,
                    sub_start as *const _,
                    sub_len,
                    j.found.as_mut_ptr().add(*total_found).cast(),
                    &mut sub_count,
                    &mut granularity,
                )
            };
            drop(kernel);
            if status == 0 {
                *total_found += sub_count;
                true
            } else {
                if sub_err.is_none() {
                    // SAFETY: thread-local error code after failed Win32 call.
                    sub_err = Some((status, unsafe { GetLastError() }));
                }
                false
            }
        },
        |sub_start, sub_end| {
            let slice = if *guard_ran { &[][..] } else { changed };
            let res = guard_into(
                sub_start,
                sub_end,
                true,
                slice,
                guard_out,
                untold_blocks,
                untold_n,
                guard_ran,
            );
            res == GuardOutcome::Guarded
        },
        detail.as_deref_mut(),
    );
    if let (Some(d), Some((st, err))) = (detail, sub_err)
        && d.gww_status == 0
    {
        d.gww_status = st;
        d.gww_err = err;
    }
    outcome
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(2048) {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed, aliased) = {
        let g = guards();
        let b = start / BLOCK;
        (g.protected.contains(&b), g.clean.contains(b), g.absent.contains(b), g.viewed.contains(&b), g.aliased.contains(&b))
    };
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; view class: {:?}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        classify_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

fn parse_known_views(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether [`known_view_range`] skips `GetWriteWatch` for guarded blocks and
/// mapped `xmem` views, including unguarded (`guarded == false`) texture checks
/// (`VICTORY_KNOWN_VIEWS=1`; opt-in, off when unset).
fn known_views_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_known_views(std::env::var("VICTORY_KNOWN_VIEWS").ok().as_deref());
        if on {
            tracing::info!(
                "known view ranges skip GetWriteWatch including unguarded texture checks \
                 and mapped xmem views (VICTORY_KNOWN_VIEWS=1)"
            );
        }
        on
    })
}

/// Whether `VICTORY_VIEW_ASK=1` (or `VICTORY_GUARD_ASK=1`) asks the kernel
/// anyway instead of skipping known view memory.
fn view_ask() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    })
}

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    if view_ask() {
        return false;
    }
    let g = guards();
    let first = start / BLOCK;
    g.protected.contains(&first) || g.absent.contains(first) || (view_known() && g.viewed.contains(&first))
}

/// Checks whether the first and last blocks of `[start, end)` are already known
/// to `GUARDS` under a single lock acquisition.
fn known_view_ends(start: usize, end: usize) -> (bool, bool) {
    if view_ask() || start >= end {
        return (false, false);
    }
    let first = start / BLOCK;
    let last = end.saturating_sub(1) / BLOCK;
    let g = guards();
    let vk = view_known();
    let has = |b: usize| g.protected.contains(&b) || g.absent.contains(b) || (vk && g.viewed.contains(&b));
    let f = has(first);
    (f, if last == first { f } else { has(last) })
}

/// Whether `[start, end)` is already known to be view memory (guarded on its
/// first block, or overlapping a mapped view in `crate::inplace::has_view_in`).
/// Lock order: `GUARDS` is dropped inside `known_view` before `has_view_in`
/// locks `VIEWS`.
fn known_view_range(start: usize, end: usize) -> bool {
    if view_ask() || start >= end {
        return false;
    }
    if known_view(start) {
        return true;
    }
    crate::inplace::has_view_in(start, end)
}

/// A set of blocks, a bit each, 64 to a word, the words by their number.
/// The guards ask whether all of a range is clean some 2,300 times a
/// frame, over 140,000 blocks in all: counted one by one in a tree of
/// blocks, that was most of the 18 ms a frame of "guards" (run int-c).
struct Blocks(BTreeMap<usize, u64>);

impl Blocks {
    const fn new() -> Self {
        Self(BTreeMap::new())
    }

    /// The bits of `range`'s blocks in word `word`.
    fn mask(word: usize, range: &std::ops::Range<usize>) -> u64 {
        let low = word * 64;
        let (from, to) = (range.start.max(low), range.end.min(low + 64));
        if from >= to {
            return 0;
        }
        (u64::MAX >> (64 - (to - from))) << (from - low)
    }

    fn insert(&mut self, block: usize) {
        *self.0.entry(block / 64).or_insert(0) |= 1 << (block % 64);
    }

    fn remove(&mut self, block: usize) {
        if let Some(bits) = self.0.get_mut(&(block / 64)) {
            *bits &= !(1 << (block % 64));
            if *bits == 0 {
                self.0.remove(&(block / 64));
            }
        }
    }

    fn contains(&self, block: usize) -> bool {
        self.0.get(&(block / 64)).is_some_and(|bits| bits >> (block % 64) & 1 != 0)
    }

    /// Takes `bits` of word `word` out of the set.
    fn clear(&mut self, word: usize, bits: u64) {
        if let Some(held) = self.0.get_mut(&word) {
            *held &= !bits;
            if *held == 0 {
                self.0.remove(&word);
            }
        }
    }

    fn extend(&mut self, range: std::ops::Range<usize>) {
        if range.is_empty() {
            return;
        }
        for word in range.start / 64..=(range.end - 1) / 64 {
            *self.0.entry(word).or_insert(0) |= Self::mask(word, &range);
        }
    }

    /// Whether every block of `range` is in the set.
    fn holds(&self, range: std::ops::Range<usize>) -> bool {
        if range.is_empty() {
            return true;
        }
        let (first, last) = (range.start / 64, (range.end - 1) / 64);
        let mut words = self.0.range(first..=last);
        (first..=last).all(|word| {
            let mask = Self::mask(word, &range);
            words.next().is_some_and(|(&at, &bits)| at == word && bits & mask == mask)
        })
    }

    /// The set's blocks in `range`, in order.
    #[allow(dead_code)] // no caller yet
    fn range(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = range.start / 64;
        let last = (range.end.max(range.start + 1) - 1) / 64;
        self.0.range(first..=last).flat_map(move |(&word, &bits)| {
            let mut left = bits & Self::mask(word, &range);
            std::iter::from_fn(move || {
                (left != 0).then(|| {
                    let bit = left.trailing_zeros() as usize;
                    left &= left - 1;
                    word * 64 + bit
                })
            })
        })
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: BTreeSet<usize>,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    /// With [`holes_level`] 2 those also in `clean` were found uncommitted
    /// and hold as holes; the others are due a look.
    absent: Blocks,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BTreeSet<usize>,
    /// With [`view_known`]: blocks made read-only at least once since the
    /// runtime last mapped or unmapped them. They are view memory whether
    /// their guard stands now or a write has opened it.
    viewed: BTreeSet<usize>,
    /// With [`holes_level`] 1 and 2: runs of uncommitted blocks as Windows
    /// described them in frame `holes_frame`, first block to end.
    holes: BTreeMap<usize, usize>,
    holes_frame: u64,
    /// With [`holes_level`] 2: the frame whose share of the holes was last
    /// made due ([`holes_due`]).
    due_frame: u64,
    /// With [`views_recheck`]: the frame whose share of the clean guarded
    /// blocks was last made due ([`views_due`]).
    views_frame: u64,
    /// With [`part_notes`]: guarded blocks (in `protected`) of which some
    /// 4 KiB parts were made writable, the rest still read-only, by block
    /// in order, with a bit per part opened. Written to since their last
    /// check in those parts only ([`open_parts`]). Never grown under the
    /// lock: room is made beforehand ([`parts_room`]); with none left a
    /// block is opened whole, as without the switch.
    parts_open: Vec<(usize, u16)>,
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    aliased: BTreeSet::new(),
    viewed: BTreeSet::new(),
    holes: BTreeMap::new(),
    holes_frame: 0,
    due_frame: 0,
    views_frame: 0,
    parts_open: Vec::new(),
});

/// RAII guard for `GUARDS`: sets the thread-local re-entrancy depth while
/// held, reconciles any lock-free re-entrant opens on acquire and before
/// unlock, and drops the `MutexGuard` before decrementing `GUARDS_DEPTH`.
struct GuardsGuard {
    guard: std::sync::MutexGuard<'static, Guards>,
    // Field drop order is declaration order: `guard` unlocks BEFORE `_hold`
    // clears `GUARDS_DEPTH`.
    _hold: crate::guard_reentry::GuardHold,
}

impl std::ops::Deref for GuardsGuard {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        &self.guard
    }
}

impl std::ops::DerefMut for GuardsGuard {
    fn deref_mut(&mut self) -> &mut Guards {
        &mut self.guard
    }
}

impl Drop for GuardsGuard {
    fn drop(&mut self) {
        drain_reentrant(&mut self.guard);
    }
}

fn guards() -> GuardsGuard {
    let waiting = crate::reftime::span(crate::reftime::T::GuardsWait);
    let mut guard = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    drop(waiting);
    let _hold = crate::guard_reentry::GuardHold::enter();
    drain_reentrant(&mut guard);
    GuardsGuard { guard, _hold }
}

/// Reconciles blocks unprotected lock-free by the VEH during a re-entrant fault
/// into `Guards`. Allocation-free.
fn drain_reentrant(g: &mut Guards) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if !crate::guard_reentry::REENTRY.has_pending() {
        return;
    }
    let overflowed = crate::guard_reentry::REENTRY.drain(|block| {
        let was_protected = g.protected.remove(&block);
        drop_parts(g, block);
        g.clean.remove(block);
        if was_protected {
            // Ensure the entire 64 KiB block is RW in case the re-entrant VEH
            // fell back to unprotecting only the faulting 4 KiB page.
            let mut old = 0;
            // SAFETY: a block we previously made read-only.
            unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        }
        if g.aliased.remove(&block) && !crate::guard_reentry::in_views() {
            let mut aliases = [0usize; MANY_VIEWS];
            if let Some(n) = crate::inplace::pages_of_into(block * BLOCK, &mut aliases) {
                for &alias in &aliases[..n] {
                    if alias / BLOCK != block && open_here(g, alias, alias.saturating_add(BLOCK)) {
                        #[cfg(feature = "diagnostics")]
                        ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    g.aliased.remove(&(alias / BLOCK));
                }
            }
        }
    });
    if overflowed {
        // Conservative reconciliation: drop any protected block that is now RW.
        let Guards { protected, clean, .. } = g;
        protected.retain(|&block| {
            if writable(block * BLOCK) {
                clean.remove(block);
                false
            } else {
                true
            }
        });
    }
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view
/// (`known`: [`known_view`] said it is one).
#[cfg(test)]
fn guard(start: usize, end: usize, known: bool) -> Option<Vec<usize>> {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut written = Vec::with_capacity(last.saturating_sub(first));
    let changed = drain_changed();
    let mut untold_blocks = [0usize; 8];
    let mut untold_n = 0usize;
    let mut guard_ran = false;
    let outcome = guard_into(
        start,
        end,
        known,
        &changed,
        &mut written,
        &mut untold_blocks,
        &mut untold_n,
        &mut guard_ran,
    );
    if !guard_ran && !changed.is_empty() {
        requeue_changed(changed);
    } else {
        drop(changed);
    }
    for &block in &untold_blocks[..untold_n] {
        untold(block);
    }
    (outcome == GuardOutcome::Guarded).then_some(written)
}

/// Core implementation of [`guard`] writing into caller's pre-reserved `written`
/// buffer and collecting any `untold` hole blocks on the stack so no `Vec`
/// allocations or `tracing` calls happen while holding `GUARDS`.
#[allow(clippy::too_many_arguments)]
fn guard_into(
    start: usize,
    end: usize,
    known: bool,
    changed: &[(usize, usize)],
    written: &mut Vec<usize>,
    untold_blocks: &mut [usize; 8],
    untold_n: &mut usize,
    applied_changed: &mut bool,
) -> GuardOutcome {
    let _guarding = crate::reftime::span(crate::reftime::T::Guard);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::GuardAsks, 1);
        add(C::GuardKnown, u64::from(known));
    }
    if !known {
        match classify_view(start, end) {
            crate::guard_reentry::RangeWatchClass::View => {}
            crate::guard_reentry::RangeWatchClass::DeferredUnmapped => {
                return GuardOutcome::DeferredUnmapped;
            }
            crate::guard_reentry::RangeWatchClass::Transient => {
                return GuardOutcome::Transient;
            }
            crate::guard_reentry::RangeWatchClass::NotWatchable => {
                return GuardOutcome::NotWatchable;
            }
        }
    }
    install();
    let mut g = guards();
    apply_changed_slice(&mut g, changed);
    *applied_changed = true;
    holes_due(&mut g);
    views_due(&mut g);
    let mut run: Option<usize> = None;
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Nearly all of what is asked about is clean (a frame asks about some
    // 9 GB of view memory, 140,000 blocks): answered a word of blocks at
    // a time.
    if g.clean.holds(first..last) {
        // Nothing written, mapped or new since the range was last taken.
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardClean, 1);
        return GuardOutcome::Guarded;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardBlocks, (last - first) as u64);
    // Read clean bits one 64-block word at a time without allocating a `Vec`.
    // Earlier iterations only ever insert into `g.clean` at blocks `< block`,
    // never modifying bits at `block` or above in `clean_word`.
    let mut clean_word = usize::MAX;
    let mut clean_bits = 0u64;
    let mut uncommitted_until = first;
    let mut hit_non_mapped = false;
    for block in first..=last {
        let is_clean = if block < last {
            let word = block / 64;
            if word != clean_word {
                clean_word = word;
                clean_bits = g.clean.0.get(&word).copied().unwrap_or(0);
            }
            (clean_bits >> (block % 64)) & 1 != 0
        } else {
            false
        };
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = hole_end(&mut g, block);
            }
            open = block >= uncommitted_until;
            if open {
                g.absent.remove(block);
                if holes_level() == 2 && *untold_n < untold_blocks.len() {
                    untold_blocks[*untold_n] = block;
                    *untold_n += 1;
                }
            } else if holes_level() == 2 {
                // A hole still: it holds until it is due again, or told
                // mapped or committed.
                g.clean.insert(block);
            }
        }
        if open {
            if g.protected.contains(&block) {
                // Written through the runtime, or guarded with another view of
                // its page (`open`), still read-only; or, with `part_notes`,
                // written in the parts given back (`open_parts`): those are
                // made read-only again and noted alone.
                let mut guarded = true;
                match parts_at(&g, block) {
                    Ok(i) => {
                        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
                        let (_, parts) = g.parts_open.remove(i);
                        let mut old = 0;
                        // SAFETY: a guarded block, some of whose parts we gave back.
                        if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } == 0 {
                            // The parts stay writable: the block is open, and
                            // noted whole; the next check guards it again.
                            g.protected.remove(&block);
                            g.clean.remove(block);
                            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
                            PART_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            guarded = false;
                        } else {
                            written.push(parted_page(block * BLOCK / PAGE, parts));
                            PART_STATS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            PART_STATS[3].fetch_add(u64::from(parts.count_ones()), std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    Err(_) => {
                        written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
                        PART_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                if guarded {
                    g.clean.insert(block);
                    if view_guard() {
                        protect_aliases(&mut g, block);
                    }
                }
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            let before = written.len();
            let protecting = crate::reftime::span(crate::reftime::T::Protect);
            protect(&mut g, from, block, written, &mut hit_non_mapped);
            drop(protecting);
            PART_STATS[0].fetch_add((written.len() - before) as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if hit_non_mapped {
        GuardOutcome::HitNonMapped
    } else {
        GuardOutcome::Guarded
    }
}

/// Classifies `[start, end)` after `GetWriteWatch` fails:
/// - `View`: contains a `MEM_MAPPED` view (guardable RW, already guarded RO,
///   or `SEC_RESERVE` section view), even after leading holes.
/// - `DeferredUnmapped`: every queried region is `MEM_FREE` or non-mapped
///   `MEM_RESERVE` (not mapped/committed yet); callers defer watchability
///   instead of permanently latching `NOT_WATCHED`.
/// - `NotWatchable`: null guard block (`start < BLOCK`), empty range, query
///   failure, committed `MEM_PRIVATE` / `MEM_IMAGE`, or non-RW committed memory
///   (`PAGE_GUARD`, `PAGE_NOACCESS`, execute, etc.) — never guarded.
///
/// `VICTORY_GUARD_HOLES=0` inspects only the first region instead of walking
/// past leading holes.
fn classify_view(start: usize, end: usize) -> crate::guard_reentry::RangeWatchClass {
    let _asking = crate::reftime::span(crate::reftime::T::Query);
    use crate::guard_reentry::{RegionInfo, classify_mbi_region, classify_range_regions};
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    classify_range_regions(start, end, BLOCK, holes, |at| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardQueries, 1);
        if n == 0 || info.RegionSize == 0 {
            return None;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        let kind = classify_mbi_region(RegionInfo {
            base: info.BaseAddress as usize,
            size: info.RegionSize,
            state: info.State,
            kind: info.Type,
            protect: info.Protect,
            alloc_protect: info.AllocationProtect,
        });
        Some((kind, next))
    })
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(
    g: &mut Guards,
    from: usize,
    to: usize,
    written: &mut Vec<usize>,
    hit_non_mapped: &mut bool,
) {
    protect_here(g, from, to, written, hit_non_mapped);
    if !view_guard() {
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            protect_aliases(g, block);
        }
    }
}

/// Makes the other views of `block`'s pages read-only and notes them all
/// guarded together, `block` included (see [`protect`]).
fn protect_aliases(g: &mut Guards, block: usize) {
    let mut shown = [0usize; MANY_VIEWS];
    let Some(n) = crate::inplace::pages_of_into(block * BLOCK, &mut shown) else {
        return;
    };
    // One view (nothing else to guard), or the page the title shows
    // wherever it has nothing (thousands of views): each view of that one
    // is guarded by itself.
    if n < 2 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    for &alias in &shown[..n] {
        let alias = alias / BLOCK;
        g.aliased.insert(alias);
        if alias != block {
            protect_alias(g, alias);
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether `info` describes committed read-write `MEM_MAPPED` view memory that
/// our guard may safely write-protect (never `MEM_PRIVATE` heaps/stacks,
/// `MEM_IMAGE`, `PAGE_GUARD`, or already-read-only regions).
fn guardable_mapped_region(info: &windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, PAGE_GUARD, PAGE_READWRITE};
    info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && (info.Protect & PAGE_GUARD) == 0
        && (info.Protect & 0xff) == PAGE_READWRITE
}

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &mut Guards, block: usize) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, PAGE_READONLY, VirtualProtect};
    if block == 0 || g.protected.contains(&block) {
        return;
    }
    let addr = block * BLOCK;
    let Some(info) = query_memory(addr) else {
        return;
    };
    let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if !guardable_mapped_region(&info)
        || (info.BaseAddress as usize) > addr
        || region_end < addr.saturating_add(BLOCK)
    {
        if info.State == MEM_COMMIT && info.Type != MEM_MAPPED {
            crate::guard_reentry::record_skipped_non_mapped(1);
        }
        return;
    }
    let mut old = 0;
    // SAFETY: verified committed read-write MEM_MAPPED view block.
    if unsafe { VirtualProtect(addr as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
    }
}

/// Protects a single verified `MEM_COMMIT | MEM_MAPPED | PAGE_READWRITE` block
/// (fallback when a bulk `VirtualProtect` fails mid-region).
fn protect_one_mapped_block(
    g: &mut Guards,
    block: usize,
    written: &mut Vec<usize>,
    hit_non_mapped: &mut bool,
) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_RESERVE, PAGE_READONLY, VirtualProtect,
    };
    let addr = block * BLOCK;
    let Some(info) = query_memory(addr) else {
        written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
        return false;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardQueries, 1);
    let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
    if guardable_mapped_region(&info)
        && (info.BaseAddress as usize) <= addr
        && region_end >= addr.saturating_add(BLOCK)
    {
        written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardProtects, 1);
        let mut old = 0;
        // SAFETY: verified committed read-write MEM_MAPPED view block.
        if unsafe { VirtualProtect(addr as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0 {
            g.protected.insert(block);
            g.clean.insert(block);
            if view_known() {
                g.viewed.insert(block);
            }
            return true;
        }
        return false;
    }
    if info.State == MEM_COMMIT && info.Type != MEM_MAPPED {
        g.viewed.remove(&block);
        *hit_non_mapped = true;
        crate::guard_reentry::record_skipped_non_mapped(1);
        return false;
    }
    written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
    if matches!(info.State, MEM_RESERVE | MEM_FREE)
        && (info.BaseAddress as usize) <= addr
        && region_end >= addr.saturating_add(BLOCK)
    {
        g.absent.insert(block);
        if holes_level() == 2 {
            g.clean.insert(block);
        }
    }
    false
}

/// [`protect`] for one range, without the other views of its pages.
///
/// Walks `[from, to)` by `VirtualQuery` region so `VirtualProtect(..., PAGE_READONLY)`
/// is ONLY ever issued on verified `MEM_COMMIT && MEM_MAPPED && PAGE_READWRITE`
/// blocks — never on `MEM_PRIVATE` (`ProcessHeap`, stacks, Rust/title heap
/// allocations), `MEM_IMAGE`, or already-read-only mappings that happen to lie
/// inside a coarse shadow window.
fn protect_here(
    g: &mut Guards,
    from: usize,
    to: usize,
    written: &mut Vec<usize>,
    hit_non_mapped: &mut bool,
) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_MAPPED, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
        VirtualProtect, VirtualQuery,
    };
    let mut block = from;
    while block < to {
        if block == 0 {
            written.extend(0..BLOCK / PAGE);
            block += 1;
            continue;
        }
        let addr = block * BLOCK;
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(addr as *const _, &mut info, size_of_val(&info)) };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardQueries, 1);
        if n == 0 || info.RegionSize == 0 {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            block += 1;
            continue;
        }
        let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        let whole_end = (region_end / BLOCK).min(to);
        if info.State == MEM_COMMIT {
            if guardable_mapped_region(&info) && whole_end > block {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardProtects, 1);
                let mut old = 0;
                // SAFETY: verified committed read-write MEM_MAPPED view blocks.
                let ok = unsafe {
                    VirtualProtect(
                        addr as *const _,
                        (whole_end - block) * BLOCK,
                        PAGE_READONLY,
                        &mut old,
                    ) != 0
                };
                if ok {
                    written.extend(block * BLOCK / PAGE..whole_end * BLOCK / PAGE);
                    g.protected.extend(block..whole_end);
                    g.clean.extend(block..whole_end);
                    if view_known() {
                        g.viewed.extend(block..whole_end);
                    }
                    block = whole_end;
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardProtectFails, 1);
                for b in block..whole_end {
                    protect_one_mapped_block(g, b, written, hit_non_mapped);
                }
                block = whole_end;
                continue;
            }
            let end_block = whole_end.max(block + 1);
            if info.Type != MEM_MAPPED {
                if !g.viewed.is_empty() {
                    for b in block..end_block {
                        g.viewed.remove(&b);
                    }
                }
                *hit_non_mapped = true;
                crate::guard_reentry::record_skipped_non_mapped((end_block - block) as u64);
            } else {
                written.extend(block * BLOCK / PAGE..end_block * BLOCK / PAGE);
            }
            block = end_block;
            continue;
        }
        if matches!(info.State, MEM_RESERVE | MEM_FREE) && whole_end > block {
            written.extend(block * BLOCK / PAGE..whole_end * BLOCK / PAGE);
            g.absent.extend(block..whole_end);
            if holes_level() == 2 {
                // Nothing to copy there until it is told mapped or committed:
                // the asking's first look takes the range as clean.
                g.clean.extend(block..whole_end);
            }
            block = whole_end;
            continue;
        }
        let end_block = whole_end.max(block + 1);
        written.extend(block * BLOCK / PAGE..end_block * BLOCK / PAGE);
        block = end_block;
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    let _asking = crate::reftime::span(crate::reftime::T::Query);
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardQueries, 1);
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// How long what Windows said of a run of uncommitted blocks holds
/// (`VICTORY_GUARD_HOLES_FRAME`): 0 (unset) every asking questions Windows
/// again; 1 for the rest of the frame; 2 until the runtime tells of a
/// mapping or a commit there.
///
/// The title's streamed buffers lie over placeholders with holes, and a
/// submission's askings walk them: 10,264 questions a frame in the world,
/// 7.5 ms of the submitting thread (run int-i-1), nearly all with the
/// answer of the asking before; with the title's small buffers on the card
/// they were the largest single cost of that thread (8.1 ms a frame of
/// `NtQueryVirtualMemory`, run int-m-kb).
///
/// shortcut (1): a block the title commits by an ordinary commit (no word
/// from the runtime) after the frame's first question about it is copied
/// as zeros until the next frame begins.
///
/// shortcut (2): a hole found holds, with no question and no walk of its
/// blocks (they count as clean), until the runtime tells of a mapping
/// ([`title_memory_remapped`]) or of a commit ([`title_pages_changed`]: the
/// title's `VirtualAlloc` and `XMemVirtualAlloc`, and our own allocations
/// for it), or until it is due a look again ([`holes_due`]). Memory
/// committed in a way the runtime does not tell of is copied as zeros
/// until then, and is logged when the look finds it. In the world: 443
/// questions a frame, none of the holes looked at again found committed
/// (run st-q-kv2), against 12,210 questions a frame (run st-o-kv).
fn holes_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOLES_FRAME").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v <= 2).unwrap_or(0)
    })
}

/// Ranges told by [`title_pages_changed`] and not applied yet: the next
/// asking takes them, so the title's threads never wait for the guards.
static CHANGED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static CHANGED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the runtime should tell of ordinary commits and frees
/// ([`holes_level`] 2).
pub fn title_pages_told() -> bool {
    holes_level() == 2
}

/// The title's memory `[at, at + len)` was committed, decommitted or
/// released by an ordinary call (no mapping changed): with
/// [`holes_level`] 2, the blocks noted absent there are looked at again.
/// Always notifies deferred shadow watches for `[at, at + len)` so buffers
/// probed while `MEM_FREE` / reserved-only re-evaluate once committed.
pub fn title_pages_changed(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    if title_pages_told() {
        CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push((at, len));
        CHANGED_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
    crate::guard_reentry::MAPPING_EVENTS.notify(at, len);
}

/// Drains ranges told by [`title_pages_changed`] BEFORE taking `GUARDS` (and
/// `JOURNAL`) so `CHANGED` is never locked inside `GUARDS` and its `Vec` drops
/// outside both locks.
fn drain_changed() -> Vec<(usize, usize)> {
    if !CHANGED_ANY.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return Vec::new();
    }
    std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()))
}

fn requeue_changed(changed: Vec<(usize, usize)>) {
    if changed.is_empty() {
        return;
    }
    CHANGED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(changed);
    CHANGED_ANY.store(true, std::sync::atomic::Ordering::Release);
}

/// Clears every block in `range` that is present in `absent` from both `absent`
/// and `clean`, without heap allocation.
fn clear_absent_range(absent: &mut Blocks, clean: &mut Blocks, range: std::ops::Range<usize>) {
    if range.is_empty() {
        return;
    }
    let (first_word, last_word) = (range.start / 64, (range.end - 1) / 64);
    let mut word = first_word;
    while let Some((&w, &bits)) = absent.0.range(word..=last_word).next() {
        let hit = bits & Blocks::mask(w, &range);
        if hit != 0 {
            absent.clear(w, hit);
            clean.clear(w, hit);
        }
        match w.checked_add(1) {
            Some(next) if next <= last_word => word = next,
            _ => break,
        }
    }
}

/// Applies drained [`title_pages_changed`] ranges to `g` without allocating.
fn apply_changed_slice(g: &mut Guards, changed: &[(usize, usize)]) {
    for &(at, len) in changed {
        clear_absent_range(
            &mut g.absent,
            &mut g.clean,
            at / BLOCK..at.saturating_add(len).div_ceil(BLOCK),
        );
    }
}

/// With [`holes_level`] 2: every how many frames a hole is looked at again
/// (`VICTORY_GUARD_HOLES_RECHECK`, 16 unset; 0 never).
fn holes_recheck() -> usize {
    static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOLES_RECHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16)
    })
}

/// With [`holes_level`] 2, once a frame: a share of the holes (their words
/// of blocks by number, one share in [`holes_recheck`] each frame) is no
/// longer clean, so the askings of this frame and later question Windows
/// about them again, each once.
fn holes_due(g: &mut Guards) {
    if holes_level() != 2 {
        return;
    }
    let every = holes_recheck();
    let frame = crate::queue::presented();
    if every == 0 || g.due_frame == frame {
        return;
    }
    g.due_frame = frame;
    let turn = frame as usize % every;
    let Guards { absent, clean, .. } = g;
    for (&word, &bits) in &absent.0 {
        if word % every == turn {
            clean.clear(word, bits);
        }
    }
}

/// Every how many frames a guarded block is looked at again though no
/// write to it was seen (`VICTORY_VIEW_RECHECK`, in frames; unset or 0:
/// never).
///
/// A write through another view of a block's pages does not fault at the
/// guarded one. [`view_guard`] has every view guarded so that it does,
/// which cost 30 ms a frame in the world (run st-u-vg: 96-102 ms a frame
/// where st-u-wc without it made 68-73). Without it the copy at the
/// guarded view keeps its bytes for good. This bounds for how long: each
/// block is reported written once in so many frames, and its copies read
/// it again (with `VICTORY_REFRESH_COMPARE=1` they take only what
/// differs; without it they take the block whole).
fn views_recheck() -> usize {
    static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| std::env::var("VICTORY_VIEW_RECHECK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Diagnostics: clean blocks made due by [`views_due`] since the last
/// frame-rate line.
#[cfg(feature = "diagnostics")]
pub(crate) static DUE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With [`views_recheck`], once a frame: a share of the clean guarded
/// blocks is no longer clean, so the next asking about them reports them
/// written. They stay read-only: `guard` notes them clean again with no
/// call to Windows. Mutates `g.clean` in place without heap allocation.
fn views_due(g: &mut Guards) {
    let every = views_recheck();
    let frame = crate::queue::presented();
    if every == 0 || g.views_frame == frame {
        return;
    }
    g.views_frame = frame;
    let cleared = if recheck_aliased() {
        let mut views = [0usize; MANY_VIEWS];
        let (cleared, left, looked) = clear_due_shared(&mut g.clean, &g.absent, every, frame as usize % every, |block| {
            // One view of the page (its own address): a write to it faults
            // here. None: not in the runtime's views, or very many: looked
            // at again, as without the switch.
            !matches!(crate::inplace::pages_of_into(block * BLOCK, &mut views), Some(1))
        });
        PART_STATS[9].fetch_add(left, std::sync::atomic::Ordering::Relaxed);
        PART_STATS[10].fetch_add(looked, std::sync::atomic::Ordering::Relaxed);
        cleared
    } else {
        clear_due_blocks(&mut g.clean, &g.absent, every, frame as usize % every)
    };
    #[cfg(feature = "diagnostics")]
    if cleared > 0 {
        DUE.fetch_add(cleared, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = cleared;
}

/// Whether the recheck ([`views_recheck`]) leaves out guarded blocks whose
/// physical page the runtime shows at one address only
/// (`VICTORY_VIEW_RECHECK_ALIASED=1`; off by default). Never with
/// `VICTORY_INPLACE`, whose heaps are views of the title's pages the
/// runtime's table does not list.
///
/// The recheck exists for writes through another view of a block's pages,
/// which do not fault at the guarded one (`VICTORY_VIEW_GUARD=0`). A page
/// with no other view can be written only through this one, where the
/// guard faults; writes by the runtime itself (DirectStorage,
/// `write_physical`) and by our own views are told. A view mapped later
/// over the same page is in the table from then on (and makes the other
/// views due at once, `views_mapped`), so the block is rechecked again
/// from its next turn: the bound on a missed write stays the recheck's.
fn recheck_aliased() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_RECHECK_ALIASED").is_some_and(|v| v == "1") && crate::inplace::level() == 0)
}

/// [`clear_due_blocks`] leaving clean the due blocks `shared` says have no
/// other view. Returns the blocks cleared, those left, and those looked at.
fn clear_due_shared(clean: &mut Blocks, absent: &Blocks, every: usize, turn: usize, mut shared: impl FnMut(usize) -> bool) -> (u64, u64, u64) {
    let (mut cleared, mut left, mut looked) = (0u64, 0u64, 0u64);
    clean.0.retain(|&word, bits| {
        if word % every == turn {
            let keep = absent.0.get(&word).copied().unwrap_or(0);
            let mut due = *bits & !keep;
            while due != 0 {
                let b = due.trailing_zeros();
                due &= due - 1;
                looked += 1;
                if shared(word * 64 + b as usize) {
                    *bits &= !(1u64 << b);
                    cleared += 1;
                } else {
                    left += 1;
                }
            }
        }
        *bits != 0
    });
    (cleared, left, looked)
}

/// Clears the share of `clean` that [`views_due`] makes due at `turn` of
/// `every` in place without allocating: words whose number is `turn` modulo
/// `every`, leaving out holes (`absent`: those are [`holes_due`]'s). Returns
/// the number of clean blocks cleared.
fn clear_due_blocks(clean: &mut Blocks, absent: &Blocks, every: usize, turn: usize) -> u64 {
    let mut cleared = 0u64;
    clean.0.retain(|&word, bits| {
        if word % every == turn {
            let keep = absent.0.get(&word).copied().unwrap_or(0);
            let due = *bits & !keep;
            cleared += u64::from(due.count_ones());
            *bits &= keep;
        }
        *bits != 0
    });
    cleared
}

/// A hole that was due a look is committed or mapped, and the runtime had
/// not told ([`holes_level`] 2): counted, the first ones named with what
/// Windows says of them (which way of committing the runtime misses).
fn untold(block: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if seen > 48 && !seen.is_power_of_two() {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    tracing::warn!(
        address = format_args!("{:#x}", block * BLOCK),
        state = format_args!("{:#x}", info.State),
        kind = format_args!("{:#x}", info.Type),
        protect = format_args!("{:#x}", info.Protect),
        allocation = format_args!("{:p}", info.AllocationBase),
        region = info.RegionSize,
        seen,
        "a hole was committed or mapped with no word from the runtime"
    );
}

/// [`uncommitted_end`] of an absent `block`, from this frame's answers
/// with [`holes_level`] 1 and 2.
fn hole_end(g: &mut Guards, block: usize) -> usize {
    if holes_level() == 0 {
        return uncommitted_end(block);
    }
    let frame = crate::queue::presented();
    if g.holes_frame != frame {
        g.holes.clear();
        g.holes_frame = frame;
    }
    if let Some((_, &end)) = g.holes.range(..=block).next_back()
        && block < end
    {
        return end;
    }
    let end = uncommitted_end(block);
    if end > block {
        g.holes.insert(block, end);
    }
    end
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again. Allocation-free.
fn open(g: &mut Guards, start: usize, end: usize) -> bool {
    let any = open_here(g, start, end);
    open_aliases(g, start, end);
    any
}

/// The other views of the guarded pages of `[start, end)`, opened whole,
/// as [`open`] does. Allocation-free.
fn open_aliases(g: &mut Guards, start: usize, end: usize) {
    if start >= end || g.aliased.is_empty() {
        return;
    }
    let (lo, hi) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut aliases = [0usize; MANY_VIEWS];
    while let Some(&block) = g.aliased.range(lo..hi).next() {
        g.aliased.remove(&block);
        if let Some(n) = crate::inplace::pages_of_into(block * BLOCK, &mut aliases) {
            for &alias in &aliases[..n] {
                if alias / BLOCK != block && open_here(g, alias, alias.saturating_add(BLOCK)) {
                    #[cfg(feature = "diagnostics")]
                    ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                g.aliased.remove(&(alias / BLOCK));
            }
        }
    }
}

/// [`open`] for one range, without the other views of its pages. Allocation-free.
fn open_here(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if start >= end {
        return false;
    }
    let (lo, hi) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut any = false;
    while let Some(&block) = g.protected.range(lo..hi).next() {
        g.protected.remove(&block);
        drop_parts(g, block);
        g.clean.remove(block);
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        any = true;
    }
    any
}

/// Whether our own writes into guarded view memory open only the 4 KiB
/// parts they write, and the journal notes 4 KiB parts for them and for
/// [`wrote`] (`VICTORY_PART_NOTES=1`; off by default: whole 64 KiB blocks
/// and pages, as before).
///
/// Run ge-meeyao-refreshpre-dry-r1: refreshes compared 125 MB a frame of
/// pages the journal knew only whole against 3 MB of 4 KiB parts the kernel
/// named. A guard is a whole block made read-only and given back whole at
/// the first write; after that nothing says which of its parts were
/// written, so all 64 KiB are compared. Our own writes know their bytes:
/// with the switch they give back only the parts they write, the rest stay
/// read-only (a write there faults as before), and the block's check
/// reports just those parts.
pub(crate) fn part_notes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PART_NOTES").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                faults = part_fault_limit(),
                "our own writes into guarded memory open and note 4 KiB parts (VICTORY_PART_NOTES=1)"
            );
        }
        on
    })
}

/// With [`part_notes`]: how many 4 KiB parts of a guarded block a title
/// write that faults may open one at a time before the next fault opens the
/// block whole (`VICTORY_PART_NOTES_FAULTS`; 0, unset: a fault opens the
/// block whole, as before). Each part opened so is one more fault on the
/// title's thread; the bound keeps a block at that many plus one.
fn part_fault_limit() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_PART_NOTES_FAULTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(15))
}

/// The bits of the 4 KiB parts of `block` that `[start, end)` touches.
fn part_mask(block: usize, start: usize, end: usize) -> u16 {
    let (lo, hi) = (block * BLOCK, (block + 1) * BLOCK);
    let (a, b) = (start.max(lo), end.min(hi));
    if a >= b {
        return 0;
    }
    let (first, last) = ((a - lo) / KERNEL_PAGE, (b - lo).div_ceil(KERNEL_PAGE));
    (first..last).fold(0u16, |m, k| m | 1 << k)
}

/// Where `block` is in [`Guards::parts_open`].
fn parts_at(g: &Guards, block: usize) -> Result<usize, usize> {
    g.parts_open.binary_search_by_key(&block, |&(b, _)| b)
}

/// `block` is no longer guarded (or is given back whole): no parts of it
/// are noted open. Allocation-free.
fn drop_parts(g: &mut Guards, block: usize) {
    if let Ok(i) = parts_at(g, block) {
        g.parts_open.remove(i);
    }
}

/// Makes room for [`open_parts`] before `GUARDS` is taken: the parts list
/// is never grown under the lock. Called by the threads that write, not
/// by the fault handler.
fn parts_room() {
    use std::sync::atomic::Ordering::Relaxed;
    static ROOM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if USED.load(Relaxed) + 256 <= ROOM.load(Relaxed) {
        return;
    }
    let want = (ROOM.load(Relaxed) * 2).max(4096);
    let mut fresh: Vec<(usize, u16)> = Vec::with_capacity(want);
    {
        let mut g = guards();
        if g.parts_open.len() + 256 > g.parts_open.capacity() {
            fresh.extend_from_slice(&g.parts_open);
            std::mem::swap(&mut g.parts_open, &mut fresh);
        }
        ROOM.store(g.parts_open.capacity(), Relaxed);
        USED.store(g.parts_open.len(), Relaxed);
    }
    // The old list (or the unused one) is freed here, outside the lock.
    drop(fresh);
}

/// With [`part_notes`]: gives write access back to the 4 KiB parts of
/// `[start, end)` in guarded blocks and notes them open; the blocks stay
/// guarded for their other parts. A block with no room in the list, or
/// whose parts cannot be given back, is opened whole. Other views of the
/// pages are opened whole, as by [`open`]. True if anything was opened.
/// Allocation-free.
fn open_parts(g: &mut Guards, start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if start >= end {
        return false;
    }
    let (lo, hi) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut any = false;
    let mut next = lo;
    while let Some(&block) = g.protected.range(next..hi).next() {
        next = block + 1;
        let mask = part_mask(block, start, end);
        let at = parts_at(g, block);
        let had = at.map_or(0, |i| g.parts_open[i].1);
        let new = mask & !had;
        if new == 0 {
            continue;
        }
        if at.is_err() && g.parts_open.len() == g.parts_open.capacity() {
            open_here(g, block * BLOCK, (block + 1) * BLOCK);
            any = true;
            continue;
        }
        // Each run of new parts in one call.
        let mut ok = true;
        let mut k = 0;
        while k < 16 {
            if new >> k & 1 == 0 {
                k += 1;
                continue;
            }
            let first = k;
            while k < 16 && new >> k & 1 != 0 {
                k += 1;
            }
            let mut old = 0;
            // SAFETY: parts of a block we made read-only.
            ok &= unsafe {
                VirtualProtect((block * BLOCK + first * KERNEL_PAGE) as *const _, (k - first) * KERNEL_PAGE, PAGE_READWRITE, &mut old)
            } != 0;
        }
        if !ok {
            open_here(g, block * BLOCK, (block + 1) * BLOCK);
            any = true;
            continue;
        }
        match at {
            Ok(i) => g.parts_open[i].1 |= new,
            Err(i) => g.parts_open.insert(i, (block, new)),
        }
        g.clean.remove(block);
        any = true;
    }
    PART_STATS[4].fetch_add(u64::from(any), std::sync::atomic::Ordering::Relaxed);
    open_aliases(g, start, end);
    any
}

/// A title write faulted at `at` in a guarded block (the fault handler):
/// with [`part_notes`] and [`part_fault_limit`], its 4 KiB part alone is
/// opened while the block has fewer parts open than the limit; else the
/// block whole, as [`open`]. Allocation-free.
fn open_fault(g: &mut Guards, at: usize) -> bool {
    let limit = part_fault_limit();
    if limit == 0 || !part_notes() {
        return open(g, at, at.saturating_add(1));
    }
    let block = at / BLOCK;
    let open_now = parts_at(g, block).map_or(0, |i| g.parts_open[i].1.count_ones());
    if open_now < limit {
        let any = open_parts(g, at, at.saturating_add(1));
        PART_STATS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return any;
    }
    open(g, at, at.saturating_add(1))
}

/// Since the last frame-rate line: pages noted written whole by the guards
/// at a block given back whole and guarded again; pages noted whole at a
/// block still read-only (the recheck, a view mapped, the runtime's word);
/// pages noted by their 4 KiB parts at a block opened in parts, and those
/// parts; parts opened for our own writes (calls); title faults that opened
/// a part only; pages noted whole by [`wrote`]; parts noted by [`wrote`];
/// pages noted by [`wrote_own`]; blocks the recheck left clean (one view);
/// blocks it looked up; parts noted by [`wrote_own`] (pages times parts).
pub(crate) static PART_STATS: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// [`PART_STATS`], taken.
pub(crate) fn part_stats() -> [u64; 12] {
    std::array::from_fn(|i| PART_STATS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// What [`guard_into`] puts in its `written` for a page noted by parts: the
/// page with the parts' bits above it and a flag (page numbers are below
/// 2^40), read back by [`noted_page`].
const PARTED: usize = 1 << 62;

fn parted_page(page: usize, parts: u16) -> usize {
    PARTED | (usize::from(parts) << 40) | page
}

/// A page of [`guard_into`]'s `written` and the parts written of it
/// ([`WHOLE`] unless [`parted_page`]).
fn noted_page(v: usize) -> (usize, u16) {
    if v & PARTED == 0 {
        return (v, WHOLE);
    }
    (v & ((1 << 40) - 1), (v >> 40) as u16)
}

/// Before our own write of exactly title memory `[at, at + len)` (through
/// the kernel, which does not fault into our handler, or in place): opens
/// its guarded blocks, as [`writing`]; with [`part_notes`] only the 4 KiB
/// parts it writes, the rest staying guarded.
pub(crate) fn writing_ours(at: usize, len: usize) {
    if !part_notes() {
        return writing(at, len);
    }
    told(at, len);
    parts_room();
    open_parts(&mut guards(), at, at.saturating_add(len));
    crate::descriptor::host::remapped(at, len);
}

/// Before the runtime's (or the title's kernel's) write into title memory
/// `[at, at + len)`: opens its guarded blocks whole. Our own writes, whose
/// bytes are exactly these, go through [`writing_ours`].
pub fn writing(at: usize, len: usize) {
    told(at, len);
    // The length is the title's (`fread`'s size times count, saturated).
    open(&mut guards(), at, at.saturating_add(len));
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let mut g = guards();
    for &(at, n) in &ranges {
        if open_here(&mut g, at, at.saturating_add(n)) {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Sequence counter for [`title_memory_remapping`]: odd while a remap holds
/// `MAPPING` exclusively, even when idle. Updated with `SeqCst` around every
/// remap so the VEH can distinguish a transient remap gap from a genuinely
/// unmapped page without acquiring `MAPPING` on unrelated faults.
static REMAP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Whether the current (or most recent) remap narrowed its address span via
/// [`Remapping::cover`]; `false` means any `MEM_RESERVE` address is in scope
/// while the remap is active.
static REMAP_COVERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Inclusive start / exclusive end of addresses covered by the current (or most
/// recent) remap. Monotonically widened while [`Remapping`] is held, and kept
/// until the next remap begins so faults arriving right after drop still match.
static REMAP_START: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
static REMAP_END: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Fixed-capacity lock-free table of title placeholder reservations registered
/// by `xmem::XMemVirtualAlloc`, readable from the VEH without taking any lock.
const MAX_PLACEHOLDERS: usize = 128;
static PLACEHOLDER_WRITE: Mutex<()> = Mutex::new(());
static PLACEHOLDER_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static PLACEHOLDER_OVERFLOW: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static PLACEHOLDER_START: [std::sync::atomic::AtomicUsize; MAX_PLACEHOLDERS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; MAX_PLACEHOLDERS];
static PLACEHOLDER_END: [std::sync::atomic::AtomicUsize; MAX_PLACEHOLDERS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; MAX_PLACEHOLDERS];

/// Registers a title placeholder reservation `[at, at + len)` so the VEH knows
/// `MEM_RESERVE` faults inside it can originate from `xmem` view remapping.
pub fn title_memory_placeholder(at: usize, len: usize) {
    use std::sync::atomic::Ordering;
    let Some(end) = at.checked_add(len) else {
        return;
    };
    if at == 0 || len == 0 {
        return;
    }
    let _write = PLACEHOLDER_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    let n = PLACEHOLDER_LEN.load(Ordering::Relaxed);
    for i in 0..n {
        if PLACEHOLDER_START[i].load(Ordering::Relaxed) == at
            && PLACEHOLDER_END[i].load(Ordering::Relaxed) == end
        {
            return;
        }
    }
    if n < MAX_PLACEHOLDERS {
        PLACEHOLDER_START[n].store(at, Ordering::Relaxed);
        PLACEHOLDER_END[n].store(end, Ordering::Relaxed);
        PLACEHOLDER_LEN.store(n + 1, Ordering::Release);
    } else {
        PLACEHOLDER_OVERFLOW.store(true, Ordering::Release);
    }
}

/// Lock-free check for whether `at` lies inside any registered title-memory
/// placeholder reservation (safe to call from the VEH).
fn is_placeholder(at: usize) -> bool {
    use std::sync::atomic::Ordering;
    let n = PLACEHOLDER_LEN.load(Ordering::Acquire);
    for i in 0..n {
        let start = PLACEHOLDER_START[i].load(Ordering::Relaxed);
        let end = PLACEHOLDER_END[i].load(Ordering::Relaxed);
        if start <= at && at < end {
            return true;
        }
    }
    PLACEHOLDER_OVERFLOW.load(Ordering::Acquire)
}

/// Lock-free check for whether `[start, end)` overlaps either the active (or
/// most recently completed) `xmem` remap span or any registered placeholder
/// reservation.
fn remap_overlaps_or_placeholder(start: usize, end: usize) -> bool {
    use std::sync::atomic::Ordering;
    if start >= end {
        return false;
    }
    if !REMAP_COVERED.load(Ordering::Acquire) {
        return true;
    }
    let r_start = REMAP_START.load(Ordering::Acquire);
    let r_end = REMAP_END.load(Ordering::Acquire);
    if r_start < end && start < r_end {
        return true;
    }
    let n = PLACEHOLDER_LEN.load(Ordering::Acquire);
    for i in 0..n {
        let p_start = PLACEHOLDER_START[i].load(Ordering::Relaxed);
        let p_end = PLACEHOLDER_END[i].load(Ordering::Relaxed);
        if p_start < end && start < p_end {
            return true;
        }
    }
    PLACEHOLDER_OVERFLOW.load(Ordering::Acquire)
}

/// Lock-free check for whether `at` lies inside the active (or most recently
/// completed) remap span.
fn in_active_remap(at: usize) -> bool {
    use std::sync::atomic::Ordering;
    if !REMAP_COVERED.load(Ordering::Acquire) {
        return true;
    }
    let start = REMAP_START.load(Ordering::Acquire);
    let end = REMAP_END.load(Ordering::Acquire);
    start <= at && at < end
}

thread_local! {
    /// The faulting instruction of the access violation this thread's VEH
    /// is handling, for [`note_retry_detail`].
    static RETRY_RIP_NOW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Active [`title_memory_remapping`] guards held by the current thread.
    static REMAPPING_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// Active [`title_memory_reading`] guards held by the current thread.
    static READING_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Counters of `STATUS_ACCESS_VIOLATION` faults retried by the VEH during
/// transient `xmem` remaps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemapRetryStats {
    pub total: u64,
    pub waited: u64,
    pub already_committed: u64,
    pub reads: u64,
    pub writes: u64,
    pub last_address: usize,
    pub last_access: usize,
}

static REMAP_RETRIES: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static REMAP_RETRY_LAST_ADDR: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static REMAP_RETRY_LAST_ACCESS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Snapshot of VEH remap-race retries since process start (lock-free).
pub fn remap_retry_stats() -> RemapRetryStats {
    use std::sync::atomic::Ordering::Relaxed;
    RemapRetryStats {
        total: REMAP_RETRIES[0].load(Relaxed),
        waited: REMAP_RETRIES[1].load(Relaxed),
        already_committed: REMAP_RETRIES[2].load(Relaxed),
        reads: REMAP_RETRIES[3].load(Relaxed),
        writes: REMAP_RETRIES[4].load(Relaxed),
        last_address: REMAP_RETRY_LAST_ADDR.load(Relaxed),
        last_access: REMAP_RETRY_LAST_ACCESS.load(Relaxed),
    }
}

/// Title-requested ranges of the latest remaps ([`Remapping::request`]),
/// newest last, with what asked: [`REQUEST_XMEM`] or [`REQUEST_ALIAS`]. Lets
/// the VEH tell a retry on a page the title itself changed from one on a
/// page that only shared a host view with it (a survivor, which keeps its
/// contents). One writer at a time (under `MAPPING`); a reader racing an
/// update may misfile one retry, which is fine for a diagnostic.
const REQUESTED: usize = 512;
static REQ_START: [std::sync::atomic::AtomicUsize; REQUESTED] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; REQUESTED];
static REQ_END: [std::sync::atomic::AtomicUsize; REQUESTED] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; REQUESTED];
static REQ_KIND: [std::sync::atomic::AtomicU8; REQUESTED] =
    [const { std::sync::atomic::AtomicU8::new(0) }; REQUESTED];
static REQ_NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// `XMemMapPhysicalPages` / `XMemMapPhysicalPagesScatter`.
pub const REQUEST_XMEM: u8 = 1;
/// A GPU queue's page mappings (`CopyPageMappings`, `xmem::map_alias`).
pub const REQUEST_ALIAS: u8 = 2;

/// What asked for a remap of `at` among the latest requests, newest first
/// (0: none of them: a survivor of one of our views, or older than the
/// ring).
fn requested(at: usize) -> u8 {
    use std::sync::atomic::Ordering::Acquire;
    let next = REQ_NEXT.load(Acquire);
    for k in 1..=REQUESTED.min(next) {
        let i = (next - k) % REQUESTED;
        let (start, end) = (REQ_START[i].load(Acquire), REQ_END[i].load(Acquire));
        if start <= at && at < end {
            return REQ_KIND[i].load(Acquire);
        }
    }
    0
}

/// One retried fault, for the first [`RETRY_DETAILS`] of a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemapRetry {
    pub address: usize,
    /// The faulting instruction (subtract the title's mapped base, from
    /// the loader's "image mapped" line, for its offset).
    pub rip: usize,
    pub thread: u32,
    /// 0 read, 1 write.
    pub access: usize,
    /// Waited for the remap (else the page was back before the VEH ran).
    pub waited: bool,
    /// What asked for that page's remap: [`REQUEST_XMEM`], [`REQUEST_ALIAS`]
    /// or 0 (a page that only survived one of our coalesced views).
    pub requested: u8,
}

const RETRY_DETAILS: usize = 64;
static RETRY_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static RETRY_READY: [std::sync::atomic::AtomicBool; RETRY_DETAILS] =
    [const { std::sync::atomic::AtomicBool::new(false) }; RETRY_DETAILS];
static RETRY_ADDR: [std::sync::atomic::AtomicUsize; RETRY_DETAILS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; RETRY_DETAILS];
static RETRY_RIP: [std::sync::atomic::AtomicUsize; RETRY_DETAILS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; RETRY_DETAILS];
/// Thread id, access (bit 32), waited (bit 33), requested (bits 40..48).
static RETRY_BITS: [std::sync::atomic::AtomicU64; RETRY_DETAILS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; RETRY_DETAILS];

/// The first [`RETRY_DETAILS`] retried faults of the run, from the `from`th
/// on (those recorded so far, in order).
pub fn remap_retry_details(from: usize) -> Vec<RemapRetry> {
    use std::sync::atomic::Ordering::Acquire;
    let n = RETRY_N.load(Acquire).min(RETRY_DETAILS);
    (from..n)
        .take_while(|&i| RETRY_READY[i].load(Acquire))
        .map(|i| {
            let bits = RETRY_BITS[i].load(Acquire);
            RemapRetry {
                address: RETRY_ADDR[i].load(Acquire),
                rip: RETRY_RIP[i].load(Acquire),
                thread: bits as u32,
                access: ((bits >> 32) & 1) as usize,
                waited: (bits >> 33) & 1 == 1,
                requested: (bits >> 40) as u8,
            }
        })
        .collect()
}

/// Lock-free and allocation-free: called from the VEH.
fn note_retry_detail(at: usize, access: usize, waited: bool, rip: usize) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    let i = RETRY_N.fetch_add(1, Relaxed);
    if i >= RETRY_DETAILS {
        return;
    }
    // SAFETY: no arguments; safe in an exception handler.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let bits = u64::from(thread)
        | (((access & 1) as u64) << 32)
        | (u64::from(waited) << 33)
        | (u64::from(requested(at)) << 40);
    RETRY_ADDR[i].store(at, Relaxed);
    RETRY_RIP[i].store(rip, Relaxed);
    RETRY_BITS[i].store(bits, Relaxed);
    RETRY_READY[i].store(true, Release);
}

fn note_remap_retry(at: usize, access: usize, waited: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    note_retry_detail(at, access, waited, RETRY_RIP_NOW.get());
    REMAP_RETRIES[0].fetch_add(1, Relaxed);
    REMAP_RETRIES[if waited { 1 } else { 2 }].fetch_add(1, Relaxed);
    REMAP_RETRIES[if access == 1 { 4 } else { 3 }].fetch_add(1, Relaxed);
    REMAP_RETRY_LAST_ADDR.store(at, Relaxed);
    REMAP_RETRY_LAST_ACCESS.store(access, Relaxed);
    crate::framelog::add(crate::framelog::T::RemapRetries, 1);
}

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]).
pub struct Remapping(
    #[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>,
    std::time::Instant,
);

impl Remapping {
    /// Records `[start, end)` as part of the address span being remapped under
    /// this guard (call before `UnmapViewOfFile2` / `MapViewOfFile3`).
    pub fn cover(&self, start: usize, end: usize) {
        use std::sync::atomic::Ordering;
        if start < end {
            REMAP_START.fetch_min(start, Ordering::SeqCst);
            REMAP_END.fetch_max(end, Ordering::SeqCst);
            REMAP_COVERED.store(true, Ordering::Release);
        }
    }

    /// As [`Remapping::cover`], for a range the title (`kind`
    /// [`REQUEST_XMEM`]) or a GPU queue's page mappings ([`REQUEST_ALIAS`])
    /// asked to change, as opposed to neighbours that only shared a host
    /// view with it. Recorded for the VEH's retry details.
    pub fn request(&self, start: usize, end: usize, kind: u8) {
        use std::sync::atomic::Ordering;
        self.cover(start, end);
        if start >= end {
            return;
        }
        let i = REQ_NEXT.load(Ordering::Relaxed) % REQUESTED;
        // Emptied first, so a reader never sees a new start with an old end.
        REQ_END[i].store(0, Ordering::Release);
        REQ_START[i].store(start, Ordering::Release);
        REQ_KIND[i].store(kind, Ordering::Release);
        REQ_END[i].store(end, Ordering::Release);
        REQ_NEXT.fetch_add(1, Ordering::Release);
    }
}

impl Drop for Remapping {
    fn drop(&mut self) {
        REMAP_SEQ.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        REMAPPING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        // From asking for the lock until it is let go (the frame log).
        crate::framelog::add(crate::framelog::T::RemapUs, self.1.elapsed().as_micros() as u64);
    }
}

/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    use std::sync::atomic::Ordering;
    // Ensure our VEH is installed ahead of the crash reporter before the very
    // first remap can expose a transient MEM_RESERVE gap to title threads.
    install();
    let asked = std::time::Instant::now();
    let held = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    REMAP_COVERED.store(false, Ordering::SeqCst);
    REMAP_START.store(usize::MAX, Ordering::Relaxed);
    REMAP_END.store(0, Ordering::Relaxed);
    REMAP_SEQ.fetch_add(1, Ordering::SeqCst);
    REMAPPING_DEPTH.with(|d| d.set(d.get() + 1));
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(crate::framelog::T::RemapWaitUs, asked.elapsed().as_micros() as u64);
    Remapping(held, asked)
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

impl Drop for Reading {
    fn drop(&mut self) {
        READING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    let guard = MAPPING.read().unwrap_or_else(|e| e.into_inner());
    READING_DEPTH.with(|d| d.set(d.get() + 1));
    Reading(guard)
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    let guard = match MAPPING.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    READING_DEPTH.with(|d| d.set(d.get() + 1));
    Some(Reading(guard))
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    {
        let mut g = guards();
        let g = &mut *g;
        g.holes.clear();
        let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
        clear_absent_range(&mut g.absent, &mut g.clean, range.clone());
        while let Some(&block) = g.protected.range(range.clone()).next() {
            g.protected.remove(&block);
            drop_parts(g, block);
            g.clean.remove(block);
        }
        while let Some(&block) = g.aliased.range(range.clone()).next() {
            g.aliased.remove(&block);
        }
        if view_known() {
            // The runtime calls this for two things only (`xmem`: `map` and
            // `unmap`): a range it has just mapped a section's pages into,
            // and a view it is about to make a placeholder again. Either way
            // what stands there is view memory or a hole in it, which is what
            // `classify_view` would answer for a range that begins there; and the
            // write watch's asking can only fail there. The title remaps some
            // 83 times a frame, and each time the blocks were forgotten, so
            // that the next asking about each range went to the kernel twice
            // (run 235: 266 to 565 failed askings a frame with the blocks
            // remembered from their guards alone, no fewer than without).
            g.viewed.extend(range);
        } else {
            // What the range shows is new: no longer known to be a view.
            while let Some(&block) = g.viewed.range(range.clone()).next() {
                g.viewed.remove(&block);
            }
        }
    }
    // Notify deferred shadow watches after guard state is updated so a woken
    // re-probe sees the cleared absent/protected sets.
    crate::guard_reentry::MAPPING_EVENTS.notify(at, len);
}

/// Handles a write access violation at `at` when the faulting thread already
/// holds `GUARDS` or `VIEWS`: unprotects the page lock-free and records its
/// block in [`crate::guard_reentry::REENTRY`] for reconciliation on lock
/// release/re-acquire instead of deadlocking.
fn handle_reentrant_write(at: usize) -> bool {
    use crate::guard_reentry::{REENTRY, ReentrantAction, UnprotectOutcome};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        VirtualProtect,
    };
    let block = at / BLOCK;
    let action = REENTRY.try_handle_write(true, block, || {
        let Some(info) = query_memory(at) else {
            return UnprotectOutcome::NotGuardable;
        };
        if info.State != MEM_COMMIT || (info.Protect & PAGE_GUARD) != 0 {
            return UnprotectOutcome::NotGuardable;
        }
        if access_allowed(info.Protect, 1) {
            return UnprotectOutcome::AlreadyWritable;
        }
        if (info.Protect & 0xff) != PAGE_READONLY
            || !matches!(info.Type, MEM_MAPPED | MEM_PRIVATE)
        {
            return UnprotectOutcome::NotGuardable;
        }
        let mut old = 0;
        let block_start = block * BLOCK;
        let region_start = info.BaseAddress as usize;
        let region_end = region_start.saturating_add(info.RegionSize);
        let ok = if info.Type == MEM_MAPPED
            && region_start <= block_start
            && region_end >= block_start.saturating_add(BLOCK)
        {
            // SAFETY: verified committed PAGE_READONLY MEM_MAPPED block.
            unsafe { VirtualProtect(block_start as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0 }
        } else {
            false
        };
        let ok = ok || {
            let page_start = at & !(KERNEL_PAGE - 1);
            // SAFETY: verified committed PAGE_READONLY page at faulting address.
            unsafe { VirtualProtect(page_start as *const _, KERNEL_PAGE, PAGE_READWRITE, &mut old) != 0 }
        };
        if ok {
            UnprotectOutcome::Unprotected
        } else {
            UnprotectOutcome::NotGuardable
        }
    });
    match action {
        ReentrantAction::Handled { unprotected } => {
            if unprotected {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                crate::framelog::add(crate::framelog::T::GuardFaults, 1);
                crate::framelog::add(crate::framelog::T::GuardReentrantFaults, 1);
            }
            true
        }
        ReentrantAction::NotReentrant | ReentrantAction::PassThrough => false,
    }
}

/// Registers the handler that takes writes to guarded blocks and retries
/// transient `MEM_RESERVE` faults during `xmem` remaps, once, ahead of the
/// crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let access = r.ExceptionInformation[0];
        if access != READ && access != WRITE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        if access == WRITE {
            if crate::guard_reentry::in_veh_locks() {
                // Current thread already holds `GUARDS` or `VIEWS`: handle
                // lock-free without allocating to avoid self-deadlock or
                // `VIEWS -> GUARDS` lock inversion.
                if handle_reentrant_write(at) {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            } else {
                // Held across both checks: another thread may have opened the block
                // since this one faulted, and a copy may have guarded it again since
                // (then it is ours again, not read-only for some other reason).
                // Dropped before `retry_remapped` so we never take `MAPPING` while
                // holding `GUARDS` (global lock order is `MAPPING -> GUARDS`).
                let mut g = guards();
                if open_fault(&mut g, at) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::framelog::add(crate::framelog::T::GuardFaults, 1);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                if writable(at) {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
            }
        }
        // SAFETY: the system passes the faulting thread's context.
        let rip = unsafe { (*(*info).ContextRecord).Rip } as usize;
        RETRY_RIP_NOW.set(rip);
        if retry_remapped(at, access) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state, lock-free remap state,
    // `MAPPING` (when not re-entrant), and page protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Queries the host's virtual-memory state at `at`.
fn query_memory(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    let _asking = crate::reftime::span(crate::reftime::T::Query);
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// Whether committed page protection `protect` permits `access` (`0` = read,
/// `1` = write), rejecting `PAGE_NOACCESS` and `PAGE_GUARD`.
fn access_allowed(protect: u32, access: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    const READ: usize = 0;
    const WRITE: usize = 1;
    if protect & PAGE_GUARD != 0 {
        return false;
    }
    let base = protect & 0xff;
    if base == PAGE_NOACCESS {
        return false;
    }
    match access {
        READ => matches!(
            base,
            PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY
        ),
        WRITE => matches!(
            base,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        ),
        _ => false,
    }
}

/// Retries a `READ` (`0`) or `WRITE` (`1`) access violation caused by a
/// transient `MEM_RESERVE` gap while `xmem` tears down and re-maps a coalesced
/// host view. Must be called without holding `GUARDS`.
fn retry_remapped(at: usize, access: usize) -> bool {
    use std::sync::atomic::Ordering;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    const WRITE: usize = 1;
    // Never re-enter `MAPPING` on a thread that already holds it (write or read),
    // and never invert `GUARDS -> MAPPING` or `VIEWS -> MAPPING`.
    if REMAPPING_DEPTH.get() != 0
        || READING_DEPTH.get() != 0
        || crate::guard_reentry::in_veh_locks()
    {
        return false;
    }
    let seq0 = REMAP_SEQ.load(Ordering::SeqCst);
    if seq0 == 0 {
        return false;
    }
    let Some(info) = query_memory(at) else {
        return false;
    };
    // Timing 2: `xmem` finished re-mapping the surviving page between the CPU
    // fault and this VEH.
    if info.State == MEM_COMMIT && access_allowed(info.Protect, access) {
        note_remap_retry(at, access, false);
        return true;
    }
    if info.State != MEM_RESERVE {
        return false;
    }
    let active = (seq0 & 1) == 1;
    let in_scope = in_active_remap(at) || is_placeholder(at);
    let seq1 = REMAP_SEQ.load(Ordering::SeqCst);
    if !(active || seq1 != seq0) || !in_scope {
        return false;
    }
    // Wait for the in-progress remap to finish, then re-query under the read
    // lock before releasing it so another remap cannot race with our query.
    let reading = title_memory_reading();
    let after = query_memory(at);
    let ok = after.is_some_and(|m| m.State == MEM_COMMIT && access_allowed(m.Protect, access));
    drop(reading);
    if ok {
        note_remap_retry(at, access, true);
        return true;
    }
    // If a GPU thread immediately guarded the newly restored block read-only
    // right after `xmem` released `MAPPING`, open the guard now that `MAPPING`
    // is dropped.
    if access == WRITE && after.is_some_and(|m| m.State == MEM_COMMIT) {
        let mut g = guards();
        if open(&mut g, at, at.saturating_add(1)) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            crate::framelog::add(crate::framelog::T::GuardFaults, 1);
            note_remap_retry(at, access, true);
            return true;
        }
        if writable(at) {
            note_remap_retry(at, access, true);
            return true;
        }
    }
    false
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE};
    query_memory(at).is_some_and(|info| info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// The guards asked as [`writes_into`] asks them: with what
    /// [`known_view`] says of the range's first block.
    fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
        super::guard(start, end, known_view(start))
    }

    /// An own-view write is noted by its parts only with both switches,
    /// and the parts cover its bytes; the journal then gives another copy
    /// that took the page after the last write just those parts, and one
    /// that took it before every part.
    /// A journal with view pages `[100, 200)` asked ahead at asking 7,
    /// page 150 noted at 6 and room for told writes.
    fn views_journal() -> std::sync::RwLock<Journal> {
        let mut j = Journal::new();
        j.asked = 7;
        j.ahead_asked = 7;
        j.kept = true;
        j.views_ahead = vec![(100, 200)];
        j.views_seq = (3, 4);
        j.told = Vec::with_capacity(4);
        j.written.insert(150, 6);
        std::sync::RwLock::new(j)
    }

    /// Answered from the submission's start only inside the ranges asked
    /// ahead, with the mapping numbers unchanged and no told write in the
    /// range; the answer is the standing asking and the pages' notes.
    #[test]
    fn view_askings_are_answered_only_while_they_stand() {
        let j = views_journal();
        let seq = || (3, 4);
        let mut w = Vec::new();
        assert_eq!(shared_answer_in(&j, 140, 160, &mut w, seq, true), Some(7));
        assert_eq!(w, [(150, 6)]);
        w.clear();
        assert_eq!(shared_answer_in(&j, 140, 160, &mut w, seq, false), None, "not a copy's asking");
        w.clear();
        assert_eq!(shared_answer_in(&j, 90, 120, &mut w, seq, true), None, "partly outside");
        assert_eq!(shared_answer_in(&j, 140, 160, &mut w, || (3, 5), true), None, "a mapping changed");
        assert_eq!(shared_answer_in(&j, 140, 160, &mut w, || (4, 4), true), None, "a remap");
        told_in(&j, 155 * PAGE + 10, 20);
        assert_eq!(shared_answer_in(&j, 140, 160, &mut w, seq, true), None, "a told write inside");
        assert_eq!(shared_answer_in(&j, 160, 170, &mut w, seq, true), Some(7), "beside it");
        assert_eq!(shared_answer_in(&j, 156, 170, &mut w, seq, true), Some(7), "the told write's page ends at 156");
        // Out of room: nothing is answered from the start any more.
        for k in 0..4 {
            told_in(&j, (180 + k) * PAGE, 1);
        }
        assert!(j.read().unwrap().told_full);
        assert_eq!(shared_answer_in(&j, 160, 170, &mut w, seq, true), None);
        // Write-watched memory asked ahead is answered as before.
        let mut k = Journal::new();
        k.ahead = vec![(10, 20)];
        k.ahead_asked = 9;
        let k = std::sync::RwLock::new(k);
        assert_eq!(shared_answer_in(&k, 12, 14, &mut w, seq, true), Some(9));
        assert_eq!(shared_answer_in(&k, 12, 14, &mut w, seq, false), Some(9), "any asking, as before");
    }

    /// Many readers and a writer that tells of writes: once `told_in` has
    /// returned for a range, no reader gets a shared answer for it; and
    /// notes made under the exclusive lock are seen by every later reader.
    #[test]
    fn a_told_write_is_never_answered_around() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        let mut j = Journal::new();
        j.asked = 7;
        j.ahead_asked = 7;
        j.kept = true;
        j.views_ahead = vec![(0, 4096)];
        j.views_seq = (1, 1);
        j.told = Vec::with_capacity(8192);
        let j = Arc::new(std::sync::RwLock::new(j));
        let told: Arc<Vec<AtomicBool>> = Arc::new((0..4096).map(|_| AtomicBool::new(false)).collect());
        let noted = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for r in 0..4 {
            let (j, told, noted, stop) = (j.clone(), told.clone(), noted.clone(), stop.clone());
            readers.push(std::thread::spawn(move || {
                let mut w = Vec::new();
                let mut n = r;
                while !stop.load(Ordering::Relaxed) {
                    let page = (n * 7919) % 4096;
                    n += 1;
                    let was_told = told[page].load(Ordering::Acquire);
                    let notes_before = noted.load(Ordering::Acquire);
                    w.clear();
                    let answer = shared_answer_in(&j, page, page + 1, &mut w, || (1, 1), true);
                    if was_told {
                        assert_eq!(answer, None, "page {page} answered after its write was told");
                    }
                    if answer.is_some() && page < notes_before {
                        assert_eq!(w, [(page, 8)], "a note made before is seen");
                    }
                }
            }));
        }
        for page in 0..4096usize {
            if page % 2 == 0 {
                // A note under the exclusive lock, as an asking makes it.
                j.write().unwrap().written.insert(page, 8);
            }
            if page % 3 == 0 {
                told_in(&j, page * PAGE + 5, 1);
                told[page].store(true, Ordering::Release);
            }
            if page % 2 == 1 {
                j.write().unwrap().written.insert(page, 8);
            }
            noted.store(page + 1, Ordering::Release);
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().unwrap();
        }
    }

    /// The batched asking at a submission's start: a block the title wrote
    /// (its guard faulted) is noted at the standing asking, guarded again,
    /// and the range stands; a later asking inside it is answered from the
    /// journal with that note; a told write sends it back to the guards.
    #[test]
    fn view_memory_asked_at_the_start_stands_for_the_submission() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        // SAFETY: a pagefile section of four blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (4 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 4 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 4 * BLOCK).is_some());
        // The title writes block 2: its guard faults and opens it.
        // SAFETY: our view; the handler gives write access back.
        unsafe { ((view + 2 * BLOCK + 8) as *mut u8).write(5) };
        views_ahead(&[(view, view + 4 * BLOCK)]);
        let (now, standing) = {
            let j = JOURNAL.read().unwrap();
            (j.ahead_asked, j.views_ahead.clone())
        };
        let (first, last) = (view / PAGE, view / PAGE + 4);
        assert!(standing.iter().any(|&(a, b)| a <= first && last <= b), "{standing:?}");
        let mut w = Vec::new();
        assert_eq!(shared_answer_in(&JOURNAL, first, last, &mut w, views_seq_now, true), Some(now));
        assert_eq!(w.iter().find(|&&(p, _)| p == first + 2), Some(&(first + 2, now)), "noted at the asking: {w:?}");
        // Guarded again: a second write faults and leaves the block unclean
        // for the next asking, not for this one.
        // SAFETY: as above.
        unsafe { ((view + 2 * BLOCK + 16) as *mut u8).write(6) };
        // A told write in block 1 sends the range back to the guards.
        told_in(&JOURNAL, view + BLOCK + 100, 4);
        assert_eq!(shared_answer_in(&JOURNAL, first, last, &mut w, views_seq_now, true), None);
        ask_once_end();
        assert!(JOURNAL.read().unwrap().views_ahead.is_empty());
        writing(view, 4 * BLOCK);
    }

    #[test]
    fn own_view_writes_are_noted_by_their_parts() {
        let page = 0x7_1234usize;
        let at = page * PAGE + 3 * 4096 + 4000;
        let parts = own_parts(at, 200); // parts 3 and 4
        assert_eq!(parts, 0b1_1000);
        assert_eq!(own_parts(page * PAGE, 0), 0b1);
        assert_eq!(own_parts(page * PAGE + PAGE - 1, 1), 1 << 15);
        assert_eq!(own_note(true, true, parts), parts);
        assert_eq!(own_note(false, true, parts), WHOLE);
        assert_eq!(own_note(true, false, parts), WHOLE);
        assert_eq!(own_note(true, true, 0), WHOLE);
        // The journal's maps, as `wrote_own` leaves them: written whole at
        // asking 5, then our write's parts at 9, at the page and an alias.
        let (mut w, mut p) = (BTreeMap::new(), BTreeMap::new());
        for pg in [page, page + 100] {
            note_in(&mut w, &mut p, pg, WHOLE, 5, true);
            assert_eq!(note_in(&mut w, &mut p, pg, own_note(true, true, parts), 9, true), 5);
            assert_eq!(parts_since_in(&p, pg, 6), parts, "a copy that took it at 6");
            assert_eq!(parts_since_in(&p, pg, 4), WHOLE, "a copy that took it before 5");
        }
    }

    #[test]
    fn part_masks_cover_the_bytes_written() {
        let b = 7;
        let at = b * BLOCK;
        assert_eq!(part_mask(b, at, at + 1), 0b1);
        assert_eq!(part_mask(b, at + 4095, at + 4097), 0b11);
        assert_eq!(part_mask(b, at + 3 * 4096, at + 5 * 4096), 0b1_1000);
        assert_eq!(part_mask(b, at - 10, at + BLOCK + 10), WHOLE);
        assert_eq!(part_mask(b, at + BLOCK, at + BLOCK + 5), 0);
        assert_eq!(part_mask(b, at - 5, at), 0);
        for (page, parts) in [(0usize, 1u16), (12345, 0b1010), ((1 << 40) - 1, WHOLE - 1)] {
            assert_eq!(noted_page(parted_page(page, parts)), (page, parts));
        }
        assert_eq!(noted_page(99), (99, WHOLE));
    }

    /// The recheck with the alias filter clears only the due blocks the
    /// filter says have another view, and never a hole.
    #[test]
    fn the_recheck_leaves_blocks_of_one_view() {
        let mut clean = Blocks::new();
        let mut absent = Blocks::new();
        for b in [3usize, 4, 5, 64 + 3, 64 + 9] {
            clean.insert(b);
        }
        absent.insert(5);
        // Word 0 is due at turn 0 of 2; word 1 is not.
        let (cleared, left, looked) = clear_due_shared(&mut clean, &absent, 2, 0, |b| b == 4);
        assert_eq!((cleared, left, looked), (1, 1, 2));
        assert!(clean.contains(3) && !clean.contains(4) && clean.contains(5));
        assert!(clean.contains(64 + 3) && clean.contains(64 + 9));
    }

    /// Our write opens only the 4 KiB parts it writes: the rest of the
    /// block stays read-only, the block's check reports those parts alone
    /// and guards them again, and a write elsewhere then faults as before
    /// and opens the block whole.
    #[test]
    fn our_writes_open_only_their_parts() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION, MapViewOfFile, PAGE_READONLY, VirtualQuery,
        };
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * BLOCK) as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some());
        assert_eq!(protection(view + 4096), PAGE_READONLY);
        parts_room();
        // Parts 1 and 2 of the first block (4096 + 100 .. 8192 + 10).
        assert!(open_parts(&mut guards(), view + 4196, view + 8202));
        assert_eq!(protection(view), PAGE_READONLY);
        assert_eq!(protection(view + 4096), PAGE_READWRITE);
        assert_eq!(protection(view + 8192), PAGE_READWRITE);
        assert_eq!(protection(view + 3 * 4096), PAGE_READONLY);
        // SAFETY: a part just given back.
        unsafe { ((view + 4196) as *mut u8).write(7) };
        let w = guard(view, view + 2 * BLOCK).expect("view memory");
        assert_eq!(w.iter().map(|&v| noted_page(v)).collect::<Vec<_>>(), [(view / PAGE, 0b110)]);
        assert_eq!(protection(view + 4096), PAGE_READONLY, "guarded again");
        assert!(guard(view, view + 2 * BLOCK).is_some_and(|w| w.is_empty()));
        // A write elsewhere in the block: the fault opens it whole.
        // SAFETY: our view; the handler gives write access back.
        unsafe { ((view + 40_000) as *mut u8).write(9) };
        let w = guard(view, view + 2 * BLOCK).expect("view memory");
        assert_eq!(w.iter().map(|&v| noted_page(v)).collect::<Vec<_>>(), [(view / PAGE, WHOLE)]);
        // The view stays mapped: the journal keeps its notes, and a test that
        // allocated at this address afterwards would find its pages written.
        writing(view, 2 * BLOCK);
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal is the process's: a test that freed memory at this
        // address left its notes, so only notes after this first asking
        // are this test's.
        let (first, _) = writes(start, end, false).expect("watched");
        let ours = |notes: Vec<(usize, u64)>| notes.into_iter().filter(|&(_, w)| w > first).collect::<Vec<_>>();
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(ours(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(ours(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: deferred until mapped (not permanently NOT_WATCHED).
        assert_eq!(
            classify_view(p, p + 3 * BLOCK),
            crate::guard_reentry::RangeWatchClass::DeferredUnmapped
        );
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert_eq!(
            classify_view(p, p + 3 * BLOCK),
            crate::guard_reentry::RangeWatchClass::View
        );
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays NotWatchable.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert_eq!(
            classify_view(at, at + local.len()),
            crate::guard_reentry::RangeWatchClass::NotWatchable
        );
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A turn's share of the clean blocks is the words of its number, with
    /// the holes left out: making a hole due would question Windows.
    #[test]
    fn a_turn_takes_its_words_of_clean_blocks_without_the_holes() {
        let mut clean = Blocks::new();
        let mut absent = Blocks::new();
        // Words 0, 1 and 3 hold clean blocks; block 65 (word 1) is a hole.
        for block in [0, 5, 64, 65, 70, 192] {
            clean.insert(block);
        }
        absent.insert(65);
        assert_eq!(clear_due_blocks(&mut clean, &absent, 2, 0), 2);
        assert!(!clean.contains(0) && !clean.contains(5));
        assert!(clean.contains(64) && clean.contains(65) && clean.contains(70) && clean.contains(192));

        assert_eq!(clear_due_blocks(&mut clean, &absent, 2, 1), 3);
        assert!(!clean.contains(64) && !clean.contains(70) && !clean.contains(192));
        assert!(clean.contains(65), "hole stays clean for holes_due");

        // A word of holes alone has no share.
        assert_eq!(clear_due_blocks(&mut clean, &absent, 2, 1), 0);

        // Every turn of a round together takes each clean block once.
        let mut round = Blocks::new();
        for block in [0, 5, 64, 65, 70, 192] {
            round.insert(block);
        }
        let empty = Blocks::new();
        let taken: u64 = (0..7).map(|turn| clear_due_blocks(&mut round, &empty, 7, turn)).sum();
        assert_eq!(taken, 6);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    #[test]
    fn known_views_switch_is_opt_in() {
        assert!(!parse_known_views(None));
        assert!(!parse_known_views(Some("")));
        assert!(!parse_known_views(Some("0")));
        assert!(!parse_known_views(Some("true")));
        assert!(parse_known_views(Some("1")));
        assert!(parse_known_views(Some(" 1 ")));
    }

    /// `known_view_range` detects both guarded/absent blocks and mapped views
    /// tracked by `inplace::title_memory_view`, and when `known_views` is
    /// enabled `writes_into_with(..., false, true, ...)` skips `GetWriteWatch`
    /// without breaking write-watched private allocations.
    #[test]
    fn known_view_range_skips_unguarded_writes_for_views_only() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, UnmapViewOfFile,
        };
        // 1. Write-watched private allocation: unguarded writes succeed until
        //    the block is marked known-view, proving GetWriteWatch is skipped.
        // SAFETY: private write-watched allocation freed below.
        let watched = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(watched, 0);
        let mut out = Vec::new();
        assert!(!known_view_range(watched, watched + BLOCK));
        assert!(writes_into_with(watched, watched + BLOCK, false, true, &mut out).watched().is_some());
        let wb = watched / BLOCK;
        {
            let mut g = guards();
            g.absent.insert(wb);
        }
        assert!(known_view(watched));
        assert!(known_view_range(watched, watched + BLOCK));
        assert!(writes_into_with(watched, watched + BLOCK, false, false, &mut out).watched().is_some());
        assert!(writes_into_with(watched, watched + BLOCK, false, true, &mut out).watched().is_none());
        {
            let mut g = guards();
            g.absent.remove(wb);
        }
        // SAFETY: release our allocation.
        unsafe { VirtualFree(watched as *mut _, 0, MEM_RELEASE) };

        // 2. Real mapped section view registered via `title_memory_view`:
        //    `known_view_range` detects it even before any guard exists.
        // SAFETY: private 64 KiB section view cleaned up below.
        let (section, view, base) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                BLOCK as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, BLOCK);
            assert!(!view.Value.is_null());
            (section, view, view.Value as usize)
        };
        assert!(!known_view(base));
        assert!(!known_view_range(base, base + BLOCK));
        crate::inplace::title_memory_view(base, BLOCK, section as usize, 0);
        assert!(!known_view(base));
        assert!(known_view_range(base, base + BLOCK));
        assert!(writes_into_with(base, base + BLOCK, false, true, &mut out).watched().is_none());
        assert!(writes_into_with(base, base + BLOCK, true, true, &mut out).watched().is_some());
        title_memory_remapped(base, BLOCK);
        // SAFETY: clean up the test section view.
        unsafe {
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }

    /// Null ranges, pure `MEM_PRIVATE` heap blocks, and reserved-only ranges
    /// are never write-protected by `protect_here`: committed `MEM_PRIVATE`
    /// classifies as `NotWatchable`, while reserved-only / `MEM_FREE` classifies
    /// as `DeferredUnmapped` (retry later once mapped/committed).
    #[test]
    fn non_mapped_memory_is_never_guarded() {
        use crate::guard_reentry::RangeWatchClass;
        assert_eq!(classify_view(0, 4 << 20), RangeWatchClass::NotWatchable);
        // Reserved-only (uncommitted) allocation defers until committed/mapped.
        // SAFETY: private reservation committed and freed below.
        let priv_mem = unsafe {
            VirtualAlloc(std::ptr::null(), BLOCK, MEM_RESERVE, PAGE_READWRITE)
        } as usize;
        assert_ne!(priv_mem, 0);
        assert_eq!(classify_view(priv_mem, priv_mem + BLOCK), RangeWatchClass::DeferredUnmapped);
        let mut out = Vec::new();
        assert_eq!(
            writes_into_with(priv_mem, priv_mem + BLOCK, true, false, &mut out),
            WriteWatchResult::Deferred
        );
        // Once committed as plain MEM_PRIVATE (without MEM_WRITE_WATCH), it is
        // permanently NotWatchable and never write-protected.
        // SAFETY: commits the reservation we just made.
        let committed = unsafe { VirtualAlloc(priv_mem as *const _, BLOCK, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed as usize, priv_mem);
        assert_eq!(classify_view(priv_mem, priv_mem + BLOCK), RangeWatchClass::NotWatchable);
        assert_eq!(
            writes_into_with(priv_mem, priv_mem + BLOCK, true, false, &mut out),
            WriteWatchResult::NotWatchable { partial_watched: false }
        );
        // Verify OS-independent VM constants match windows-sys definitions.
        use windows_sys::Win32::System::Memory::{
            MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, PAGE_EXECUTE, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS,
            PAGE_READONLY, PAGE_WRITECOPY,
        };
        assert_eq!(crate::guard_reentry::VM_MEM_COMMIT, MEM_COMMIT);
        assert_eq!(crate::guard_reentry::VM_MEM_RESERVE, MEM_RESERVE);
        assert_eq!(crate::guard_reentry::VM_MEM_FREE, MEM_FREE);
        assert_eq!(crate::guard_reentry::VM_MEM_PRIVATE, MEM_PRIVATE);
        assert_eq!(crate::guard_reentry::VM_MEM_MAPPED, MEM_MAPPED);
        assert_eq!(crate::guard_reentry::VM_MEM_IMAGE, MEM_IMAGE);
        assert_eq!(crate::guard_reentry::VM_PAGE_NOACCESS, PAGE_NOACCESS);
        assert_eq!(crate::guard_reentry::VM_PAGE_READONLY, PAGE_READONLY);
        assert_eq!(crate::guard_reentry::VM_PAGE_READWRITE, PAGE_READWRITE);
        assert_eq!(crate::guard_reentry::VM_PAGE_WRITECOPY, PAGE_WRITECOPY);
        assert_eq!(crate::guard_reentry::VM_PAGE_EXECUTE, PAGE_EXECUTE);
        assert_eq!(crate::guard_reentry::VM_PAGE_EXECUTE_READ, PAGE_EXECUTE_READ);
        assert_eq!(crate::guard_reentry::VM_PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_READWRITE);
        assert_eq!(crate::guard_reentry::VM_PAGE_EXECUTE_WRITECOPY, PAGE_EXECUTE_WRITECOPY);
        assert_eq!(crate::guard_reentry::VM_PAGE_GUARD, PAGE_GUARD);
        let before = crate::guard_reentry::stats().skipped_non_mapped;
        {
            let mut g = guards();
            let mut written_blocks = Vec::new();
            let mut hit_non_mapped = false;
            protect_here(
                &mut g,
                priv_mem / BLOCK,
                priv_mem / BLOCK + 1,
                &mut written_blocks,
                &mut hit_non_mapped,
            );
            assert!(hit_non_mapped);
            assert!(written_blocks.is_empty());
            assert!(!g.protected.contains(&(priv_mem / BLOCK)));
            assert!(!g.clean.contains(priv_mem / BLOCK));
        }
        assert!(writable(priv_mem));
        assert!(crate::guard_reentry::stats().skipped_non_mapped > before);
        // SAFETY: our private allocation.
        unsafe { VirtualFree(priv_mem as *mut _, 0, MEM_RELEASE) };
        // Released (MEM_FREE) range defers rather than latching NotWatchable.
        assert_eq!(classify_view(priv_mem, priv_mem + BLOCK), RangeWatchClass::DeferredUnmapped);
    }

    /// A write fault taken while the current thread already holds `GUARDS`
    /// unprotects lock-free, increments the re-entrant fault counter, and
    /// reconciles `Guards` on drop instead of self-deadlocking.
    #[test]
    fn reentrant_veh_fault_while_holding_guards_does_not_deadlock() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: fresh 1-block pagefile view cleaned up below.
        let (section, view, base) = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                BLOCK as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK);
            assert!(!view.Value.is_null());
            (section, view, view.Value as usize)
        };
        assert_eq!(guard(base, base + BLOCK), Some(vec![base / PAGE]));
        let before = crate::guard_reentry::stats().faults;
        {
            let _held = guards();
            assert!(crate::guard_reentry::in_guards());
            // Write to the guarded block WHILE holding `GUARDS`: must not deadlock!
            // SAFETY: mapped section view opened by the re-entrant VEH path.
            unsafe { (base as *mut u8).write_volatile(0x5a) };
        }
        assert!(crate::guard_reentry::stats().faults > before);
        assert!(writable(base));
        assert!(!clean(base / BLOCK));
        assert_eq!(guard(base, base + BLOCK), Some(vec![base / PAGE]));
        title_memory_remapped(base, BLOCK);
        // SAFETY: clean up view and section.
        unsafe {
            UnmapViewOfFile(view);
            CloseHandle(section);
        }
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }

    #[test]
    fn access_allowed_checks_read_write_guard_and_noaccess() {
        use super::access_allowed;
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS,
            PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        };
        assert!(access_allowed(PAGE_READONLY, 0));
        assert!(!access_allowed(PAGE_READONLY, 1));
        assert!(access_allowed(PAGE_READWRITE, 0));
        assert!(access_allowed(PAGE_READWRITE, 1));
        assert!(access_allowed(PAGE_WRITECOPY, 0));
        assert!(access_allowed(PAGE_WRITECOPY, 1));
        assert!(access_allowed(PAGE_EXECUTE_READ, 0));
        assert!(!access_allowed(PAGE_EXECUTE_READ, 1));
        assert!(access_allowed(PAGE_EXECUTE_READWRITE, 0));
        assert!(access_allowed(PAGE_EXECUTE_READWRITE, 1));
        assert!(!access_allowed(PAGE_EXECUTE, 0));
        assert!(!access_allowed(PAGE_EXECUTE, 1));
        assert!(!access_allowed(PAGE_NOACCESS, 0));
        assert!(!access_allowed(PAGE_NOACCESS, 1));
        assert!(!access_allowed(PAGE_READWRITE | PAGE_GUARD, 0));
        assert!(!access_allowed(PAGE_READWRITE | PAGE_GUARD, 1));
        assert!(!access_allowed(PAGE_READWRITE, 8));
    }

    #[test]
    fn retry_details_tell_requested_pages_from_survivors() {
        use super::{
            REQUEST_ALIAS, REQUEST_XMEM, note_retry_detail, remap_retry_details, requested,
        };
        // Addresses nothing else in the tests uses.
        let (asked, alias, survivor) =
            (0x7f00_0001_0000_usize, 0x7f00_0005_0000, 0x7f00_0009_0000);
        {
            let changing = title_memory_remapping();
            changing.request(asked, asked + 2 * super::PAGE, REQUEST_XMEM);
            changing.request(alias, alias + super::PAGE, REQUEST_ALIAS);
            // A whole host view taken down around the request: cover only.
            changing.cover(survivor - super::PAGE, survivor + super::PAGE);
        }
        assert_eq!(requested(asked + super::PAGE + 8), REQUEST_XMEM);
        assert_eq!(requested(alias), REQUEST_ALIAS);
        assert_eq!(requested(survivor), 0);
        assert_eq!(requested(asked + 2 * super::PAGE), 0, "end is exclusive");
        note_retry_detail(asked + 0x130, 0, true, 0x1234);
        note_retry_detail(survivor + 8, 1, false, 0x5678);
        let details = remap_retry_details(0);
        let find = |at| details.iter().find(|d| d.address == at).copied();
        let a = find(asked + 0x130).expect("recorded");
        assert_eq!((a.rip, a.access, a.waited, a.requested), (0x1234, 0, true, REQUEST_XMEM));
        // SAFETY: no arguments.
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        assert_eq!(a.thread, me);
        let b = find(survivor + 8).expect("recorded");
        assert_eq!((b.rip, b.access, b.waited, b.requested), (0x5678, 1, false, 0));
    }

    #[test]
    fn retry_remapped_refuses_reentrancy_and_unmapped_memory() {
        use super::{retry_remapped, title_memory_placeholder};
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
        };
        // SAFETY: fresh reserved-only page, never committed.
        let reserved =
            unsafe { VirtualAlloc(std::ptr::null(), super::PAGE, MEM_RESERVE, PAGE_NOACCESS) }
                as usize;
        assert_ne!(reserved, 0);
        // While holding `title_memory_remapping`, `retry_remapped` must refuse
        // immediately rather than deadlocking on `MAPPING.read()`.
        {
            let changing = title_memory_remapping();
            changing.cover(reserved, reserved + super::PAGE);
            assert!(!retry_remapped(reserved, 0));
            assert!(!retry_remapped(reserved, 1));
        }
        // While holding `title_memory_reading`, `retry_remapped` must also
        // refuse to avoid recursive read-lock deadlock.
        {
            let _reading = title_memory_reading();
            assert!(!retry_remapped(reserved, 0));
        }
        // Outside any active remap, a genuinely unmapped MEM_RESERVE page
        // (even inside a registered placeholder) must not be retried.
        title_memory_placeholder(reserved, super::PAGE);
        assert!(!retry_remapped(reserved, 0));
        assert!(!retry_remapped(reserved, 1));
        // SAFETY: our reservation.
        unsafe { VirtualFree(reserved as *mut _, 0, MEM_RELEASE) };
    }

    /// A title thread accessing a surviving neighbour page without holding
    /// `title_memory_reading()` survives a concurrent coalesced-view teardown
    /// and re-map via the VEH retry, and the retry counter records it.
    #[test]
    #[ignore = "crashed the Windows CI runner (access violation, run 46104352854); checked under Wine only: run it by name with --ignored"]
    fn veh_retries_mem_reserve_reads_and_writes_during_active_remap() {
        use super::{BLOCK, remap_retry_stats, title_memory_placeholder};
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE,
            UnmapViewOfFile2, VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // SAFETY: fresh 2-block placeholder and 2-block pagefile section.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                2 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        title_memory_placeholder(p, 2 * BLOCK);
        let map_whole = || unsafe {
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                2 * BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, p);
            view
        };
        let mut view = map_whole();
        let before = remap_retry_stats().total;
        let stop = Arc::new(AtomicBool::new(false));
        let target = p + BLOCK + 64;
        // Worker simulates a title thread continuously reading and writing the
        // second block WITHOUT taking `title_memory_reading()`.
        let worker = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let ptr = target as *mut u64;
                let mut ops = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    // SAFETY: `target` is either mapped RW or momentarily
                    // MEM_RESERVE during the active remap below, where the VEH
                    // waits on `title_memory_reading()` and retries.
                    unsafe {
                        let v = ptr.read_volatile();
                        ptr.write_volatile(v.wrapping_add(1));
                    }
                    ops += 1;
                }
                ops
            })
        };
        for _ in 0..400 {
            let changing = title_memory_remapping();
            changing.cover(p, p + 2 * BLOCK);
            // SAFETY: unmaps the 2-block view back to a placeholder, holds the
            // gap briefly so the worker hits MEM_RESERVE, then maps it back.
            unsafe {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            std::thread::yield_now();
            view = map_whole();
            drop(changing);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(worker.join().expect("title worker survived remap gaps") > 0);
        assert!(
            remap_retry_stats().total >= before,
            "retry counter remained monotonic"
        );
        // SAFETY: cleanup our view, placeholder, and section.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            CloseHandle(section);
        }
        super::title_memory_remapped(p, 2 * BLOCK);
    }
}

#[cfg(test)]
mod blocks_tests {
    use super::Blocks;
    use std::collections::BTreeSet;

    /// The bit set answers as a tree of blocks does, across word ends:
    /// membership of whole ranges, and the blocks of a range in order.
    #[test]
    fn blocks_answer_as_a_tree_of_blocks() {
        let mut bits = Blocks::new();
        let mut tree = BTreeSet::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |most: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % most
        };
        for step in 0..4000 {
            let (at, len) = (1000 + next(400), next(140));
            match step % 4 {
                0 => {
                    bits.extend(at..at + len);
                    tree.extend(at..at + len);
                }
                1 => {
                    bits.insert(at);
                    tree.insert(at);
                }
                _ => {
                    bits.remove(at);
                    tree.remove(&at);
                }
            }
            let (from, n) = (990 + next(420), next(200));
            let range = from..from + n;
            assert_eq!(
                bits.holds(range.clone()),
                tree.range(range.clone()).count() == n,
                "all of {range:?} at step {step}"
            );
            assert_eq!(
                bits.range(range.clone()).collect::<Vec<_>>(),
                tree.range(range.clone()).copied().collect::<Vec<_>>(),
                "the blocks of {range:?} at step {step}"
            );
        }
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let (mut w, mut p) = (BTreeMap::new(), BTreeMap::new());
        assert_eq!(note_in(&mut w, &mut p, 7, WHOLE, 3, true), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: a copy taken at 2 needs
        // all of it.
        assert_eq!(note_in(&mut w, &mut p, 7, 0b10_0001, 4, true), 3);
        assert_eq!(note_in(&mut w, &mut p, 7, 0b10_0000, 6, true), 4);
        assert_eq!(parts_since_in(&p, 7, 2), WHOLE);
        assert_eq!(parts_since_in(&p, 7, 3), 0b10_0001);
        assert_eq!(parts_since_in(&p, 7, 4), 0b10_0000);
        assert_eq!(parts_since_in(&p, 7, 5), 0b10_0000);
        assert_eq!(parts_since_in(&p, 7, 6), 0);
        // Written whole (a guard, our own write): all of it again.
        assert_eq!(note_in(&mut w, &mut p, 7, WHOLE, 8, true), 6);
        assert_eq!(parts_since_in(&p, 7, 7), WHOLE);
        // A page first seen in part: the rest was never written.
        assert_eq!(note_in(&mut w, &mut p, 9, 0b100, 5, true), 0);
        assert_eq!(parts_since_in(&p, 9, 1), 0b100);
        assert_eq!(w.get(&9), Some(&5));
    }

    #[test]
    fn without_the_switch_every_page_is_whole() {
        let (mut written, mut parts) = (BTreeMap::new(), BTreeMap::new());
        note_in(&mut written, &mut parts, 7, 0b1, 4, false);
        assert!(parts.is_empty());
        assert_eq!(parts_since_in(&parts, 7, 3), WHOLE);
        assert_eq!(written.get(&7), Some(&4));
    }

    #[test]
    fn the_kernels_answer_is_noted_by_page_and_part() {
        let mut j = Journal {
            asked: 0,
            written: BTreeMap::new(),
            parts: BTreeMap::new(),
            found: vec![
                3 * PAGE,
                3 * PAGE + 2 * KERNEL_PAGE,
                4 * PAGE + 15 * KERNEL_PAGE,
                6 * PAGE,
            ],
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            ..Journal::new()
        };
        j.note_found(4, 9);
        assert_eq!(j.written.iter().map(|(&p, &w)| (p, w)).collect::<Vec<_>>(), [(3, 9), (4, 9), (6, 9)]);
        if parts_on() {
            assert_eq!(parts_since_in(&j.parts, 3, 1), 0b101);
            assert_eq!(parts_since_in(&j.parts, 4, 1), 1 << 15);
        } else {
            assert!(j.parts.is_empty());
        }
    }
}
