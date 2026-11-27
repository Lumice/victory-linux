//! `VICTORY_REMAP_DIAG=1`: forensics for the prologue crash
//! (victory-trial/briefs/prologue-sync-audit.md, D1 and D2). Off (the
//! default) every hook is one relaxed atomic load and changes nothing.
//!
//! D1. A bounded lock-free ring of recent page-mapping operations: what the
//! title asked for (`XMemMapPhysicalPages` with pages or with null,
//! `XMemMapPhysicalPagesScatter` runs, `CopyPageMappingsBatchX` kind 0 map,
//! kind 1 constant page, kind 2 unmap) and what the runtime itself does to
//! keep the rest of a coalesced view (survivor remaps in `xmem::unmap`).
//! Every access violation the VEH retries during an `xmem` remap
//! (`watch::retry_remapped`) is recorded with its RIP, thread, address,
//! a scan of title return addresses on its stack, and the newest ring op
//! whose range holds the address: a title op newer than any survivor remap
//! means the title read a page it was remapping itself (`verdict=race`);
//! a newer survivor remap means one of our coalesced views (`verdict=survivor`,
//! benign). The events are logged outside the VEH ([`poll`]), and on an
//! unhandled exception [`crash_dump`] prints them with the ring ops that
//! touch the fault address and the registers' 64 KiB pages.
//!
//! D2. Frame tokens and frame-done events handed to the title between two
//! `PresentX` calls ([`note_frame_wait`], [`note_present`]), summarised every
//! 5 s: min / max / mean per present and how many presents saw more than one.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering, fence};

/// 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether `VICTORY_REMAP_DIAG=1`. Reads the environment once; never call
/// from the VEH before the first ordinary call (use [`on`] there).
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

/// Lock- and allocation-free check (for the VEH): on only once [`enabled`]
/// has run and said yes.
#[inline]
pub(crate) fn on() -> bool {
    STATE.load(Ordering::Relaxed) == 2
}

#[cold]
fn init() -> bool {
    let on = std::env::var_os("VICTORY_REMAP_DIAG").is_some_and(|v| v == "1");
    if on {
        let _ = now_us();
        tracing::info!(
            ring = OP_SLOTS,
            events = EVENT_SLOTS,
            "remapdiag: on (VICTORY_REMAP_DIAG=1): page-mapping op ring, VEH retry forensics, frame tokens per present"
        );
    }
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Microseconds since the diagnostic started (the first call).
fn now_us() -> u64 {
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

// ---------------------------------------------------------------------
// The ring (pure, lock-free; tested on any host).
// ---------------------------------------------------------------------

/// A fixed ring of `N` records of `W` words, written by any thread and read
/// without locks (a per-slot sequence lock plus a checksum). A reader may
/// miss a record being written or overwritten. The checksum catches the one
/// case the sequence lock cannot: two writers on one slot at once (one
/// lapped by `N` others while it wrote).
pub(crate) struct Ring<const N: usize, const W: usize> {
    head: AtomicU64,
    seqs: [AtomicU64; N],
    sums: [AtomicU64; N],
    words: [[AtomicU64; W]; N],
}

fn checksum(i: u64, w: &[u64]) -> u64 {
    w.iter().fold(i ^ 0x9e37_79b9_7f4a_7c15, |h, &v| {
        (h ^ v).wrapping_mul(0x0100_0000_01b3).rotate_left(29)
    })
}

impl<const N: usize, const W: usize> Ring<N, W> {
    pub(crate) const fn new() -> Self {
        Self {
            head: AtomicU64::new(0),
            seqs: [const { AtomicU64::new(0) }; N],
            sums: [const { AtomicU64::new(0) }; N],
            words: [const { [const { AtomicU64::new(0) }; W] }; N],
        }
    }

    /// Records written so far (the next record's index).
    pub(crate) fn head(&self) -> u64 {
        self.head.load(Ordering::Acquire)
    }

    /// Appends `w`; returns its index.
    pub(crate) fn push(&self, w: [u64; W]) -> u64 {
        let i = self.head.fetch_add(1, Ordering::AcqRel);
        let s = (i % N as u64) as usize;
        self.seqs[s].store(0, Ordering::Relaxed);
        fence(Ordering::Release);
        for (slot, v) in self.words[s].iter().zip(w) {
            slot.store(v, Ordering::Relaxed);
        }
        self.sums[s].store(checksum(i, &w), Ordering::Relaxed);
        self.seqs[s].store(i + 1, Ordering::Release);
        i
    }

    /// Record `i`, if it is still in the ring and not being written.
    pub(crate) fn get(&self, i: u64) -> Option<[u64; W]> {
        let s = (i % N as u64) as usize;
        let before = self.seqs[s].load(Ordering::Acquire);
        if before != i + 1 {
            return None;
        }
        let mut w = [0u64; W];
        for (v, slot) in w.iter_mut().zip(&self.words[s]) {
            *v = slot.load(Ordering::Relaxed);
        }
        let sum = self.sums[s].load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        (self.seqs[s].load(Ordering::Relaxed) == before && sum == checksum(i, &w)).then_some(w)
    }

    /// Indices still held, oldest first: `[head - N, head)`.
    pub(crate) fn live(&self) -> std::ops::Range<u64> {
        let head = self.head();
        head.saturating_sub(N as u64)..head
    }
}

/// What an op ring record says was done to `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Op {
    /// `XMemMapPhysicalPages` with pages: the title replaces the range.
    XMemMap = 1,
    /// `XMemMapPhysicalPages` with null pages: the title unmaps it.
    XMemUnmap = 2,
    /// A run of `XMemMapPhysicalPagesScatter` mapping pages.
    ScatterMap = 3,
    /// A run of `XMemMapPhysicalPagesScatter` with null / page 0 (unmap).
    ScatterUnmap = 4,
    /// `CopyPageMappingsBatchX` kind 0 (map pool pages).
    BatchMap = 5,
    /// `CopyPageMappingsBatchX` kind 1 (one constant page over a range).
    BatchConst = 6,
    /// `CopyPageMappingsBatchX` kind 2 (unmap).
    BatchUnmap = 7,
    /// The runtime mapped back what stays of a coalesced view it tore down
    /// (not asked for by the title).
    Survivor = 8,
}

impl Op {
    const ALL: [Op; 8] = [
        Op::XMemMap,
        Op::XMemUnmap,
        Op::ScatterMap,
        Op::ScatterUnmap,
        Op::BatchMap,
        Op::BatchConst,
        Op::BatchUnmap,
        Op::Survivor,
    ];

    fn from_u8(v: u8) -> Option<Op> {
        Op::ALL.get(usize::from(v).wrapping_sub(1)).copied()
    }

    pub fn name(self) -> &'static str {
        match self {
            Op::XMemMap => "xmem-map",
            Op::XMemUnmap => "xmem-unmap",
            Op::ScatterMap => "scatter-map",
            Op::ScatterUnmap => "scatter-unmap",
            Op::BatchMap => "batch-map",
            Op::BatchConst => "batch-const",
            Op::BatchUnmap => "batch-unmap",
            Op::Survivor => "survivor",
        }
    }

    /// Asked for by the title (not one of our survivor remaps).
    pub fn is_title(self) -> bool {
        self != Op::Survivor
    }
}

/// One op ring record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OpRec {
    pub index: u64,
    pub start: u64,
    pub end: u64,
    pub op: Op,
    pub tid: u32,
    pub time_us: u64,
}

impl OpRec {
    fn words(start: u64, end: u64, op: Op, tid: u32, time_us: u64) -> [u64; 4] {
        [start, end, u64::from(op as u8) | (u64::from(tid) << 8), time_us]
    }

    fn from_words(index: u64, w: [u64; 4]) -> Option<OpRec> {
        Some(OpRec {
            index,
            start: w[0],
            end: w[1],
            op: Op::from_u8(w[2] as u8)?,
            tid: (w[2] >> 8) as u32,
            time_us: w[3],
        })
    }

    pub fn contains(&self, at: u64) -> bool {
        self.start <= at && at < self.end
    }

    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        self.start < end && start < self.end
    }
}

type OpRing<const N: usize> = Ring<N, 4>;

fn op_get<const N: usize>(ring: &OpRing<N>, i: u64) -> Option<OpRec> {
    ring.get(i).and_then(|w| OpRec::from_words(i, w))
}

/// The newest title op and the newest survivor remap holding `at`, scanning
/// newest first (lock- and allocation-free).
pub(crate) fn newest_holding<const N: usize>(
    ring: &OpRing<N>,
    at: u64,
) -> (Option<OpRec>, Option<OpRec>) {
    let (mut title, mut survivor) = (None, None);
    for i in ring.live().rev() {
        if title.is_some() && survivor.is_some() {
            break;
        }
        let Some(r) = op_get(ring, i) else { continue };
        if !r.contains(at) {
            continue;
        }
        if r.op.is_title() {
            title.get_or_insert(r);
        } else {
            survivor.get_or_insert(r);
        }
    }
    (title, survivor)
}

/// What a retried fault says: a title op on the page is newer than any
/// survivor remap (the title raced itself), a survivor remap is newer
/// (our coalescing, benign), or nothing in the ring holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Verdict {
    Race = 0,
    Survivor = 1,
    None = 2,
}

impl Verdict {
    pub(crate) fn of(title: Option<OpRec>, survivor: Option<OpRec>) -> Verdict {
        match (title, survivor) {
            (Some(t), Some(s)) if s.index > t.index => Verdict::Survivor,
            (Some(_), _) => Verdict::Race,
            (None, Some(_)) => Verdict::Survivor,
            (None, None) => Verdict::None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Verdict::Race => "race",
            Verdict::Survivor => "survivor",
            Verdict::None => "none",
        }
    }
}

/// Joins consecutive ranges of one op that touch end to start, so a batch
/// of single pages takes one record per run (`emit` gets each run).
pub(crate) struct Merger<F: FnMut(Op, u64, u64)> {
    run: Option<(Op, u64, u64)>,
    emit: F,
}

impl<F: FnMut(Op, u64, u64)> Merger<F> {
    pub(crate) fn new(emit: F) -> Self {
        Self { run: None, emit }
    }

    pub(crate) fn add(&mut self, op: Op, start: u64, end: u64) {
        if start >= end {
            return;
        }
        match &mut self.run {
            Some((o, _, e)) if *o == op && *e == start => *e = end,
            _ => {
                self.flush();
                self.run = Some((op, start, end));
            }
        }
    }

    pub(crate) fn flush(&mut self) {
        if let Some((op, s, e)) = self.run.take() {
            (self.emit)(op, s, e);
        }
    }
}

impl<F: FnMut(Op, u64, u64)> Drop for Merger<F> {
    fn drop(&mut self) {
        self.flush();
    }
}

// ---------------------------------------------------------------------
// The live rings.
// ---------------------------------------------------------------------

/// About 4 s at the streaming peaks seen (up to ~19k batch ranges per 5 s,
/// fewer records after merging); 640 KiB.
const OP_SLOTS: usize = 16_384;
static OPS: OpRing<OP_SLOTS> = Ring::new();
static OP_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn current_tid() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: no arguments.
        unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Records `op` over `[start, end)` (no-op when off).
#[inline]
pub fn record(op: Op, start: u64, end: u64) {
    if enabled() && start < end {
        push_op(op, start, end);
    }
}

fn push_op(op: Op, start: u64, end: u64) {
    OP_COUNTS[op as usize - 1].fetch_add(1, Ordering::Relaxed);
    OPS.push(OpRec::words(start, end, op, current_tid(), now_us()));
}

/// Records the ranges of `CopyPageMappingsBatchX` batches (destination,
/// ranges of `(start page in the pool, count, kind)`) as title ops, runs of
/// one kind joined.
pub(crate) fn record_batches(ranges: impl IntoIterator<Item = (u64, u32, u32)>, page: u64) {
    if !enabled() {
        return;
    }
    let mut m = Merger::new(push_op);
    for (at, count, kind) in ranges {
        let len = u64::from(count) * page;
        let op = match kind {
            0 => Op::BatchMap,
            1 => Op::BatchConst,
            2 => Op::BatchUnmap,
            _ => continue,
        };
        if let Some(end) = at.checked_add(len) {
            m.add(op, at, end);
        }
    }
}

// ---------------------------------------------------------------------
// D1 events (VEH side).
// ---------------------------------------------------------------------

/// Title return addresses kept per event.
const STACK_WORDS: usize = 12;
/// time, tid, rip, addr, flags, title op (start, end, op|tid, time),
/// survivor (time, start, end), then the stack.
const EVENT_HEAD: usize = 12;
const EVENT_W: usize = EVENT_HEAD + STACK_WORDS;
const EVENT_SLOTS: usize = 256;
static EVENTS: Ring<EVENT_SLOTS, EVENT_W> = Ring::new();

/// The title image `[base, end)`, for the stack scan (set at start).
static IMAGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Names the title image so retried faults keep its return addresses.
pub fn set_title_image(base: usize, size: usize) {
    IMAGE[0].store(base as u64, Ordering::Relaxed);
    IMAGE[1].store(base.saturating_add(size) as u64, Ordering::Relaxed);
}

fn in_image(v: u64) -> bool {
    let (b, e) = (IMAGE[0].load(Ordering::Relaxed), IMAGE[1].load(Ordering::Relaxed));
    b != 0 && b <= v && v < e
}

/// Called by the VEH for a fault it retried. Lock- and allocation-free.
#[cfg(windows)]
pub(crate) fn note_retry(at: usize, access: usize, waited: bool, rip: u64, rsp: u64, active: bool) {
    if !on() {
        return;
    }
    let (title, survivor) = newest_holding(&OPS, at as u64);
    let mut w = [0u64; EVENT_W];
    w[0] = now_us();
    w[1] = u64::from(current_tid());
    w[2] = rip;
    w[3] = at as u64;
    w[4] = (access as u64 & 1) | (u64::from(waited) << 1) | (u64::from(active) << 2);
    if let Some(t) = title {
        w[5] = t.start;
        w[6] = t.end;
        w[7] = u64::from(t.op as u8) | (u64::from(t.tid) << 8);
        w[8] = t.time_us;
        w[4] |= 1 << 3;
    }
    if let Some(s) = survivor {
        w[9] = s.time_us;
        w[10] = s.start;
        w[11] = s.end;
        w[4] |= 1 << 4;
    }
    w[4] |= (Verdict::of(title, survivor) as u64) << 5;
    scan_stack(rsp, &mut w[EVENT_HEAD..]);
    EVENTS.push(w);
}

/// Title return addresses from the faulting stack, nearest first.
#[cfg(windows)]
fn scan_stack(rsp: u64, out: &mut [u64]) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    if rsp == 0 || rsp % 8 != 0 || IMAGE[0].load(Ordering::Relaxed) == 0 {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(rsp as *const _, &mut info, size_of_val(&info)) } == 0
        || info.State != MEM_COMMIT
    {
        return;
    }
    let end = (info.BaseAddress as u64 + info.RegionSize as u64).min(rsp + 8 * 1024);
    let mut n = 0;
    let mut p = rsp;
    while p + 8 <= end && n < out.len() {
        // SAFETY: inside the committed region holding `rsp` (the stack).
        let v = unsafe { (p as *const u64).read() };
        if in_image(v) {
            out[n] = v;
            n += 1;
        }
        p += 8;
    }
}

/// A decoded D1 event.
struct Event {
    index: u64,
    w: [u64; EVENT_W],
}

impl Event {
    fn verdict(&self) -> Verdict {
        match (self.w[4] >> 5) & 3 {
            0 => Verdict::Race,
            1 => Verdict::Survivor,
            _ => Verdict::None,
        }
    }

    fn line(&self, names: bool) -> String {
        let w = &self.w;
        let f = w[4];
        let t = w[0];
        let mut s = format!(
            "remapdiag: VEH retry #{} t={}.{:06}s tid={:#x}",
            self.index + 1,
            t / 1_000_000,
            t % 1_000_000,
            w[1]
        );
        if names {
            s.push_str(&format!(" name=\"{}\"", thread_name(w[1] as u32)));
        }
        s.push_str(&format!(
            " rip={} addr={:#x} {} waited={} active={} verdict={}",
            locate(w[2]),
            w[3],
            if f & 1 != 0 { "write" } else { "read" },
            (f >> 1) & 1,
            (f >> 2) & 1,
            self.verdict().name()
        ));
        if f & (1 << 3) != 0 {
            let op = Op::from_u8(w[7] as u8).map_or("?", Op::name);
            s.push_str(&format!(
                " title_op={op} [{:#x},{:#x}) op_tid={:#x} op_age_us={}",
                w[5],
                w[6],
                w[7] >> 8,
                t.saturating_sub(w[8])
            ));
        } else {
            s.push_str(" title_op=-");
        }
        if f & (1 << 4) != 0 {
            s.push_str(&format!(
                " survivor=[{:#x},{:#x}) survivor_age_us={}",
                w[10],
                w[11],
                t.saturating_sub(w[9])
            ));
        } else {
            s.push_str(" survivor=-");
        }
        let stack: Vec<String> =
            w[EVENT_HEAD..].iter().take_while(|&&v| v != 0).map(|&v| locate(v)).collect();
        s.push_str(&format!(" stack=[{}]", stack.join(",")));
        s
    }
}

// ---------------------------------------------------------------------
// D2: frame tokens and frame-done events per present.
// ---------------------------------------------------------------------

/// Since the last present: origin waits, tokens handed out, flips (kind 2)
/// and other events (kind 1 and later) that ended `S_OK`.
static SINCE_PRESENT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A frame-event wait ended (frame.rs): `kind` 0 origin, 1 vblank, 2 flip.
#[inline]
pub(crate) fn note_frame_wait(kind: u32, ok: bool, token: bool) {
    if !enabled() {
        return;
    }
    let r = Ordering::Relaxed;
    match kind {
        0 => {
            SINCE_PRESENT[0].fetch_add(1, r);
            if token {
                SINCE_PRESENT[1].fetch_add(1, r);
            }
        }
        2 if ok => {
            SINCE_PRESENT[2].fetch_add(1, r);
        }
        _ if ok => {
            SINCE_PRESENT[3].fetch_add(1, r);
        }
        _ => {}
    }
}

/// Per-window statistics of one counter per present.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PerPresent {
    pub presents: u64,
    pub sum: u64,
    pub min: u64,
    pub max: u64,
    /// Presents that saw more than one.
    pub over_one: u64,
    /// Presents that saw none.
    pub zero: u64,
}

impl PerPresent {
    pub(crate) fn add(&mut self, n: u64) {
        if self.presents == 0 {
            self.min = n;
            self.max = n;
        } else {
            self.min = self.min.min(n);
            self.max = self.max.max(n);
        }
        self.presents += 1;
        self.sum += n;
        self.over_one += u64::from(n > 1);
        self.zero += u64::from(n == 0);
    }

    pub(crate) fn mean(&self) -> f64 {
        if self.presents == 0 { 0.0 } else { self.sum as f64 / self.presents as f64 }
    }

    fn text(&self) -> String {
        format!(
            "min {} max {} mean {:.2} >1 in {} zero in {}",
            self.min,
            self.max,
            self.mean(),
            self.over_one,
            self.zero
        )
    }
}

/// tokens, origin waits, flips, other events.
static WINDOW: std::sync::Mutex<[PerPresent; 4]> = std::sync::Mutex::new(
    [PerPresent { presents: 0, sum: 0, min: 0, max: 0, over_one: 0, zero: 0 }; 4],
);

/// A `PresentX` call (queue.rs): closes the counts since the last one.
pub(crate) fn note_present() {
    if !enabled() {
        return;
    }
    let r = Ordering::Relaxed;
    let origin = SINCE_PRESENT[0].swap(0, r);
    let tokens = SINCE_PRESENT[1].swap(0, r);
    let flips = SINCE_PRESENT[2].swap(0, r);
    let other = SINCE_PRESENT[3].swap(0, r);
    if let Ok(mut w) = WINDOW.lock() {
        w[0].add(tokens);
        w[1].add(origin);
        w[2].add(flips);
        w[3].add(other);
    }
    poll();
}

// ---------------------------------------------------------------------
// Logging (outside the VEH and the remap locks).
// ---------------------------------------------------------------------

const SUMMARY_US: u64 = 5_000_000;
/// Events logged in full before rate-limiting, then per summary window.
const FULL_EVENTS: u64 = 100;
const EVENTS_PER_WINDOW: u64 = 8;

struct Logger {
    /// Next event index to log.
    next: u64,
    last_summary_us: u64,
    window_printed: u64,
    suppressed: u64,
    lost: u64,
    verdicts: [u64; 3],
    prev_counts: [u64; 8],
}

static LOGGER: std::sync::Mutex<Logger> = std::sync::Mutex::new(Logger {
    next: 0,
    last_summary_us: 0,
    window_printed: 0,
    suppressed: 0,
    lost: 0,
    verdicts: [0; 3],
    prev_counts: [0; 8],
});
static NEXT_SUMMARY_US: AtomicU64 = AtomicU64::new(SUMMARY_US);

/// Logs new D1 events (rate-limited) and the 5 s summaries. Cheap when
/// nothing is due; call from ordinary threads (xmem calls, presents).
pub fn poll() {
    if !enabled() {
        return;
    }
    let now = now_us();
    let due = now >= NEXT_SUMMARY_US.load(Ordering::Relaxed);
    let Ok(mut l) = LOGGER.try_lock() else { return };
    if !due && l.next == EVENTS.head() {
        return;
    }
    let live = EVENTS.live();
    if l.next < live.start {
        l.lost += live.start - l.next;
        l.next = live.start;
    }
    while l.next < live.end {
        let i = l.next;
        let Some(w) = EVENTS.get(i) else { break };
        l.next += 1;
        let e = Event { index: i, w };
        l.verdicts[e.verdict() as usize] += 1;
        if i < FULL_EVENTS || l.window_printed < EVENTS_PER_WINDOW {
            if i >= FULL_EVENTS {
                l.window_printed += 1;
            }
            tracing::info!("{}", e.line(true));
        } else {
            l.suppressed += 1;
        }
    }
    if due {
        NEXT_SUMMARY_US.store(now + SUMMARY_US, Ordering::Relaxed);
        let span = now.saturating_sub(l.last_summary_us).max(1);
        l.last_summary_us = now;
        l.window_printed = 0;
        let counts: Vec<u64> = OP_COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let ops: Vec<String> = Op::ALL
            .iter()
            .zip(&counts)
            .zip(l.prev_counts)
            .map(|((op, &c), p)| format!("{}={}", op.name(), c - p))
            .collect();
        for (p, c) in l.prev_counts.iter_mut().zip(&counts) {
            *p = *c;
        }
        tracing::info!(
            "remapdiag: {:.1}s ops {} | ring head {} | retries {} (race {} survivor {} none {}, not printed {}, lost {})",
            span as f64 / 1e6,
            ops.join(" "),
            OPS.head(),
            EVENTS.head(),
            l.verdicts[Verdict::Race as usize],
            l.verdicts[Verdict::Survivor as usize],
            l.verdicts[Verdict::None as usize],
            l.suppressed,
            l.lost
        );
        let window = WINDOW.lock().map(|mut w| std::mem::take(&mut *w)).ok();
        if let Some(w) = window.filter(|w| w[0].presents > 0) {
            tracing::info!(
                "remapdiag: frames {} presents | tokens/present {} | origin waits/present {} | flips/present {} | other events/present {}",
                w[0].presents,
                w[0].text(),
                w[1].text(),
                w[2].text(),
                w[3].text()
            );
        }
    }
}

/// On an unhandled exception: the D1 events and the ring ops that touch the
/// fault address or a register's 64 KiB page, then the newest ops. Printed
/// to stderr and returned (for the crash log). Reads the rings without locks.
pub fn crash_dump(fault: usize, regs: &[u64]) -> String {
    if !on() {
        return String::new();
    }
    const PAGE: u64 = 64 << 10;
    const MATCHES: usize = 256;
    const NEWEST: usize = 128;
    let mut out = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        out.push_str(&l);
        out.push('\n');
    };
    let now = now_us();
    let ev = EVENTS.live();
    let ops = OPS.live();
    line(format!(
        "remapdiag: crash dump at t={}.{:06}s fault {fault:#x}: {} VEH retries, ring holds ops {}..{}",
        now / 1_000_000,
        now % 1_000_000,
        ev.end,
        ops.start,
        ops.end
    ));
    for i in ev.end.saturating_sub(32).max(ev.start)..ev.end {
        if let Some(w) = EVENTS.get(i) {
            line(Event { index: i, w }.line(false));
        }
    }
    let mut pages: Vec<(u64, &str)> = vec![(fault as u64 & !(PAGE - 1), "fault")];
    const NAMES: [&str; 16] = [
        "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rsp", "rbp", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    for (i, &r) in regs.iter().enumerate() {
        if r >= 0x1_0000 {
            pages.push((r & !(PAGE - 1), NAMES.get(i).copied().unwrap_or("reg")));
        }
    }
    let op_line = |r: &OpRec, why: &str| {
        format!(
            "remapdiag:   op #{} {} [{:#x},{:#x}) tid={:#x} age_us={}{why}",
            r.index,
            r.op.name(),
            r.start,
            r.end,
            r.tid,
            now.saturating_sub(r.time_us)
        )
    };
    let mut n = 0;
    line("remapdiag: ops touching the fault / register pages (newest first):".into());
    for i in ops.clone().rev() {
        if n >= MATCHES {
            break;
        }
        let Some(r) = op_get(&OPS, i) else { continue };
        let hit: Vec<&str> = pages
            .iter()
            .filter(|(p, _)| r.overlaps(*p, p + PAGE))
            .map(|(_, name)| *name)
            .collect();
        if !hit.is_empty() {
            line(op_line(&r, &format!(" touches {}", hit.join("+"))));
            n += 1;
        }
    }
    line(format!("remapdiag: newest {NEWEST} ops:"));
    for i in ops.end.saturating_sub(NEWEST as u64).max(ops.start)..ops.end {
        if let Some(r) = op_get(&OPS, i) {
            line(op_line(&r, ""));
        }
    }
    line("remapdiag: crash dump end".into());
    out
}

// ---------------------------------------------------------------------
// Names (logger side only).
// ---------------------------------------------------------------------

fn locate(at: u64) -> String {
    if at == 0 {
        return "0".into();
    }
    let base = IMAGE[0].load(Ordering::Relaxed);
    if in_image(at) {
        return format!("img+{:#x}", at - base);
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleFileNameW, GetModuleHandleExW,
        };
        let mut module = std::ptr::null_mut();
        // SAFETY: looks up the module holding the address, no reference.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                at as usize as *const u16,
                &mut module,
            )
        };
        if found != 0 {
            let mut path = [0u16; 260];
            // SAFETY: a loaded module; the buffer length is passed.
            let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
            let path = String::from_utf16_lossy(&path[..len as usize]);
            let name = path.rsplit('\\').next().unwrap_or(&path).to_owned();
            return format!("{name}+{:#x}", at - module as u64);
        }
    }
    format!("{at:#x}")
}

fn thread_name(tid: u32) -> String {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
        use windows_sys::Win32::System::Threading::{
            GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
        };
        // SAFETY: opens the thread by id for a query; closed below.
        let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
        if h.is_null() {
            return "?".into();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        // SAFETY: the system allocates the string; freed with LocalFree.
        let name = unsafe {
            if GetThreadDescription(h, &mut text) < 0 || text.is_null() {
                String::new()
            } else {
                let len = (0..).take_while(|&i| *text.add(i) != 0).count();
                let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
                LocalFree(text.cast());
                name
            }
        };
        // SAFETY: our handle.
        unsafe { CloseHandle(h) };
        name
    }
    #[cfg(not(windows))]
    {
        let _ = tid;
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_keeps_the_newest_n_records() {
        let r: Ring<4, 2> = Ring::new();
        assert_eq!(r.live(), 0..0);
        for i in 0..6u64 {
            assert_eq!(r.push([i, i * 10]), i);
        }
        assert_eq!(r.live(), 2..6);
        assert_eq!(r.get(1), None, "overwritten");
        assert_eq!(r.get(2), Some([2, 20]));
        assert_eq!(r.get(5), Some([5, 50]));
        assert_eq!(r.get(6), None, "not written yet");
    }

    #[test]
    fn ring_is_consistent_under_concurrent_writers() {
        static R: Ring<64, 3> = Ring::new();
        std::thread::scope(|s| {
            for t in 0..4u64 {
                s.spawn(move || {
                    for k in 0..10_000u64 {
                        let v = t << 32 | k;
                        R.push([v, v ^ 0xffff, v.wrapping_mul(3)]);
                    }
                });
            }
            s.spawn(|| {
                for _ in 0..10_000 {
                    for i in R.live() {
                        if let Some([a, b, c]) = R.get(i) {
                            assert_eq!(b, a ^ 0xffff);
                            assert_eq!(c, a.wrapping_mul(3));
                        }
                    }
                }
            });
        });
        assert_eq!(R.head(), 40_000);
    }

    fn push(r: &OpRing<16>, op: Op, s: u64, e: u64) {
        r.push(OpRec::words(s, e, op, 7, 100));
    }

    #[test]
    fn op_records_round_trip_and_match_ranges() {
        let r: OpRing<16> = Ring::new();
        push(&r, Op::BatchConst, 0x1_0000, 0x3_0000);
        let rec = op_get(&r, 0).unwrap();
        assert_eq!((rec.op, rec.tid, rec.time_us), (Op::BatchConst, 7, 100));
        assert!(rec.contains(0x1_0000) && rec.contains(0x2_ffff));
        assert!(!rec.contains(0x3_0000) && !rec.contains(0xffff));
        assert!(rec.overlaps(0x2_0000, 0x4_0000) && !rec.overlaps(0x3_0000, 0x4_0000));
        assert_eq!(OpRec::from_words(0, [0, 1, 0, 0]), None, "op 0 is no record");
        assert_eq!(OpRec::from_words(0, [0, 1, 9, 0]), None);
    }

    #[test]
    fn verdict_follows_the_newest_op_on_the_address() {
        let r: OpRing<16> = Ring::new();
        assert_eq!(newest_holding(&r, 0x5000), (None, None));
        push(&r, Op::XMemMap, 0x0, 0x10_0000); // old title op, whole range
        push(&r, Op::Survivor, 0x0, 0x8_0000); // survivor after it
        push(&r, Op::BatchUnmap, 0x9_0000, 0xa_0000); // title op elsewhere
        let (t, s) = newest_holding(&r, 0x4_0000);
        assert_eq!(t.unwrap().op, Op::XMemMap);
        assert_eq!(s.unwrap().op, Op::Survivor);
        assert_eq!(Verdict::of(t, s), Verdict::Survivor);
        let (t, s) = newest_holding(&r, 0x9_8000);
        assert_eq!(t.unwrap().op, Op::BatchUnmap);
        assert_eq!(Verdict::of(t, s), Verdict::Race);
        // The title remaps the page again: now the title op is newest.
        push(&r, Op::ScatterMap, 0x4_0000, 0x5_0000);
        let (t, s) = newest_holding(&r, 0x4_0000);
        assert_eq!(t.unwrap().op, Op::ScatterMap);
        assert_eq!(Verdict::of(t, s), Verdict::Race);
        assert_eq!(Verdict::of(None, s), Verdict::Survivor);
        assert_eq!(newest_holding(&r, 0x20_0000), (None, None));
    }

    #[test]
    fn verdict_ignores_records_that_left_the_ring() {
        let r: OpRing<16> = Ring::new();
        push(&r, Op::XMemUnmap, 0x1000, 0x2000);
        for _ in 0..16 {
            push(&r, Op::BatchMap, 0x10_0000, 0x11_0000);
        }
        assert_eq!(newest_holding(&r, 0x1800), (None, None));
    }

    #[test]
    fn merger_joins_touching_runs_of_one_op() {
        let mut got = Vec::new();
        {
            let mut m = Merger::new(|op, s, e| got.push((op, s, e)));
            m.add(Op::BatchMap, 0, 10);
            m.add(Op::BatchMap, 10, 20); // joins
            m.add(Op::BatchMap, 30, 40); // gap
            m.add(Op::BatchUnmap, 40, 50); // other op
            m.add(Op::BatchUnmap, 50, 50); // empty: dropped
            m.add(Op::BatchUnmap, 50, 60);
        }
        assert_eq!(
            got,
            [
                (Op::BatchMap, 0, 20),
                (Op::BatchMap, 30, 40),
                (Op::BatchUnmap, 40, 60)
            ]
        );
    }

    #[test]
    fn per_present_stats() {
        let mut p = PerPresent::default();
        for n in [1, 1, 3, 0, 1] {
            p.add(n);
        }
        assert_eq!((p.presents, p.min, p.max, p.over_one, p.zero), (5, 0, 3, 1, 1));
        assert!((p.mean() - 1.2).abs() < 1e-9);
    }
}
