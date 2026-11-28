//! The frame as a timeline (`VICTORY_TIMELINE=1`; off by default): what
//! each thread of ours and the card did, and when, so a frame's time can be
//! put down to causes instead of summed per counter (experiment E1,
//! `victory-trial/briefs/memory-split-advice-v2.md`).
//!
//! The frame line says the card has work of ours queued for 87-89 % of a
//! frame, but the lists' own timestamps explain only ~44 ms of the ~69 ms
//! it is occupied. Counters cannot say where the rest goes: between lists,
//! between our call to the queue and the card starting, between the card
//! finishing and us seeing its fence, or in a list nobody timed. Here:
//!
//! - every call of ours to the direct queue (`execute`) is noted with the
//!   moment of the call and of its return, and is wrapped in two tiny
//!   pre-recorded lists that each write one card timestamp, so each
//!   submission's card start and end are known;
//! - the card meter's whole-list pairs (`crate::cardmeter`) are put on the
//!   same timeline, by kind;
//! - card ticks become CPU time through the queue's clock calibration
//!   (`GetClockCalibration`, sampled twice a second);
//! - CPU events: the title's submit calls, our submit thread's turns and
//!   preparing, its waits by reason, the relay thread seeing a fence and
//!   landing, and the present (its call, the line, the swap chain's call).
//!
//! A thread of its own reads the card's stamps a second later, writes the
//! events of a window (`VICTORY_TIMELINE_FROM`, default 230 s of process
//! age, for `VICTORY_TIMELINE_SECS`, default 60 s) to a JSON-lines file
//! (`VICTORY_TIMELINE_PATH`, default `Z:\out\timeline.jsonl`, the run's
//! directory), and every 5 s logs one line that partitions the mean frame
//! ([`attribute`]): each moment of it goes to exactly one cause.
//! `victory-trial/tools/perf/timeline.py` reads the file.

/// What an event is. Card events carry their end in [`Rec::e`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum K {
    /// The title's submit call (`queue::execute`) begins; `a`: lists.
    TitleSubmit,
    TitleSubmitEnd,
    /// A turn of our submit thread (`queue::worker`).
    WorkerBegin,
    WorkerEnd,
    /// `Host::submit_with` holds the submission lock: preparing begins;
    /// `b`: 1 for the present's own list.
    Prep,
    /// A call of ours to the direct queue (`execute`); `a`: the host fence
    /// value signalled behind it (0: none), `b`: [`Label`], `c`: stamp pair.
    Send,
    SendEnd,
    /// The thread holding the submission lock waits (`b`: the `WHY_` place).
    WaitBegin,
    WaitEnd,
    /// The host fence was seen at `a` (relay thread, or a waiting thread).
    FenceSeen,
    /// The relay thread lands flights; `a` at the end: the highest fence.
    LandBegin,
    LandEnd,
    /// The title's present call, the end of its line, the swap chain's call.
    PresentBegin,
    PresentLine,
    SwapBegin,
    SwapEnd,
    PresentEnd,
    /// The direct queue is made to wait for a job of the up lane.
    Hold,
    /// A frame's injected delay (`crate::inject`): `a` microseconds, `b` where.
    Inject,
    /// A call's lists on the card, `t` to `e`; `b`: [`Label`], `c`: pair.
    CardSub,
    /// A card meter whole list on the card, `t` to `e`; `b`: kind (0 send
    /// and hash, 1 compare, 2 prelude, 3 every other list).
    CardList,
}

const K_NAMES: [&str; 21] = [
    "title_submit",
    "title_submit_end",
    "worker_begin",
    "worker_end",
    "prep",
    "send",
    "send_end",
    "wait_begin",
    "wait_end",
    "fence_seen",
    "land_begin",
    "land_end",
    "present_begin",
    "present_line",
    "swap_begin",
    "swap_end",
    "present_end",
    "hold",
    "inject",
    "card_sub",
    "card_list",
];

/// Who called the direct queue.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(crate) enum Label {
    /// A submission of the title's lists (with our prelude and compare lists).
    Title,
    /// The present's own copy (`Host::execute_own`).
    Own,
    /// Bytes up to copies in the card's memory and their hashes (`card_before`).
    Sync,
    /// Mirrored constant syncs (`flush_mirror_syncs`).
    Mirror,
    /// The relay's fetch of card copies' pieces, on the direct queue.
    Fetch,
    /// A settle's fetch of card copies' pieces (`card_back`).
    Back,
    /// The injected card delay (`crate::inject`).
    Inject,
}

const LABEL_NAMES: [&str; 7] = ["title", "own", "sync", "mirror", "fetch", "back", "inject"];
const LIST_KINDS: [&str; 4] = ["send_and_hash", "compare", "prelude", "lists"];

/// One event, in microseconds of the timeline's clock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rec {
    pub(crate) k: K,
    pub(crate) t: f64,
    /// Card events: the end.
    pub(crate) e: f64,
    pub(crate) tid: u32,
    pub(crate) a: u64,
    pub(crate) b: u32,
    pub(crate) c: u32,
}

/// Where each moment of a frame goes, in this order of precedence: a list
/// of the card's (by what it is), the card inside a submission with no
/// timed list running, a submission sent and not started, and the card
/// idle (by what our threads did then).
pub(crate) const CATS: [&str; 15] = [
    "title lists",
    "title preludes",
    "compare lists",
    "send-and-hash lists",
    "present copy",
    "injected card delay",
    "other lists of ours",
    "card inside a submission, no timed list",
    "sent, in our queue call",
    "sent, after the call returned",
    "idle: landing",
    "idle: submit thread waits",
    "idle: submit thread prepares",
    "idle: present",
    "idle: title had not submitted",
];
const C_GAPS: usize = 7;
const C_IN_CALL: usize = 8;
const C_AFTER_CALL: usize = 9;
const C_LANDING: usize = 10;
const C_WAITS: usize = 11;
const C_PREP: usize = 12;
const C_PRESENT: usize = 13;
const C_TITLE: usize = 14;
const N_CATS: usize = CATS.len();

/// Sorted disjoint intervals.
#[derive(Default, Debug)]
struct Set(Vec<(f64, f64)>);

impl Set {
    fn from(mut v: Vec<(f64, f64)>) -> Set {
        v.retain(|iv| iv.1 > iv.0);
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out: Vec<(f64, f64)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        Set(out)
    }
    fn contains(&self, x: f64) -> bool {
        let i = self.0.partition_point(|iv| iv.1 <= x);
        self.0.get(i).is_some_and(|iv| iv.0 <= x)
    }
    fn ends(&self, out: &mut Vec<f64>, a: f64, b: f64) {
        let i = self.0.partition_point(|iv| iv.1 <= a);
        for iv in &self.0[i..] {
            if iv.0 >= b {
                break;
            }
            out.push(iv.0);
            out.push(iv.1);
        }
    }
}

/// Pairs each begin event with the next end event of the same thread.
fn spans(recs: &[Rec], begin: K, end: K) -> Vec<(f64, f64)> {
    spans_to(recs, begin, |r| r.k == end)
}

/// Pairs each `begin` event with the next event of the same thread that
/// `end` accepts.
fn spans_to(recs: &[Rec], begin: K, end: impl Fn(&Rec) -> bool) -> Vec<(f64, f64)> {
    let mut open: std::collections::HashMap<u32, f64> = Default::default();
    let mut out = Vec::new();
    for r in recs {
        if r.k == begin {
            open.insert(r.tid, r.t);
        } else if end(r)
            && let Some(t) = open.remove(&r.tid)
        {
            out.push((t, r.t));
        }
    }
    out
}

/// What the timeline says over some frames, built once ([`Timeline::new`])
/// and read frame by frame ([`Timeline::frame`]).
struct Timeline {
    /// By category 0..=6: the card running a list of that kind.
    lists: Vec<Set>,
    subs: Set,
    inject_subs: Set,
    in_call: Set,
    after_call: Set,
    landing: Set,
    waits: Set,
    prep: Set,
    present: Set,
}

impl Timeline {
    /// `recs` sorted by `t`.
    fn new(recs: &[Rec]) -> Timeline {
        let mut subs: Vec<&Rec> = recs.iter().filter(|r| r.k == K::CardSub).collect();
        subs.sort_by(|a, b| a.t.total_cmp(&b.t));
        let label_at = |t: f64| -> Option<u32> {
            let i = subs.partition_point(|s| s.t <= t);
            (i > 0 && t <= subs[i - 1].e).then(|| subs[i - 1].b)
        };
        let mut lists: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 7];
        for r in recs.iter().filter(|r| r.k == K::CardList) {
            let label = label_at(r.t);
            let cat = match (r.b, label) {
                (1, _) => 2,
                (0, _) => 3,
                (_, Some(l)) if l == Label::Own as u32 => 4,
                (_, Some(l)) if l == Label::Inject as u32 => 5,
                (2, _) => 1,
                (_, Some(l)) if l == Label::Title as u32 => 0,
                _ => 6,
            };
            lists[cat].push((r.t, r.e));
        }
        // Each call: from the call to the card's start, split at its return.
        let mut by_pair: std::collections::HashMap<u32, Vec<&Rec>> = Default::default();
        for s in &subs {
            by_pair.entry(s.c).or_default().push(s);
        }
        let ret: std::collections::HashMap<(u32, u32), Vec<f64>> = {
            let mut m: std::collections::HashMap<(u32, u32), Vec<f64>> = Default::default();
            for r in recs.iter().filter(|r| r.k == K::SendEnd) {
                m.entry((r.tid, r.c)).or_default().push(r.t);
            }
            m
        };
        let (mut in_call, mut after_call) = (Vec::new(), Vec::new());
        for r in recs.iter().filter(|r| r.k == K::Send && r.c != u32::MAX) {
            let Some(cands) = by_pair.get(&r.c) else { continue };
            let Some(sub) = cands.iter().min_by(|a, b| (a.t - r.t).abs().total_cmp(&(b.t - r.t).abs())) else {
                continue;
            };
            let returned = ret
                .get(&(r.tid, r.c))
                .and_then(|v| v.iter().copied().filter(|&t| t >= r.t).min_by(f64::total_cmp))
                .unwrap_or(r.t);
            let start = sub.t.max(r.t);
            in_call.push((r.t, returned.min(start)));
            after_call.push((returned, start));
        }
        Timeline {
            lists: lists.into_iter().map(Set::from).collect(),
            subs: Set::from(subs.iter().map(|s| (s.t, s.e)).collect()),
            inject_subs: Set::from(subs.iter().filter(|s| s.b == Label::Inject as u32).map(|s| (s.t, s.e)).collect()),
            in_call: Set::from(in_call),
            after_call: Set::from(after_call),
            landing: Set::from(spans(recs, K::LandBegin, K::LandEnd)),
            waits: Set::from(spans(recs, K::WaitBegin, K::WaitEnd)),
            prep: Set::from(
                [
                    // To the return of the call that sends the title's
                    // lists (or the present's), not one of ours before it.
                    spans_to(recs, K::Prep, |r| {
                        r.k == K::SendEnd && (r.b == Label::Title as u32 || r.b == Label::Own as u32)
                    }),
                    spans(recs, K::WorkerBegin, K::WorkerEnd),
                ]
                .concat(),
            ),
            present: Set::from(spans(recs, K::PresentBegin, K::PresentEnd)),
        }
    }

    fn cat(&self, x: f64) -> usize {
        if let Some(i) = self.lists.iter().position(|s| s.contains(x)) {
            return i;
        }
        if self.inject_subs.contains(x) {
            return 5;
        }
        if self.subs.contains(x) {
            return C_GAPS;
        }
        if self.in_call.contains(x) {
            return C_IN_CALL;
        }
        if self.after_call.contains(x) {
            return C_AFTER_CALL;
        }
        if self.landing.contains(x) {
            return C_LANDING;
        }
        if self.waits.contains(x) {
            return C_WAITS;
        }
        if self.prep.contains(x) {
            return C_PREP;
        }
        if self.present.contains(x) {
            return C_PRESENT;
        }
        C_TITLE
    }

    /// The frame from `a` to `b`, microseconds by category.
    fn frame(&self, a: f64, b: f64) -> [f64; N_CATS] {
        let mut points = vec![a, b];
        for s in self.lists.iter().chain([
            &self.subs,
            &self.inject_subs,
            &self.in_call,
            &self.after_call,
            &self.landing,
            &self.waits,
            &self.prep,
            &self.present,
        ]) {
            s.ends(&mut points, a, b);
        }
        points.retain(|&p| p >= a && p <= b);
        points.sort_by(f64::total_cmp);
        points.dedup();
        let mut out = [0.0; N_CATS];
        for w in points.windows(2) {
            out[self.cat((w[0] + w[1]) / 2.0)] += w[1] - w[0];
        }
        out
    }
}

/// The frames of `recs` (sorted by `t`) that end in `[from, to)`, from one
/// present's return to the next: each one's length and, by [`CATS`], where
/// its time went (microseconds).
pub(crate) fn attribute(recs: &[Rec], from: f64, to: f64) -> Vec<(f64, [f64; N_CATS])> {
    let ends: Vec<f64> = recs.iter().filter(|r| r.k == K::PresentEnd).map(|r| r.t).collect();
    let timeline = Timeline::new(recs);
    ends.windows(2)
        .filter(|w| (from..to).contains(&w[1]))
        .map(|w| (w[1] - w[0], timeline.frame(w[0], w[1])))
        .collect()
}

/// Latencies per submission over `[from, to)` (milliseconds, means):
/// call to card start, card end to its fence seen, fence seen to landed;
/// and how many submissions broke causality (the calibration is off).
#[derive(Default, Debug, PartialEq)]
pub(crate) struct Latency {
    pub(crate) start_ms: f64,
    pub(crate) seen_ms: f64,
    pub(crate) landed_ms: f64,
    pub(crate) subs: usize,
    pub(crate) fenced: usize,
    pub(crate) acausal: usize,
}

pub(crate) fn latency(recs: &[Rec], from: f64, to: f64) -> Latency {
    let mut by_pair: std::collections::HashMap<u32, Vec<&Rec>> = Default::default();
    for s in recs.iter().filter(|r| r.k == K::CardSub) {
        by_pair.entry(s.c).or_default().push(s);
    }
    let seen: Vec<(f64, u64)> = recs.iter().filter(|r| r.k == K::FenceSeen).map(|r| (r.t, r.a)).collect();
    let landed: Vec<(f64, u64)> = recs.iter().filter(|r| r.k == K::LandEnd).map(|r| (r.t, r.a)).collect();
    let first_at = |v: &[(f64, u64)], fence: u64, after: f64| v.iter().find(|&&(t, a)| a >= fence && t >= after).map(|&(t, _)| t);
    let mut l = Latency::default();
    let (mut start, mut seen_sum, mut landed_sum, mut landed_n) = (0.0, 0.0, 0.0, 0usize);
    for r in recs.iter().filter(|r| r.k == K::Send && (from..to).contains(&r.t) && r.c != u32::MAX) {
        let Some(sub) = by_pair
            .get(&r.c)
            .and_then(|c| c.iter().min_by(|a, b| (a.t - r.t).abs().total_cmp(&(b.t - r.t).abs())))
        else {
            continue;
        };
        l.subs += 1;
        // A few microseconds of slack for the calibration's own error.
        if sub.t + 50.0 < r.t {
            l.acausal += 1;
        }
        start += (sub.t - r.t).max(0.0);
        if r.a > 0
            && let Some(t) = first_at(&seen, r.a, r.t)
        {
            l.fenced += 1;
            if t + 50.0 < sub.e {
                l.acausal += 1;
            }
            seen_sum += (t - sub.e).max(0.0);
            if let Some(t2) = first_at(&landed, r.a, t) {
                landed_sum += t2 - t;
                landed_n += 1;
            }
        }
    }
    l.start_ms = start / 1e3 / l.subs.max(1) as f64;
    l.seen_ms = seen_sum / 1e3 / l.fenced.max(1) as f64;
    l.landed_ms = landed_sum / 1e3 / landed_n.max(1) as f64;
    l
}

/// The 5-second line: the mean frame of `frames` by category, and the
/// latencies.
fn summary(frames: &[(f64, [f64; N_CATS])], lat: &Latency, extra: &str) -> String {
    use std::fmt::Write;
    let n = frames.len().max(1) as f64;
    let mean = frames.iter().map(|f| f.0).sum::<f64>() / n / 1e3;
    let mut cat = [0.0; N_CATS];
    for f in frames {
        for (c, v) in cat.iter_mut().zip(f.1) {
            *c += v / n / 1e3;
        }
    }
    let busy: f64 = cat[..7].iter().sum();
    let sent = cat[C_IN_CALL] + cat[C_AFTER_CALL];
    let idle: f64 = cat[C_LANDING..].iter().sum();
    let mut text = format!(
        "timeline per frame ({} frames, mean {mean:.1} ms, all of it attributed): card running timed lists {busy:.1} ms, \
         inside submissions with no timed list {:.1}, sent and not started {sent:.1}, idle {idle:.1} |",
        frames.len(),
        cat[C_GAPS]
    );
    for (name, v) in CATS.iter().zip(cat) {
        if v >= 0.05 {
            let _ = write!(text, " {name} {v:.1};");
        }
    }
    let _ = write!(
        text,
        " | per submission: call to card start {:.2} ms ({} submissions, {:.1} a frame), card end to fence seen {:.2} ms, \
         fence seen to landed {:.2} ms; {} out of causal order (calibration){extra}",
        lat.start_ms,
        lat.subs,
        lat.subs as f64 / n,
        lat.seen_ms,
        lat.landed_ms,
        lat.acausal
    );
    text
}

/// One record as a JSON line.
fn json(r: &Rec) -> String {
    let k = K_NAMES[r.k as usize];
    match r.k {
        K::CardSub => format!(
            r#"{{"k":"{k}","t":{:.1},"e":{:.1},"l":"{}","p":{}}}"#,
            r.t,
            r.e,
            LABEL_NAMES.get(r.b as usize).unwrap_or(&"?"),
            r.c
        ),
        K::CardList => {
            format!(r#"{{"k":"{k}","t":{:.1},"e":{:.1},"kind":"{}"}}"#, r.t, r.e, LIST_KINDS.get(r.b as usize).unwrap_or(&"?"))
        }
        K::Send | K::SendEnd => format!(
            r#"{{"k":"{k}","t":{:.1},"tid":{},"fence":{},"l":"{}","p":{}}}"#,
            r.t,
            r.tid,
            r.a,
            LABEL_NAMES.get(r.b as usize).unwrap_or(&"?"),
            r.c
        ),
        _ => format!(r#"{{"k":"{k}","t":{:.1},"tid":{},"a":{},"b":{}}}"#, r.t, r.tid, r.a, r.b),
    }
}

#[cfg(windows)]
pub(crate) use live::*;

#[cfg(windows)]
mod live {
    use super::*;
    use std::io::Write as _;
    use std::sync::{Mutex, OnceLock};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    /// Whether the timeline is kept.
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var_os("VICTORY_TIMELINE").is_some_and(|v| v == "1");
            if on {
                let _ = epoch();
                if let Err(e) = std::thread::Builder::new().name("victory-timeline".into()).spawn(worker) {
                    tracing::warn!(error = %e, "no thread for the timeline (VICTORY_TIMELINE=1): nothing is written");
                }
            }
            on
        })
    }

    fn qpc() -> i64 {
        let mut c = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut c) };
        c
    }

    fn qpc_frequency() -> i64 {
        static F: OnceLock<i64> = OnceLock::new();
        *F.get_or_init(|| {
            let mut f = 0;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
            f.max(1)
        })
    }

    /// The timeline's zero (a performance counter value) and the process's
    /// age then, in seconds.
    fn epoch() -> (i64, f64) {
        static E: OnceLock<(i64, f64)> = OnceLock::new();
        *E.get_or_init(|| (qpc(), crate::inject::process_age()))
    }

    /// Microseconds since [`epoch`] of a performance counter value.
    fn us(t: i64) -> f64 {
        (t - epoch().0) as f64 * 1e6 / qpc_frequency() as f64
    }

    /// An event as noted: CPU events in performance counter ticks, card
    /// events in the queue's ticks (`card`).
    #[derive(Clone, Copy)]
    struct Raw {
        t: i64,
        e: i64,
        card: bool,
        k: K,
        tid: u32,
        a: u64,
        b: u32,
        c: u32,
    }

    static EVENTS: Mutex<Vec<Raw>> = Mutex::new(Vec::new());

    fn push(raw: Raw) {
        EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(raw);
    }

    /// Notes a CPU event now.
    pub(crate) fn note(k: K, a: u64, b: u32) {
        if !on() {
            return;
        }
        push(Raw { t: qpc(), e: 0, card: false, k, tid: crate::host::thread_id(), a, b, c: u32::MAX });
    }

    /// A card meter whole list ran from `begin` to `end` (queue ticks);
    /// `kind` as [`K::CardList`] says.
    pub(crate) fn card_list(kind: u32, begin: u64, end: u64) {
        if !on() {
            return;
        }
        push(Raw { t: begin as i64, e: end as i64, card: true, k: K::CardList, tid: 0, a: 0, b: kind, c: 0 });
    }

    /// Stamp pairs: a pair's two lists each write one timestamp; the second
    /// resolves both into the read-back buffer.
    const PAIRS: u32 = 1024;

    struct Stamps {
        /// Kept alive for the lists that write into it.
        _heap: ID3D12QueryHeap,
        _back: ID3D12Resource,
        mapped: usize,
        _allocator: ID3D12CommandAllocator,
        begin: Vec<ID3D12CommandList>,
        end: Vec<ID3D12CommandList>,
    }

    // SAFETY: D3D12 objects are free-threaded; `mapped` stays mapped for the
    // process and is only read by the timeline's thread.
    unsafe impl Send for Stamps {}
    // SAFETY: as above.
    unsafe impl Sync for Stamps {}

    static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();

    #[derive(Default)]
    struct Ring {
        next: u32,
        busy: Vec<bool>,
        /// Pairs sent and not read: pair, when, label.
        pending: std::collections::VecDeque<(u32, i64, u32)>,
        /// What each pair's place held when last read.
        seen: Vec<(u64, u64)>,
        skipped: u64,
        lost: u64,
    }

    static RING: Mutex<Option<Ring>> = Mutex::new(None);

    fn make_stamps() -> Option<Stamps> {
        let host = crate::host::host()?;
        let device = host.device();
        let frequency = host.timestamp_frequency();
        // SAFETY: plain object creation; lists are recorded once and closed.
        unsafe {
            let mut heap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                    &mut heap,
                )
                .ok()?;
            let heap = heap?;
            let back = host.read_back_buffer(u64::from(PAIRS) * 16)?;
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).ok()?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let (mut begin, mut end) = (Vec::with_capacity(PAIRS as usize), Vec::with_capacity(PAIRS as usize));
            for pair in 0..PAIRS {
                let a: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                a.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2);
                a.Close().ok()?;
                let b: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                b.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2 + 1);
                b.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2, 2, &back, u64::from(pair) * 16);
                b.Close().ok()?;
                begin.push(a.cast().ok()?);
                end.push(b.cast().ok()?);
            }
            if mapped.is_null() || frequency == 0 {
                return None;
            }
            *RING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ring {
                busy: vec![false; PAIRS as usize],
                seen: vec![(0, 0); PAIRS as usize],
                ..Default::default()
            });
            Some(Stamps { _heap: heap, _back: back, mapped: mapped as usize, _allocator: allocator, begin, end })
        }
    }

    fn take_pair(label: Label) -> Option<u32> {
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        let ring = ring.as_mut()?;
        let pair = ring.next;
        if ring.busy[pair as usize] {
            ring.skipped += 1;
            return None;
        }
        ring.busy[pair as usize] = true;
        ring.next = (pair + 1) % PAIRS;
        ring.pending.push_back((pair, qpc(), label as u32));
        Some(pair)
    }

    /// The direct queue runs `lists`, from `label`, with `fence` the host
    /// fence value the caller signals behind them (0: none). With the
    /// timeline on, the call and its return are noted and the lists go
    /// between the two stamp lists of a pair.
    ///
    /// # Safety
    ///
    /// As `ID3D12CommandQueue::ExecuteCommandLists`: closed lists for `queue`.
    pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>], label: Label, fence: u64) {
        if !on() {
            // SAFETY: the caller's.
            unsafe { queue.ExecuteCommandLists(lists) };
            return;
        }
        let stamps = STAMPS.get().and_then(Option::as_ref);
        let pair = stamps.and_then(|_| take_pair(label));
        let tid = crate::host::thread_id();
        let c = pair.unwrap_or(u32::MAX);
        let raw = |k| Raw { t: qpc(), e: 0, card: false, k, tid, a: fence, b: label as u32, c };
        match (stamps, pair) {
            (Some(s), Some(p)) => {
                let mut all = Vec::with_capacity(lists.len() + 2);
                all.push(Some(s.begin[p as usize].clone()));
                all.extend_from_slice(lists);
                all.push(Some(s.end[p as usize].clone()));
                push(raw(K::Send));
                // SAFETY: the caller's lists and our two closed ones, whose
                // previous run has been read back ([`take_pair`]).
                unsafe { queue.ExecuteCommandLists(&all) };
            }
            _ => {
                push(raw(K::Send));
                // SAFETY: the caller's.
                unsafe { queue.ExecuteCommandLists(lists) };
            }
        }
        push(raw(K::SendEnd));
    }

    /// Reads stamp pairs sent over a second ago.
    fn read_stamps(s: &Stamps) -> Vec<Raw> {
        let mut out = Vec::new();
        let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ring) = ring.as_mut() else { return out };
        let now = qpc();
        let f = qpc_frequency();
        while let Some(&(pair, at, label)) = ring.pending.front() {
            let age = (now - at) as f64 / f as f64;
            if age < 1.0 {
                break;
            }
            // SAFETY: the pair's sixteen bytes of the mapped read-back buffer.
            let (b, e) = unsafe {
                let p = (s.mapped as *const u64).add(pair as usize * 2);
                (p.read_volatile(), p.add(1).read_volatile())
            };
            let fresh = ring.seen[pair as usize] != (b, e) && b != 0 && e >= b;
            if !fresh && age < 5.0 {
                // Not run yet: looked at again later (the pair stays busy).
                break;
            }
            ring.pending.pop_front();
            ring.busy[pair as usize] = false;
            if fresh {
                ring.seen[pair as usize] = (b, e);
                out.push(Raw { t: b as i64, e: e as i64, card: true, k: K::CardSub, tid: 0, a: 0, b: label, c: pair });
            } else {
                ring.lost += 1;
            }
        }
        out
    }

    /// The queue's clock against the performance counter, newest last.
    fn calibrate(calib: &mut Vec<(u64, i64)>) -> Option<(u64, i64)> {
        let host = crate::host::host()?;
        let (mut g, mut c) = (0u64, 0u64);
        // SAFETY: our queue and two valid out pointers.
        unsafe { host.queue().GetClockCalibration(&mut g, &mut c) }.ok()?;
        if g == 0 || c == 0 {
            return None;
        }
        calib.push((g, c as i64));
        if calib.len() > 512 {
            calib.drain(..256);
        }
        Some((g, c as i64))
    }

    /// Queue ticks to performance counter ticks, by the nearest sample.
    fn to_qpc(calib: &[(u64, i64)], frequency: u64, g: u64) -> Option<i64> {
        let i = calib.partition_point(|&(cg, _)| cg <= g);
        let near = [i.checked_sub(1), (i < calib.len()).then_some(i)]
            .into_iter()
            .flatten()
            .min_by_key(|&j| calib[j].0.abs_diff(g))?;
        let (cg, cc) = calib[near];
        let d = (g as i128 - cg as i128) * qpc_frequency() as i128 / frequency as i128;
        Some(cc + d as i64)
    }

    /// Where the file goes, and the window of process age it covers.
    fn file() -> Option<(std::io::BufWriter<std::fs::File>, f64, f64, String)> {
        let path = std::env::var("VICTORY_TIMELINE_PATH").unwrap_or_else(|_| {
            if std::path::Path::new(r"Z:\out").is_dir() {
                r"Z:\out\timeline.jsonl".into()
            } else {
                "victory-timeline.jsonl".into()
            }
        });
        let num = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(d);
        let (from, secs) = (num("VICTORY_TIMELINE_FROM", 230.0), num("VICTORY_TIMELINE_SECS", 60.0));
        match std::fs::File::create(&path) {
            Ok(f) => Some((std::io::BufWriter::new(f), from, from + secs, path)),
            Err(e) => {
                tracing::warn!(error = %e, path = %path, "the timeline's file could not be made: only the 5-second lines are kept");
                None
            }
        }
    }

    /// What one [`note`] costs the calling thread, in nanoseconds (a
    /// measurement on a list of its own, at start).
    fn note_cost() -> f64 {
        let list: Mutex<Vec<Raw>> = Mutex::new(Vec::with_capacity(4096));
        let started = qpc();
        for i in 0..4096u64 {
            let raw = Raw { t: qpc(), e: 0, card: false, k: K::Hold, tid: crate::host::thread_id(), a: i, b: 0, c: 0 };
            list.lock().unwrap_or_else(|e| e.into_inner()).push(raw);
        }
        (qpc() - started) as f64 * 1e9 / qpc_frequency() as f64 / 4096.0
    }

    /// The timeline's thread: stamps, calibration, the file and the line.
    fn worker() {
        let host = loop {
            if let Some(h) = crate::host::host() {
                break h;
            }
            std::thread::sleep(std::time::Duration::from_millis(200));
        };
        let stamps = STAMPS.get_or_init(make_stamps).as_ref();
        let frequency = host.timestamp_frequency().max(1);
        let cost = note_cost();
        let mut calib: Vec<(u64, i64)> = Vec::new();
        let mut out = file();
        let (age0, from, to) = {
            let (_, age0) = epoch();
            match &out {
                Some((_, from, to, _)) => (age0, *from, *to),
                None => (age0, f64::INFINITY, f64::INFINITY),
            }
        };
        tracing::info!(
            stamps = stamps.is_some(),
            path = out.as_ref().map(|o| o.3.as_str()).unwrap_or("none"),
            from,
            to,
            note_ns = %format!("{cost:.0}"),
            inject = %crate::inject::describe(),
            "the frame's timeline is kept (VICTORY_TIMELINE=1): each call of ours to the queue is wrapped in two stamp lists, \
             events of the window go to the file, a line every 5 s attributes the mean frame"
        );
        if let Some((w, ..)) = out.as_mut() {
            let _ = writeln!(
                w,
                r#"{{"k":"meta","version":1,"qpc_freq":{},"gpu_freq":{frequency},"age0_s":{age0:.3},"from_s":{from},"to_s":{to},"inject":"{}","stamps":{},"note_ns":{cost:.0},"epoch_qpc":{}}}"#,
                qpc_frequency(),
                crate::inject::describe(),
                stamps.is_some(),
                epoch().0
            );
        }
        let mut store: Vec<Rec> = Vec::new();
        let mut written_until = f64::NEG_INFINITY;
        let mut late = 0u64;
        let mut bytes = 0u64;
        let mut last_line = qpc();
        let mut last_calib = 0i64;
        let mut warned = false;
        let cpu_now = || {
            let (user, kernel) = crate::framelog::thread_times();
            user + kernel
        };
        let mut cpu0 = cpu_now();
        let mut events_since = 0u64;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(200));
            let now = qpc();
            let qf = qpc_frequency();
            if (now - last_calib) as f64 / qf as f64 >= 0.5 && calib.is_empty() && !warned {
                warned = true;
                if calibrate(&mut calib).is_none() {
                    tracing::warn!(
                        "the queue's clock calibration failed (GetClockCalibration): the timeline has no card times, only CPU events"
                    );
                }
            }
            if (now - last_calib) as f64 / qf as f64 >= 0.5
                && let Some((g, c)) = calibrate(&mut calib)
            {
                last_calib = now;
                if let Some((w, ..)) = out.as_mut() {
                    let t = us(c);
                    let age = age0 + t / 1e6;
                    if (from - 5.0..to + 5.0).contains(&age) {
                        let _ = writeln!(w, r#"{{"k":"calib","t":{t:.1},"g":{g}}}"#);
                    }
                }
            }
            let mut raws = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
            if let Some(s) = stamps {
                raws.extend(read_stamps(s));
            }
            events_since += raws.len() as u64;
            for r in raws {
                let (t, e) = if r.card {
                    match (to_qpc(&calib, frequency, r.t as u64), to_qpc(&calib, frequency, r.e as u64)) {
                        (Some(t), Some(e)) => (us(t), us(e)),
                        _ => continue,
                    }
                } else {
                    (us(r.t), 0.0)
                };
                if t < written_until {
                    late += 1;
                }
                store.push(Rec { k: r.k, t, e, tid: r.tid, a: r.a, b: r.b, c: r.c });
            }
            store.sort_by(|a, b| a.t.total_cmp(&b.t));
            let now_us = us(now);
            // Everything older than 3 s has arrived (card events come a
            // second or so late): written once, in order.
            let ripe = now_us - 3e6;
            if let Some((w, ..)) = out.as_mut() {
                let start = store.partition_point(|r| r.t < written_until);
                for r in &store[start..] {
                    if r.t >= ripe {
                        break;
                    }
                    let age = age0 + r.t / 1e6;
                    if (from..to).contains(&age) && bytes < 1 << 30 {
                        let line = json(r);
                        bytes += line.len() as u64 + 1;
                        let _ = writeln!(w, "{line}");
                    }
                }
                let _ = w.flush();
            }
            written_until = written_until.max(ripe);
            if (now - last_line) as f64 / qf as f64 >= 5.0 {
                let span = (now - last_line) as f64 / qf as f64;
                last_line = now;
                let frames = attribute(&store, now_us - 8e6, now_us - 3e6);
                let lat = latency(&store, now_us - 8e6, now_us - 3e6);
                let cpu = cpu_now();
                let (skipped, lost) = RING
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map_or((0, 0), |r| (r.skipped, r.lost));
                let per_frame = events_since as f64 / frames.len().max(1) as f64 * 5.0 / span;
                let extra = format!(
                    " | timeline cost: {per_frame:.0} events a frame at about {cost:.0} ns each on the noting threads, its own thread \
                     {:.1} ms of CPU a second; stamp pairs skipped {skipped}, lost {lost}; events arrived too late for the file {late}",
                    (cpu.saturating_sub(cpu0)) as f64 / 1e3 / span
                );
                cpu0 = cpu;
                events_since = 0;
                if !frames.is_empty() {
                    tracing::info!("{}", summary(&frames, &lat, &extra));
                }
            }
            let keep = store.partition_point(|r| r.t < now_us - 12e6);
            store.drain(..keep);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(k: K, t: f64) -> Rec {
        Rec { k, t, e: 0.0, tid: 1, a: 0, b: 0, c: u32::MAX }
    }

    fn card(k: K, t: f64, e: f64, b: u32, c: u32) -> Rec {
        Rec { k, t, e, tid: 0, a: 0, b, c }
    }

    fn sorted(mut v: Vec<Rec>) -> Vec<Rec> {
        v.sort_by(|a, b| a.t.total_cmp(&b.t));
        v
    }

    #[test]
    fn sets_merge_and_answer_membership() {
        let s = Set::from(vec![(5.0, 7.0), (1.0, 3.0), (2.0, 4.0), (9.0, 9.0)]);
        assert_eq!(s.0, vec![(1.0, 4.0), (5.0, 7.0)]);
        assert!(s.contains(1.0) && s.contains(3.9) && s.contains(6.0));
        assert!(!s.contains(4.5) && !s.contains(0.5) && !s.contains(7.0) && !s.contains(9.0));
    }

    /// One 100 us frame: the title submits at 10, we prepare 10-30, call
    /// the queue 30-35, the card starts at 40 and runs a prelude 40-45, a
    /// title list 46-70 and a compare list 72-80, ends at 82; the relay
    /// sees the fence at 85 and lands until 95; the present runs 90-100.
    #[test]
    fn every_moment_of_a_frame_goes_to_one_cause() {
        let title = Label::Title as u32;
        let mut send = rec(K::Send, 30.0);
        send.a = 7;
        send.c = 3;
        let mut send_end = rec(K::SendEnd, 35.0);
        send_end.c = 3;
        let mut seen = rec(K::FenceSeen, 85.0);
        seen.a = 7;
        seen.tid = 2;
        let mut land_b = rec(K::LandBegin, 85.0);
        land_b.tid = 2;
        let mut land_e = rec(K::LandEnd, 95.0);
        land_e.tid = 2;
        land_e.a = 7;
        let mut present = rec(K::PresentBegin, 90.0);
        present.tid = 9;
        let mut p0 = rec(K::PresentEnd, 0.0);
        p0.tid = 9;
        let mut p1 = rec(K::PresentEnd, 100.0);
        p1.tid = 9;
        let recs = sorted(vec![
            p0,
            rec(K::TitleSubmit, 10.0),
            rec(K::Prep, 10.0),
            send,
            send_end,
            card(K::CardSub, 40.0, 82.0, title, 3),
            card(K::CardList, 40.0, 45.0, 2, 0),
            card(K::CardList, 46.0, 70.0, 3, 0),
            card(K::CardList, 72.0, 80.0, 1, 0),
            seen,
            land_b,
            present,
            land_e,
            p1,
        ]);
        let frames = attribute(&recs, 0.0, 1000.0);
        assert_eq!(frames.len(), 1);
        let (us, cats) = frames[0];
        assert_eq!(us, 100.0);
        let get = |name: &str| cats[CATS.iter().position(|c| *c == name).unwrap()];
        assert_eq!(get("title preludes"), 5.0);
        assert_eq!(get("title lists"), 24.0);
        assert_eq!(get("compare lists"), 8.0);
        // 45-46, 70-72, 80-82.
        assert_eq!(get("card inside a submission, no timed list"), 5.0);
        assert_eq!(get("sent, in our queue call"), 5.0);
        assert_eq!(get("sent, after the call returned"), 5.0);
        assert_eq!(get("idle: submit thread prepares"), 20.0);
        // 85-95 landing (present 90-95 is under it), present 95-100.
        assert_eq!(get("idle: landing"), 10.0);
        assert_eq!(get("idle: present"), 5.0);
        // 0-10 and 82-85.
        assert_eq!(get("idle: title had not submitted"), 13.0);
        assert_eq!(cats.iter().sum::<f64>(), 100.0);
        let lat = latency(&recs, 0.0, 1000.0);
        assert_eq!(lat, Latency { start_ms: 0.01, seen_ms: 0.003, landed_ms: 0.01, subs: 1, fenced: 1, acausal: 0 });
        let line = summary(&frames, &lat, "");
        assert!(line.starts_with("timeline per frame (1 frames, mean 0.1 ms"), "{line}");
    }

    #[test]
    fn present_copy_and_injected_delay_have_their_own_places() {
        let own = Label::Own as u32;
        let inject = Label::Inject as u32;
        let recs = sorted(vec![
            rec(K::PresentEnd, 0.0),
            card(K::CardSub, 10.0, 20.0, inject, 1),
            card(K::CardSub, 20.0, 30.0, own, 2),
            card(K::CardList, 21.0, 29.0, 3, 0),
            rec(K::PresentEnd, 40.0),
        ]);
        let (_, cats) = attribute(&recs, 0.0, 100.0)[0];
        assert_eq!(cats[5], 10.0);
        assert_eq!(cats[4], 8.0);
        assert_eq!(cats[C_GAPS], 2.0);
        assert_eq!(cats[C_TITLE], 20.0);
    }

    #[test]
    fn records_are_one_json_object_a_line() {
        let r = card(K::CardSub, 1.0, 2.5, Label::Own as u32, 4);
        assert_eq!(json(&r), r#"{"k":"card_sub","t":1.0,"e":2.5,"l":"own","p":4}"#);
        let r = card(K::CardList, 1.0, 2.0, 1, 0);
        assert_eq!(json(&r), r#"{"k":"card_list","t":1.0,"e":2.0,"kind":"compare"}"#);
        let mut r = rec(K::WaitBegin, 3.0);
        r.b = 5;
        assert_eq!(json(&r), r#"{"k":"wait_begin","t":3.0,"tid":1,"a":0,"b":5}"#);
        assert_eq!(K_NAMES.len(), K::CardList as usize + 1);
    }
}
