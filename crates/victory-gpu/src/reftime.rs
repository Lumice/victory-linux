//! Where a submission's refresh step spends its time
//! (`VICTORY_REFRESH_COMPARE_TIMES=1`, with [`crate::shadow::compare_times`];
//! off by default): wall time per kind of work, split by the thread that did
//! it (the submitting thread inside its refresh step, a thread kept for the
//! wide jobs, any other), and how often. One line a frame.
//!
//! The prefilter skipped 50-58 MB a frame of compares and the submitting
//! thread's refresh step stayed at 30-33 ms (ge-meeyao-refreshpre2-q12-a0/a1):
//! these say what the step is made of instead. Each timer is two clock reads
//! when the switch is on and one load of a flag when it is off.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What is timed.
#[derive(Clone, Copy)]
pub(crate) enum T {
    /// `Shadow::update`, whole.
    Update,
    /// Its asking of the journal and guards (`watch::writes_into_detail`).
    Ask,
    /// Waiting for the journal's lock in an asking.
    JournalWait,
    /// Holding the journal's lock in an asking (all of the asking's work
    /// is done holding it: kernel askings, guards).
    JournalHeld,
    /// An asking tried under the journal's shared lock
    /// (`VICTORY_JOURNAL_SPLIT=1`), answered or not.
    JournalShared,
    /// The kernel's write watch (`GetWriteWatch`), each call.
    Gww,
    /// The guards' part of an asking (`guard_into`), whole.
    Guard,
    /// Waiting for the guards' lock (any taker, also the fault handler).
    GuardsWait,
    /// Making blocks read-only again (`protect`: `VirtualQuery` and
    /// `VirtualProtect` per region).
    Protect,
    /// Questions to Windows about memory (`VirtualQuery`: classifying,
    /// holes).
    Query,
    /// Waiting for a copy's page notes (`copied`) in a refresh.
    CopiedWait,
    /// Planning which pages to take (`plan_stale`, parts).
    Plan,
    /// Pages taken whole (never taken before).
    Whole,
    /// Pages compared (`copy_changed_runs`).
    Compare,
    /// After a refresh (`note_mirror_cpu_dirty`).
    After,
    /// The refresh step's own steps, on the submitting thread: fills of
    /// upload memory,
    StepFill,
    /// the title's buffer copies run on the CPU,
    StepCopy,
    /// GPU-side copies mirrored,
    StepGpuCopy,
    /// host work (`Step::Run`, `Step::Host`),
    StepRun,
    /// a copy's refresh before shaders write it (`flush_one`),
    StepFlushOne,
    /// textures checked one at a time,
    StepTexture,
    /// plane fills,
    StepPlane,
    /// CBV check snapshots,
    StepCbv,
    /// at a flush: the one asking ahead,
    FlushAsk,
    /// the copies' refreshes spread over the threads (wall),
    FlushWide,
    /// the copies' refreshes one after another,
    FlushSerial,
    /// the textures queued.
    FlushTextures,
}

const KINDS: usize = T::FlushTextures as usize + 1;
const NAMES: [&str; KINDS] = [
    "update",
    "asking",
    "journal wait",
    "journal held",
    "journal shared",
    "GetWriteWatch",
    "guards",
    "guards wait",
    "protect",
    "VirtualQuery",
    "copied wait",
    "plan",
    "whole",
    "compare",
    "after",
    "step fill",
    "step copy",
    "step gpu copy",
    "step run",
    "step flush one",
    "step texture",
    "step plane",
    "step cbv",
    "flush ask ahead",
    "flush wide",
    "flush serial",
    "flush textures",
];

/// By thread: the submitting thread in its refresh step, a kept wide thread,
/// any other. Nanoseconds and counts.
static NS: [[AtomicU64; KINDS]; 4] = [const { [const { AtomicU64::new(0) }; KINDS] }; 4];
static N: [[AtomicU64; KINDS]; 4] = [const { [const { AtomicU64::new(0) }; KINDS] }; 4];

thread_local! {
    /// This is the submitting thread: 1 inside its refresh step, 2 asking at
    /// a submission's start (`watch::ask_once`); 0 any other.
    static IN_STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// Whether the timers run: armed from an ordinary thread ([`arm`]), so a
/// timer in the fault handler never reads the environment (which
/// allocates).
pub(crate) fn on() -> bool {
    ARMED.load(Relaxed)
}

static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Reads the switch (once) and arms the timers; called by the submitting
/// thread before its refresh step.
pub(crate) fn arm() {
    if crate::shadow::compare_times() && !ARMED.load(Relaxed) {
        ARMED.store(true, Relaxed);
    }
}

fn class() -> usize {
    match IN_STEP.get() {
        1 => return 0,
        2 => return 3,
        _ => {}
    }
    if crate::shadow::on_wide_worker() {
        1
    } else {
        2
    }
}

/// The submitting thread enters (`true`) or leaves its refresh step.
pub(crate) fn in_step(on: bool) {
    IN_STEP.set(u8::from(on));
}

/// While the returned guard lives, this thread's time counts as the
/// submitting thread's asking at a submission's start; the state before
/// comes back when it is dropped.
pub(crate) fn asking_at_start() -> AskingAtStart {
    AskingAtStart(IN_STEP.replace(2))
}

pub(crate) struct AskingAtStart(u8);

impl Drop for AskingAtStart {
    fn drop(&mut self) {
        IN_STEP.set(self.0);
    }
}

/// A timed stretch: counted when dropped.
pub(crate) struct Span(Option<(std::time::Instant, T)>);

impl Drop for Span {
    fn drop(&mut self) {
        if let Some((started, t)) = self.0.take() {
            add(t, started.elapsed().as_nanos() as u64);
        }
    }
}

/// Times `t` until the span is dropped (nothing when the timers are off).
pub(crate) fn span(t: T) -> Span {
    Span(on().then(|| (std::time::Instant::now(), t)))
}

/// [`span`] of `t` if there is one.
pub(crate) fn span_of(t: Option<T>) -> Span {
    match t {
        Some(t) => span(t),
        None => Span(None),
    }
}

/// Adds `ns` of `t` on this thread's class.
pub(crate) fn add(t: T, ns: u64) {
    let c = class();
    NS[c][t as usize].fetch_add(ns, Relaxed);
    N[c][t as usize].fetch_add(1, Relaxed);
}

/// The frame line's text over `frames` frames, and the counters taken.
pub(crate) fn line(frames: f64) -> String {
    let mut out = String::new();
    for (c, who) in ["submitting thread in its step", "wide threads", "other threads", "submitting thread asking at the start"]
        .iter()
        .enumerate()
    {
        out.push_str(&format!(" | {who}:"));
        for k in 0..KINDS {
            let ns = NS[c][k].swap(0, Relaxed);
            let n = N[c][k].swap(0, Relaxed);
            if n == 0 {
                continue;
            }
            out.push_str(&format!(" {} {:.2} ms/{:.0}", NAMES[k], ns as f64 / 1e6 / frames, n as f64 / frames));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_follow_the_kinds() {
        assert_eq!(NAMES.len(), KINDS);
        assert_eq!(NAMES[T::Update as usize], "update");
        assert_eq!(NAMES[T::FlushTextures as usize], "flush textures");
        // Counted by class, and a line takes them.
        in_step(true);
        add(T::StepFill, 2_000_000);
        in_step(false);
        add(T::StepFill, 1_000_000);
        let first = line(1.0);
        assert!(first.contains("submitting thread in its step: step fill 2.00 ms/1"), "{first}");
        assert!(first.contains("other threads: step fill 1.00 ms/1"), "{first}");
        assert!(!line(1.0).contains("step fill"), "taken");
        {
            let _asking = asking_at_start();
            add(T::Guard, 3_000_000);
        }
        add(T::Guard, 1_000_000);
        let second = line(1.0);
        assert!(second.contains("asking at the start: guards 3.00 ms/1"), "{second}");
        assert!(second.contains("other threads: guards 1.00 ms/1"), "{second}");
    }
}
