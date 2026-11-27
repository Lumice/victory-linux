//! CPU-side frame-time ports of ideas from RAZDA4A-XEN (crossducking/RAZDA4A-XEN,
//! `dev` branch, commit `d16ca9a` "async sweep/bury, unlocked fence/value
//! settle"; GPL-3.0-or-later). Their tree is a squashed VIctory-NVIDIA lineage,
//! so nothing is cherry-picked: each idea is mapped onto this fork's
//! `crate::host` by hand, and each is off unless its switch asks for it.
//!
//! - `VICTORY_OWN_SKIP_HEAP_SYNC=1`: the present's own list (`Host::execute_own`)
//!   does not run `crate::descriptor::sync_heaps` first. That list draws the
//!   second plane through a heap of its own (`crate::over`) and copies; it reads
//!   no title heap, and the pages the title wrote stay marked for the next
//!   submission's sync, which runs before any list that indexes them.
//! - `VICTORY_SETTLE_UNLOCKED=1`: with the relay, a settle for a blocking fence
//!   wait or a memory value (`WHY_FENCE`, `WHY_VALUE`) waits only until what was
//!   in the line when it was asked has landed, without the submission lock. The
//!   decoration-bake publish, which needs uploads a submission being prepared may
//!   still hold, keeps the locked settle.
//! - `VICTORY_BURY_ASYNC=1`: objects retired behind submissions are dropped by a
//!   thread of their own (`victory-bury`, woken at most every
//!   [`BURY_WAKE_MS`] ms), not by the relay thread before it wakes the threads
//!   waiting for a landing.
//! - `VICTORY_SWEEP_ASYNC=1`: the once-a-second sweep runs on a thread of its
//!   own (`victory-sweep`), and no submission settles the line for it.
//!
//! The pure parts (switch parsing, the wake throttle, the landing predicate) are
//! here and tested on any target; the threads and hooks are Windows-only.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// A `1` switch: on only for `1`, `on`, `true` or `yes` (any case).
pub(crate) fn parse_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn switch(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| parse_on(std::env::var(name).ok().as_deref()))
}

/// `VICTORY_OWN_SKIP_HEAP_SYNC=1`.
pub(crate) fn own_skip_heap_sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_OWN_SKIP_HEAP_SYNC")
}

/// `VICTORY_SETTLE_UNLOCKED=1`.
pub(crate) fn settle_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_SETTLE_UNLOCKED")
}

/// `VICTORY_BURY_ASYNC=1`.
pub(crate) fn bury_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_BURY_ASYNC")
}

/// `VICTORY_SWEEP_ASYNC=1`.
pub(crate) fn sweep_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    switch(&ON, "VICTORY_SWEEP_ASYNC")
}

/// The longest the bury thread is left asleep with work due (RAZDA4A: ~10 Hz).
pub(crate) const BURY_WAKE_MS: u64 = 100;

/// Whether a throttled wake is due at `now` (ms) after one at `last`.
pub(crate) fn wake_due(now: u64, last: u64, period: u64) -> bool {
    now >= last.saturating_add(period)
}

/// The unlocked settle's test ([`settle_unlocked`]): what was in the line when
/// it was asked (items up to `want`, counted from the start) has landed, or
/// nothing is in the air or being landed at all.
pub(crate) fn landed_enough(want: u64, landed: u64, line_empty: bool, settling: bool) -> bool {
    landed >= want || (line_empty && !settling)
}

/// Counters for the frame line, swapped to zero each time it is said.
pub(crate) mod stats {
    use super::*;

    /// Submissions of the present's own list.
    pub(crate) static OWN_SUBMITS: AtomicU64 = AtomicU64::new(0);
    /// Microseconds `sync_heaps` took on them (0 while it is skipped).
    pub(crate) static OWN_SYNC_US: AtomicU64 = AtomicU64::new(0);
    /// Of them, syncs skipped (`VICTORY_OWN_SKIP_HEAP_SYNC=1`).
    pub(crate) static OWN_SKIPPED: AtomicU64 = AtomicU64::new(0);
    /// `settle_now` calls for a fence or a memory value, and the microseconds
    /// they took in all (the submission lock included).
    pub(crate) static FENCE_VALUE_CALLS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FENCE_VALUE_US: AtomicU64 = AtomicU64::new(0);
    /// Of those microseconds, waiting for the submission lock alone.
    pub(crate) static FENCE_VALUE_LOCK_US: AtomicU64 = AtomicU64::new(0);
    /// Of the calls, those that took the unlocked path.
    pub(crate) static FENCE_VALUE_UNLOCKED: AtomicU64 = AtomicU64::new(0);
    /// Bury calls on the thread that landed (inline), objects they dropped and
    /// their microseconds.
    pub(crate) static BURY_INLINE_US: AtomicU64 = AtomicU64::new(0);
    pub(crate) static BURY_INLINE_DROPPED: AtomicU64 = AtomicU64::new(0);
    /// The same on the bury thread.
    pub(crate) static BURY_ASYNC_US: AtomicU64 = AtomicU64::new(0);
    pub(crate) static BURY_ASYNC_DROPPED: AtomicU64 = AtomicU64::new(0);
    /// Sweeps that ran, their microseconds, and on which thread.
    pub(crate) static SWEEPS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SWEEP_US: AtomicU64 = AtomicU64::new(0);
    pub(crate) static SWEEPS_ASYNC: AtomicU64 = AtomicU64::new(0);
    /// Settles of the whole line made only so that a sweep could run.
    pub(crate) static SWEEP_SETTLES: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn add(counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    pub(crate) fn take(counter: &AtomicU64) -> u64 {
        counter.swap(0, Ordering::Relaxed)
    }
}

/// The frame line's part: what the four ports did per frame since the last one.
#[cfg(windows)]
pub(crate) fn line(frames: f64) {
    use stats::*;
    let per = |c: &AtomicU64| take(c) as f64 / frames;
    let ms = |c: &AtomicU64| take(c) as f64 / 1000.0 / frames;
    let (own, own_ms, own_skipped) = (per(&OWN_SUBMITS), ms(&OWN_SYNC_US), per(&OWN_SKIPPED));
    let (fv, fv_ms, fv_lock_ms, fv_unlocked) =
        (per(&FENCE_VALUE_CALLS), ms(&FENCE_VALUE_US), ms(&FENCE_VALUE_LOCK_US), per(&FENCE_VALUE_UNLOCKED));
    let (bi_ms, bi_n, ba_ms, ba_n) =
        (ms(&BURY_INLINE_US), per(&BURY_INLINE_DROPPED), ms(&BURY_ASYNC_US), per(&BURY_ASYNC_DROPPED));
    let (sw, sw_ms, sw_async, sw_settles) = (per(&SWEEPS), ms(&SWEEP_US), per(&SWEEPS_ASYNC), per(&SWEEP_SETTLES));
    tracing::info!(
        "razda ports per frame (VICTORY_OWN_SKIP_HEAP_SYNC={}, VICTORY_SETTLE_UNLOCKED={}, VICTORY_BURY_ASYNC={}, \
         VICTORY_SWEEP_ASYNC={}): present's own lists {own:.2}, their heap sync {own_ms:.3} ms ({own_skipped:.2} skipped); \
         fence/value settle calls {fv:.2} taking {fv_ms:.2} ms ({fv_lock_ms:.2} ms for the submission lock, {fv_unlocked:.2} \
         unlocked); bury inline {bi_ms:.3} ms {bi_n:.1} objects, on its own thread {ba_ms:.3} ms {ba_n:.1} objects; sweeps \
         {sw:.3} taking {sw_ms:.2} ms ({sw_async:.3} on their own thread), settles of the line for a sweep {sw_settles:.3}",
        u8::from(own_skip_heap_sync()),
        u8::from(settle_unlocked()),
        u8::from(bury_async()),
        u8::from(sweep_async()),
    );
}

/// The highest submission number the bury thread is asked to bury up to.
#[cfg(windows)]
static BURY_TARGET: AtomicU64 = AtomicU64::new(0);

/// With [`bury_async`]: hands `finished` to the bury thread, waking it at most
/// every [`BURY_WAKE_MS`] (it also looks on its own that often). `bury_now`
/// drops what waited for submissions up to a number and says how many it
/// dropped.
#[cfg(windows)]
pub(crate) fn bury_later(finished: u64, bury_now: fn(u64) -> u64) {
    use std::sync::{Condvar, Mutex};
    static LAST_WAKE: AtomicU64 = AtomicU64::new(0);
    use std::sync::Arc;
    static WAKE: OnceLock<Arc<(Mutex<()>, Condvar)>> = OnceLock::new();
    BURY_TARGET.fetch_max(finished, Ordering::AcqRel);
    let pair = WAKE.get_or_init(|| {
        let pair = Arc::new((Mutex::new(()), Condvar::new()));
        let theirs = pair.clone();
        let spawned = std::thread::Builder::new().name("victory-bury".into()).spawn(move || {
            let (lock, cv) = &*theirs;
            let mut done_up_to = 0u64;
            loop {
                let target = BURY_TARGET.load(Ordering::Acquire);
                if target > done_up_to {
                    let started = std::time::Instant::now();
                    let dropped = bury_now(target);
                    stats::add(&stats::BURY_ASYNC_US, started.elapsed().as_micros() as u64);
                    stats::add(&stats::BURY_ASYNC_DROPPED, dropped);
                    done_up_to = target;
                    continue;
                }
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                // Looked at again under the lock: a wake between the load and
                // the wait would otherwise wait out the timeout.
                if BURY_TARGET.load(Ordering::Acquire) > done_up_to {
                    continue;
                }
                let _ = cv
                    .wait_timeout(guard, std::time::Duration::from_millis(BURY_WAKE_MS))
                    .unwrap_or_else(|e| e.into_inner());
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread to drop retired objects (VICTORY_BURY_ASYNC=1): they wait for its timeout");
        } else {
            tracing::info!(
                wake_ms = BURY_WAKE_MS,
                "retired objects are dropped by a thread of their own, not by the thread that lands (VICTORY_BURY_ASYNC=1)"
            );
        }
        pair
    });
    let now = crate::host::now_ms();
    let last = LAST_WAKE.load(Ordering::Relaxed);
    if wake_due(now, last, BURY_WAKE_MS)
        && LAST_WAKE
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        let _guard = pair.0.lock().unwrap_or_else(|e| e.into_inner());
        pair.1.notify_one();
    }
}

/// With [`sweep_async`]: asks the sweep thread to run `sweep` (which keeps its
/// own once-a-second limit). Never blocks the caller beyond a short lock.
#[cfg(windows)]
pub(crate) fn sweep_later(sweep: fn() -> bool) {
    use std::sync::{Condvar, Mutex};
    use std::sync::Arc;
    static WAKE: OnceLock<Arc<(Mutex<bool>, Condvar)>> = OnceLock::new();
    let pair = WAKE.get_or_init(|| {
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let theirs = pair.clone();
        let spawned = std::thread::Builder::new().name("victory-sweep".into()).spawn(move || {
            let (lock, cv) = &*theirs;
            loop {
                {
                    let mut due = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*due {
                        due = cv.wait(due).unwrap_or_else(|e| e.into_inner());
                    }
                    *due = false;
                }
                let started = std::time::Instant::now();
                if sweep() {
                    stats::add(&stats::SWEEPS, 1);
                    stats::add(&stats::SWEEPS_ASYNC, 1);
                    stats::add(&stats::SWEEP_US, started.elapsed().as_micros() as u64);
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "no thread for the sweep (VICTORY_SWEEP_ASYNC=1): nothing is let go");
        } else {
            tracing::info!(
                "the sweep runs on a thread of its own and no submission settles the line for it (VICTORY_SWEEP_ASYNC=1)"
            );
        }
        pair
    });
    if let Ok(mut due) = pair.0.try_lock() {
        *due = true;
        pair.1.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_are_opt_in() {
        assert!(!parse_on(None));
        assert!(!parse_on(Some("")));
        assert!(!parse_on(Some("0")));
        assert!(!parse_on(Some("2")));
        assert!(!parse_on(Some("off")));
        assert!(parse_on(Some("1")));
        assert!(parse_on(Some(" ON ")));
        assert!(parse_on(Some("true")));
        assert!(parse_on(Some("Yes")));
    }

    #[test]
    fn wake_throttle() {
        assert!(wake_due(100, 0, 100));
        assert!(!wake_due(99, 0, 100));
        assert!(wake_due(250, 150, 100));
        assert!(!wake_due(5, u64::MAX - 1, 100), "no overflow");
        assert!(wake_due(0, 0, 0));
    }

    #[test]
    fn unlocked_settle_waits_only_for_what_was_asked() {
        // Asked at 10 items in: 9 landed, more in the air.
        assert!(!landed_enough(10, 9, false, false));
        assert!(!landed_enough(10, 9, true, true), "the last ones are being landed");
        // Those 10 landed; later items (the submitting thread went on) are
        // not waited for.
        assert!(landed_enough(10, 10, false, true));
        assert!(landed_enough(10, 12, false, false));
        // Nothing in the air and nothing being landed.
        assert!(landed_enough(10, 3, true, false));
    }
}
