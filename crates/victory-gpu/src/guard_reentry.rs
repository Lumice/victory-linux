//! Lock-free re-entrancy guard and side queue for `watch`'s vectored exception
//! handler (`on_write`).
//!
//! When a thread already holds `GUARDS` (or `VIEWS`, which `open` may acquire
//! for aliased views) and takes a write access violation, locking `GUARDS` in
//! the VEH would self-deadlock (or invert `VIEWS -> GUARDS`). This module tracks
//! per-thread lock ownership via thread-local depth counters, routes re-entrant
//! faults through a lock-free, allocation-free side queue, and records
//! diagnostic counters.
//!
//! Kept OS-independent so all re-entrancy and side-queue invariants run in
//! native host unit tests (`cargo test -p victory-gpu`).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Maximum distinct blocks buffered lock-free before conservative drain.
pub(crate) const CAPACITY: usize = 256;

/// Sentinel marking an unused slot in the lock-free side queue.
const EMPTY: usize = usize::MAX;

thread_local! {
    /// Number of active `GUARDS` holds on the current thread.
    static GUARDS_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Number of active `VIEWS` holds on the current thread.
    static VIEWS_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// RAII token marking the current thread as holding `GUARDS`.
///
/// Must be stored AFTER the `MutexGuard` in any wrapper struct so Rust drops
/// the `MutexGuard` before decrementing `GUARDS_DEPTH`.
pub(crate) struct GuardHold;

impl GuardHold {
    pub(crate) fn enter() -> Self {
        GUARDS_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for GuardHold {
    fn drop(&mut self) {
        GUARDS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// RAII token marking the current thread as holding `VIEWS`.
///
/// Must be stored AFTER the `MutexGuard` in any wrapper struct so Rust drops
/// the `MutexGuard` before decrementing `VIEWS_DEPTH`.
pub(crate) struct ViewsHold;

impl ViewsHold {
    pub(crate) fn enter() -> Self {
        VIEWS_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        Self
    }
}

impl Drop for ViewsHold {
    fn drop(&mut self) {
        VIEWS_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Whether the current thread currently holds `GUARDS`.
pub(crate) fn in_guards() -> bool {
    GUARDS_DEPTH.with(|d| d.get() != 0)
}

/// Whether the current thread currently holds `VIEWS`.
pub(crate) fn in_views() -> bool {
    VIEWS_DEPTH.with(|d| d.get() != 0)
}

/// Whether the current thread holds any lock that the VEH write handler may
/// take (`GUARDS` or `VIEWS`).
pub(crate) fn in_veh_locks() -> bool {
    in_guards() || in_views()
}

/// Result of attempting to unprotect a faulting page without taking locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnprotectOutcome {
    /// Page was read-only and has now been made read-write; record its block.
    Unprotected,
    /// Page was already writable (e.g. opened concurrently); resume execution.
    AlreadyWritable,
    /// Fault is not a guardable read-only page (uncommitted, `MEM_IMAGE`, etc.).
    NotGuardable,
}

/// Decision produced by [`GuardReentry::try_handle_write`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReentrantAction {
    /// Current thread does not hold `GUARDS`/`VIEWS`: run the normal locked path.
    NotReentrant,
    /// Re-entrant fault handled without taking any lock: resume execution.
    Handled { unprotected: bool },
    /// Re-entrant fault cannot be handled safely: continue exception search.
    PassThrough,
}

/// Snapshot of lock-free guard re-entrancy and guard-narrowing counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GuardReentryStats {
    /// Re-entrant write faults unprotected and queued without locking `GUARDS`.
    pub(crate) faults: u64,
    /// Re-entrant write faults found already writable without locking `GUARDS`.
    pub(crate) already_writable: u64,
    /// Times the fixed-capacity side queue overflowed (triggering conservative drain).
    pub(crate) overflows: u64,
    /// Blocks reconciled from the side queue once `GUARDS` was owned cleanly.
    pub(crate) drained: u64,
    /// Committed non-`MEM_MAPPED` blocks (e.g. `MEM_PRIVATE` heap or `MEM_IMAGE`)
    /// skipped by `protect_here` / `protect_alias`.
    pub(crate) skipped_non_mapped: u64,
}

/// Fixed-capacity lock-free side queue + counters for re-entrant VEH write faults.
pub(crate) struct GuardReentry {
    slots: [AtomicUsize; CAPACITY],
    pending: AtomicBool,
    overflow: AtomicBool,
    faults: AtomicU64,
    already_writable: AtomicU64,
    overflows: AtomicU64,
    drained: AtomicU64,
    skipped_non_mapped: AtomicU64,
}

impl GuardReentry {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { AtomicUsize::new(EMPTY) }; CAPACITY],
            pending: AtomicBool::new(false),
            overflow: AtomicBool::new(false),
            faults: AtomicU64::new(0),
            already_writable: AtomicU64::new(0),
            overflows: AtomicU64::new(0),
            drained: AtomicU64::new(0),
            skipped_non_mapped: AtomicU64::new(0),
        }
    }

    /// Lock-free check for whether any re-entrant opens await reconciliation.
    #[inline]
    pub(crate) fn has_pending(&self) -> bool {
        self.pending.load(Ordering::Acquire)
    }

    /// Records `block` in the lock-free side queue. Returns `false` on overflow
    /// (in which case `overflow` is latched so the next [`drain`] reconciles
    /// conservatively).
    pub(crate) fn push(&self, block: usize) -> bool {
        if block == EMPTY {
            self.overflow.store(true, Ordering::SeqCst);
            self.overflows.fetch_add(1, Ordering::Relaxed);
            self.pending.store(true, Ordering::SeqCst);
            return false;
        }
        for slot in &self.slots {
            if slot.load(Ordering::Relaxed) == EMPTY
                && slot
                    .compare_exchange(EMPTY, block, Ordering::SeqCst, Ordering::Relaxed)
                    .is_ok()
            {
                self.pending.store(true, Ordering::SeqCst);
                return true;
            }
        }
        self.overflow.store(true, Ordering::SeqCst);
        self.overflows.fetch_add(1, Ordering::Relaxed);
        self.pending.store(true, Ordering::SeqCst);
        false
    }

    /// Handles a write access violation at `block` without locking `GUARDS`
    /// when `reentrant` is true.
    pub(crate) fn try_handle_write(
        &self,
        reentrant: bool,
        block: usize,
        unprotect: impl FnOnce() -> UnprotectOutcome,
    ) -> ReentrantAction {
        if !reentrant {
            return ReentrantAction::NotReentrant;
        }
        match unprotect() {
            UnprotectOutcome::Unprotected => {
                self.push(block);
                self.faults.fetch_add(1, Ordering::Relaxed);
                ReentrantAction::Handled { unprotected: true }
            }
            UnprotectOutcome::AlreadyWritable => {
                self.already_writable.fetch_add(1, Ordering::Relaxed);
                ReentrantAction::Handled { unprotected: false }
            }
            UnprotectOutcome::NotGuardable => ReentrantAction::PassThrough,
        }
    }

    /// Drains all queued blocks into `f`. Returns `true` if the side queue had
    /// overflowed since the previous drain.
    pub(crate) fn drain(&self, mut f: impl FnMut(usize)) -> bool {
        if !self.pending.swap(false, Ordering::SeqCst) {
            return false;
        }
        let overflowed = self.overflow.swap(false, Ordering::SeqCst);
        let mut count = 0u64;
        for slot in &self.slots {
            let block = slot.swap(EMPTY, Ordering::SeqCst);
            if block != EMPTY {
                f(block);
                count += 1;
            }
        }
        if count > 0 {
            self.drained.fetch_add(count, Ordering::Relaxed);
        }
        overflowed
    }

    /// Records `blocks` committed non-`MEM_MAPPED` blocks refused by the guard.
    pub(crate) fn record_skipped_non_mapped(&self, blocks: u64) {
        if blocks > 0 {
            self.skipped_non_mapped.fetch_add(blocks, Ordering::Relaxed);
        }
    }

    /// Lock-free snapshot of cumulative counters.
    pub(crate) fn stats(&self) -> GuardReentryStats {
        GuardReentryStats {
            faults: self.faults.load(Ordering::Relaxed),
            already_writable: self.already_writable.load(Ordering::Relaxed),
            overflows: self.overflows.load(Ordering::Relaxed),
            drained: self.drained.load(Ordering::Relaxed),
            skipped_non_mapped: self.skipped_non_mapped.load(Ordering::Relaxed),
        }
    }
}

/// Process-wide re-entrancy side queue and counters used by `watch` and logged
/// periodically by `host::Meter`.
pub(crate) static REENTRY: GuardReentry = GuardReentry::new();

pub(crate) fn stats() -> GuardReentryStats {
    REENTRY.stats()
}

pub(crate) fn record_skipped_non_mapped(blocks: u64) {
    REENTRY.record_skipped_non_mapped(blocks);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::{Arc, Barrier};

    #[test]
    fn non_reentrant_write_defers_to_locked_path() {
        let q = GuardReentry::new();
        let mut called = false;
        let action = q.try_handle_write(false, 42, || {
            called = true;
            UnprotectOutcome::Unprotected
        });
        assert_eq!(action, ReentrantAction::NotReentrant);
        assert!(!called);
        assert!(!q.has_pending());
        assert_eq!(q.stats(), GuardReentryStats::default());
    }

    #[test]
    fn reentrant_write_unprotects_queues_counts_and_drains() {
        let q = GuardReentry::new();
        assert!(!in_guards());
        let hold = GuardHold::enter();
        assert!(in_guards());
        assert!(in_veh_locks());

        let action = q.try_handle_write(in_veh_locks(), 0x123, || UnprotectOutcome::Unprotected);
        assert_eq!(action, ReentrantAction::Handled { unprotected: true });
        assert!(q.has_pending());

        // Block 0 is also valid (sentinel is usize::MAX).
        let action0 = q.try_handle_write(in_veh_locks(), 0, || UnprotectOutcome::Unprotected);
        assert_eq!(action0, ReentrantAction::Handled { unprotected: true });

        drop(hold);
        assert!(!in_guards());
        assert!(!in_veh_locks());

        let mut got = Vec::new();
        let overflowed = q.drain(|b| got.push(b));
        assert!(!overflowed);
        got.sort_unstable();
        assert_eq!(got, vec![0, 0x123]);
        assert!(!q.has_pending());

        let s = q.stats();
        assert_eq!(s.faults, 2);
        assert_eq!(s.already_writable, 0);
        assert_eq!(s.overflows, 0);
        assert_eq!(s.drained, 2);
    }

    #[test]
    fn nested_guard_and_views_holds_track_depth_and_thread_isolation() {
        assert!(!in_guards());
        assert!(!in_views());
        assert!(!in_veh_locks());

        let g1 = GuardHold::enter();
        let g2 = GuardHold::enter();
        assert!(in_guards());
        assert!(in_veh_locks());

        // Another thread must not observe this thread's lock depth.
        let other_sees = std::thread::spawn(|| (in_guards(), in_views(), in_veh_locks()))
            .join()
            .unwrap();
        assert_eq!(other_sees, (false, false, false));

        drop(g2);
        assert!(in_guards(), "outer guard still held");
        let v1 = ViewsHold::enter();
        assert!(in_views());
        drop(g1);
        assert!(!in_guards());
        assert!(in_views());
        assert!(in_veh_locks(), "VIEWS still held");
        drop(v1);
        assert!(!in_views());
        assert!(!in_veh_locks());
    }

    #[test]
    fn not_guardable_and_already_writable_behave_distinctly() {
        let q = GuardReentry::new();
        let _hold = GuardHold::enter();

        assert_eq!(
            q.try_handle_write(in_veh_locks(), 7, || UnprotectOutcome::NotGuardable),
            ReentrantAction::PassThrough
        );
        assert_eq!(
            q.try_handle_write(in_veh_locks(), 8, || UnprotectOutcome::AlreadyWritable),
            ReentrantAction::Handled { unprotected: false }
        );
        assert!(!q.has_pending());
        let s = q.stats();
        assert_eq!(s.faults, 0);
        assert_eq!(s.already_writable, 1);
        assert_eq!(s.drained, 0);
    }

    #[test]
    fn queue_overflow_flags_conservative_drain_and_recovers() {
        let q = GuardReentry::new();
        for b in 0..CAPACITY {
            assert_eq!(
                q.try_handle_write(true, b + 100, || UnprotectOutcome::Unprotected),
                ReentrantAction::Handled { unprotected: true }
            );
        }
        assert_eq!(q.stats().overflows, 0);
        // One more overflows the fixed side queue.
        assert_eq!(
            q.try_handle_write(true, 9999, || UnprotectOutcome::Unprotected),
            ReentrantAction::Handled { unprotected: true }
        );
        assert_eq!(q.stats().overflows, 1);
        assert_eq!(q.stats().faults, (CAPACITY + 1) as u64);

        let mut drained = BTreeSet::new();
        let overflowed = q.drain(|b| {
            drained.insert(b);
        });
        assert!(overflowed);
        assert_eq!(drained.len(), CAPACITY);
        assert!(!q.has_pending());

        // After drain, the queue accepts new entries cleanly without overflow.
        assert_eq!(
            q.try_handle_write(true, 555, || UnprotectOutcome::Unprotected),
            ReentrantAction::Handled { unprotected: true }
        );
        let mut after = Vec::new();
        assert!(!q.drain(|b| after.push(b)));
        assert_eq!(after, vec![555]);
    }

    #[test]
    fn skipped_non_mapped_counter_tracks_refused_blocks() {
        let q = GuardReentry::new();
        q.record_skipped_non_mapped(0);
        q.record_skipped_non_mapped(3);
        q.record_skipped_non_mapped(5);
        assert_eq!(q.stats().skipped_non_mapped, 8);

        let before = stats().skipped_non_mapped;
        record_skipped_non_mapped(2);
        assert_eq!(stats().skipped_non_mapped, before + 2);
    }

    #[test]
    fn concurrent_pushes_and_drains_preserve_all_blocks() {
        let q = Arc::new(GuardReentry::new());
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let q = q.clone();
            let barrier = barrier.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                for k in 0..32usize {
                    let block = tid * 100 + k + 1;
                    assert!(q.push(block));
                }
            }));
        }
        let q_drain = q.clone();
        let barrier_drain = barrier.clone();
        let drainer = std::thread::spawn(move || {
            barrier_drain.wait();
            let mut seen = BTreeSet::new();
            for _ in 0..200 {
                let overflowed = q_drain.drain(|b| {
                    seen.insert(b);
                });
                assert!(!overflowed);
                std::thread::yield_now();
            }
            seen
        });
        for h in handles {
            h.join().unwrap();
        }
        let mut seen = drainer.join().unwrap();
        let overflowed = q.drain(|b| {
            seen.insert(b);
        });
        assert!(!overflowed);
        assert_eq!(seen.len(), 4 * 32);
        for tid in 0..4usize {
            for k in 0..32usize {
                assert!(seen.contains(&(tid * 100 + k + 1)));
            }
        }
    }
}
