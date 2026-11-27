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
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};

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
    /// Watch probes deferred (instead of latching `NOT_WATCHED`) because the
    /// queried range was `MEM_FREE` or reserved-only (`DeferredUnmapped`).
    pub(crate) watch_deferred: u64,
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
    watch_deferred: AtomicU64,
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
            watch_deferred: AtomicU64::new(0),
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

    /// Records `count` watch probes deferred because the range is not mapped yet.
    pub(crate) fn record_watch_deferred(&self, count: u64) {
        if count > 0 {
            self.watch_deferred.fetch_add(count, Ordering::Relaxed);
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
            watch_deferred: self.watch_deferred.load(Ordering::Relaxed),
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

pub(crate) fn record_watch_deferred(count: u64) {
    REENTRY.record_watch_deferred(count);
}

/// Coarse virtual-memory region classification for deciding whether a range
/// that failed `GetWriteWatch` can be view-guarded, should be deferred until
/// mapped/committed, or is permanently non-watchable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionKind {
    /// Mapped section view (`MEM_MAPPED`) with guardable or already-guarded
    /// protection (or `SEC_RESERVE` view).
    MappedView,
    /// `MEM_FREE` or non-mapped `MEM_RESERVE` (not mapped or committed yet).
    UnmappedOrReserved,
    /// Committed non-`MEM_MAPPED` (`MEM_PRIVATE`, `MEM_IMAGE`), non-RW
    /// committed protection (`PAGE_GUARD`, `PAGE_NOACCESS`, execute, etc.),
    /// or query failure.
    NotWatchable,
}

/// Range-level classification returned by [`classify_range_regions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeWatchClass {
    /// Contains a mapped view (`MEM_MAPPED`) -> use read-only view guards.
    View,
    /// Every queried region is `MEM_FREE` or non-mapped `MEM_RESERVE` -> not
    /// mapped/committed yet; defer and re-evaluate on commit/remap notifications.
    DeferredUnmapped,
    /// Null/empty range, query failure, or committed non-watchable memory ->
    /// never guard and may latch `NOT_WATCHED`.
    NotWatchable,
}

/// Pure range classifier shared by `watch::classify_view` and host unit tests.
///
/// Walks `[start, end)` region-by-region via `query(at) -> Option<(RegionKind, next_addr)>`.
/// - Rejects `[0, min_addr)` (null guard block) and empty ranges.
/// - Returns `View` as soon as a `MappedView` region is seen.
/// - Returns `NotWatchable` on any `NotWatchable` region or query error.
/// - Returns `DeferredUnmapped` when the entire range (or the first region when
///   `holes == false`) is `MEM_FREE` or non-mapped `MEM_RESERVE`.
pub(crate) fn classify_range_regions(
    start: usize,
    end: usize,
    min_addr: usize,
    holes: bool,
    mut query: impl FnMut(usize) -> Option<(RegionKind, usize)>,
) -> RangeWatchClass {
    if start < min_addr || start >= end {
        return RangeWatchClass::NotWatchable;
    }
    let mut at = start;
    loop {
        let Some((kind, next)) = query(at) else {
            return RangeWatchClass::NotWatchable;
        };
        match kind {
            RegionKind::MappedView => return RangeWatchClass::View,
            RegionKind::NotWatchable => return RangeWatchClass::NotWatchable,
            RegionKind::UnmappedOrReserved => {
                if !holes || next <= at || next >= end {
                    return RangeWatchClass::DeferredUnmapped;
                }
                at = next;
            }
        }
    }
}

/// Capacity of the fixed-size commit/remap notification ring buffer.
pub(crate) const MAPPING_RING_CAP: usize = 1024;

struct MappingRing {
    entries: [(usize, usize); MAPPING_RING_CAP],
    head_seq: u64,
}

/// Allocation-free ring buffer of recent title memory commit/remap ranges
/// reported by `title_pages_changed`, `title_memory_remapped`, and
/// `title_memory_view`.
///
/// Leaf lock only (never acquires `GUARDS`, `VIEWS`, or `JOURNAL`, and never
/// allocates). Callers capture [`MappingNotifier::seq`] BEFORE probing a range;
/// if the probe reports `DeferredUnmapped`, later refreshes short-circuit with
/// a single atomic load until a notification overlaps the deferred range (or
/// the ring wraps, in which case [`MappingNotifier::changed_since`]
/// conservatively returns `true`).
pub(crate) struct MappingNotifier {
    seq: AtomicU64,
    ring: Mutex<MappingRing>,
}

impl MappingNotifier {
    pub(crate) const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            ring: Mutex::new(MappingRing {
                entries: [(0, 0); MAPPING_RING_CAP],
                head_seq: 0,
            }),
        }
    }

    /// Current monotonically increasing notification sequence number.
    #[inline]
    pub(crate) fn seq(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }

    /// Records that `[at, at + len)` was committed, mapped, or remapped.
    pub(crate) fn notify(&self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        let mut r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let next = r.head_seq.wrapping_add(1);
        r.entries[(next as usize) % MAPPING_RING_CAP] = (at, end);
        r.head_seq = next;
        self.seq.store(next, Ordering::Release);
    }

    /// Whether any commit/remap notification recorded strictly after `since_seq`
    /// overlapped `[from, to)` (or the ring wrapped since `since_seq`).
    pub(crate) fn changed_since(&self, since_seq: u64, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        let cur = self.seq.load(Ordering::Acquire);
        if cur == since_seq {
            return false;
        }
        if cur.wrapping_sub(since_seq) > MAPPING_RING_CAP as u64 {
            return true;
        }
        let r = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let cur = r.head_seq;
        let delta = cur.wrapping_sub(since_seq);
        if delta == 0 {
            return false;
        }
        if delta > MAPPING_RING_CAP as u64 {
            return true;
        }
        for step in 1..=delta {
            let s = since_seq.wrapping_add(step);
            let (a, b) = r.entries[(s as usize) % MAPPING_RING_CAP];
            if a < to && from < b {
                return true;
            }
        }
        false
    }
}

/// Process-wide commit/remap notifier waking deferred shadow watches.
pub(crate) static MAPPING_EVENTS: MappingNotifier = MappingNotifier::new();

pub(crate) const WATCH_UNKNOWN: u8 = 0;
pub(crate) const WATCH_ACTIVE: u8 = 1;
pub(crate) const WATCH_NOT_WATCHED: u8 = 2;
pub(crate) const WATCH_DEFERRED: u8 = 3;
pub(crate) const WATCH_ACTIVE_WITH_DEFERRED: u8 = 4;

/// Outcome of a watch probe (`watch::writes_into`) for a shadow buffer range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeOutcome {
    /// Watchable via kernel `GetWriteWatch` or view guards.
    Watched,
    /// Every queried region was `MEM_FREE` or non-mapped `MEM_RESERVE`; defer
    /// until mapped/committed rather than latching `NOT_WATCHED`.
    DeferredUnmapped,
    /// Permanently non-watchable committed memory (`MEM_PRIVATE` without
    /// write-watch, `MEM_IMAGE`, non-RW committed, null/empty).
    NotWatchable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeferredSpan {
    pub(crate) seq: u64,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) frame: u64,
}

/// Outcome of updating [`ShadowWatch`] after a `DeferredUnmapped` probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeferAction {
    /// Not deferred (probe was not `DeferredUnmapped`, or copy is `NOT_WATCHED`).
    NotDeferred,
    /// Newly deferred span (or mapping/commit notification arrived since the
    /// prior deferred probe): bump `watch_deferred` and run the one-shot copy.
    NewlyDeferred,
    /// Same span re-checked (e.g. periodic frame fallback) with no overlapping
    /// mapping notification and still unmapped: skip redundant copy & counter bump.
    StillDeferred,
}

/// Per-`Shadow` watch state machine.
///
/// Prevents a transient `MEM_FREE` / reserved-only range from permanently
/// latching `WATCH_NOT_WATCHED` (which would otherwise force whole-buffer copies
/// and `copy not write-watched` settles for the lifetime of the copy).
pub(crate) struct ShadowWatch {
    state: AtomicU8,
    deferred: Mutex<Option<DeferredSpan>>,
}

impl ShadowWatch {
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(WATCH_UNKNOWN),
            deferred: Mutex::new(None),
        }
    }

    pub(crate) const fn new_not_watched() -> Self {
        Self {
            state: AtomicU8::new(WATCH_NOT_WATCHED),
            deferred: Mutex::new(None),
        }
    }

    #[inline]
    pub(crate) fn is_not_watched(&self) -> bool {
        self.state.load(Ordering::Relaxed) == WATCH_NOT_WATCHED
    }

    #[cfg(test)]
    pub(crate) fn state(&self) -> u8 {
        self.state.load(Ordering::Relaxed)
    }

    /// Whether `[from, to)` is already known to lie inside a deferred unmapped
    /// span with no overlapping commit/remap notification since `seq` (and
    /// within the periodic safety-net recheck window `recheck_frames`).
    pub(crate) fn is_still_deferred(
        &self,
        from: usize,
        to: usize,
        frame: u64,
        recheck_frames: u64,
        notifier: &MappingNotifier,
    ) -> bool {
        let st = self.state.load(Ordering::Relaxed);
        if st != WATCH_DEFERRED && st != WATCH_ACTIVE_WITH_DEFERRED {
            return false;
        }
        let guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let Some(d) = *guard else {
            return false;
        };
        if from < d.from || to > d.to {
            return false;
        }
        if recheck_frames > 0 && frame.saturating_sub(d.frame) >= recheck_frames {
            return false;
        }
        !notifier.changed_since(d.seq, from, to)
    }

    /// Whether ask-ahead (`ask_once` / `ask_ahead`) should skip `[from, to)`:
    /// true for permanently non-watchable copies and for ranges currently
    /// waiting on a mapping/commit notification.
    pub(crate) fn skip_ask_ahead(
        &self,
        from: usize,
        to: usize,
        frame: u64,
        recheck_frames: u64,
        notifier: &MappingNotifier,
    ) -> bool {
        let st = self.state.load(Ordering::Relaxed);
        if st == WATCH_NOT_WATCHED {
            return true;
        }
        if st == WATCH_DEFERRED || st == WATCH_ACTIVE_WITH_DEFERRED {
            return self.is_still_deferred(from, to, frame, recheck_frames, notifier);
        }
        false
    }

    /// Applies `outcome` from probing `[from, to)` (whose `seq_before` was
    /// captured prior to the probe). Returns [`DeferAction`] telling the caller
    /// whether this probe newly deferred watching (increment `watch_deferred`
    /// and perform the one-shot copy) or re-confirmed an unchanged deferred span.
    pub(crate) fn record_probe(
        &self,
        outcome: ProbeOutcome,
        seq_before: u64,
        from: usize,
        to: usize,
        frame: u64,
        notifier: &MappingNotifier,
    ) -> DeferAction {
        match outcome {
            ProbeOutcome::Watched => {
                let st = self.state.load(Ordering::Relaxed);
                if st == WATCH_ACTIVE || st == WATCH_NOT_WATCHED {
                    return DeferAction::NotDeferred;
                }
                if st == WATCH_UNKNOWN
                    && self
                        .state
                        .compare_exchange(
                            WATCH_UNKNOWN,
                            WATCH_ACTIVE,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                {
                    return DeferAction::NotDeferred;
                }
                let mut guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                let cur = self.state.load(Ordering::Relaxed);
                match cur {
                    WATCH_UNKNOWN | WATCH_DEFERRED => {
                        *guard = None;
                        self.state.store(WATCH_ACTIVE, Ordering::Release);
                    }
                    WATCH_ACTIVE_WITH_DEFERRED => {
                        if guard.is_none_or(|d| from < d.to && d.from < to) {
                            *guard = None;
                            self.state.store(WATCH_ACTIVE, Ordering::Release);
                        }
                    }
                    _ => {}
                }
                DeferAction::NotDeferred
            }
            ProbeOutcome::DeferredUnmapped => {
                let mut guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                let cur = self.state.load(Ordering::Relaxed);
                if cur == WATCH_NOT_WATCHED {
                    return DeferAction::NotDeferred;
                }
                let action = match *guard {
                    // Periodic re-probe of an already-covered span with no
                    // overlapping mapping notification since the previous probe.
                    Some(d)
                        if from >= d.from
                            && to <= d.to
                            && !notifier.changed_since(d.seq, from, to) =>
                    {
                        *guard = Some(DeferredSpan {
                            seq: seq_before,
                            from: d.from,
                            to: d.to,
                            frame,
                        });
                        DeferAction::StillDeferred
                    }
                    // Extend only when contiguous/overlapping with no mapping
                    // change on the prior span; never merge across a gap.
                    Some(d)
                        if from <= d.to
                            && d.from <= to
                            && !notifier.changed_since(d.seq, d.from, d.to) =>
                    {
                        *guard = Some(DeferredSpan {
                            seq: d.seq,
                            from: d.from.min(from),
                            to: d.to.max(to),
                            frame: d.frame.min(frame),
                        });
                        DeferAction::NewlyDeferred
                    }
                    _ => {
                        *guard = Some(DeferredSpan {
                            seq: seq_before,
                            from,
                            to,
                            frame,
                        });
                        DeferAction::NewlyDeferred
                    }
                };
                let next = match cur {
                    WATCH_ACTIVE | WATCH_ACTIVE_WITH_DEFERRED => WATCH_ACTIVE_WITH_DEFERRED,
                    _ => WATCH_DEFERRED,
                };
                self.state.store(next, Ordering::Release);
                action
            }
            ProbeOutcome::NotWatchable => {
                let mut guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                *guard = None;
                self.state.store(WATCH_NOT_WATCHED, Ordering::Release);
                DeferAction::NotDeferred
            }
        }
    }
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

    #[test]
    fn classify_range_regions_defers_unmapped_and_refuses_non_watchable() {
        const BLOCK: usize = 64 << 10;
        let query_slice = |regions: &[(usize, usize, RegionKind)]| {
            let regions = regions.to_vec();
            move |at: usize| {
                regions
                    .iter()
                    .find(|&&(a, b, _)| a <= at && at < b)
                    .map(|&(_, b, k)| (k, b))
            }
        };

        // Null guard block and empty ranges are permanently not watchable.
        assert_eq!(
            classify_range_regions(0, 4 * BLOCK, BLOCK, true, |_| Some((RegionKind::MappedView, 4 * BLOCK))),
            RangeWatchClass::NotWatchable
        );
        assert_eq!(
            classify_range_regions(4 * BLOCK, 4 * BLOCK, BLOCK, true, |_| Some((RegionKind::MappedView, 5 * BLOCK))),
            RangeWatchClass::NotWatchable
        );

        // Pure MEM_FREE or reserved-only (or mixed free + reserve) defer until mapped.
        assert_eq!(
            classify_range_regions(
                BLOCK,
                4 * BLOCK,
                BLOCK,
                true,
                query_slice(&[(BLOCK, 4 * BLOCK, RegionKind::UnmappedOrReserved)])
            ),
            RangeWatchClass::DeferredUnmapped
        );
        assert_eq!(
            classify_range_regions(
                BLOCK,
                4 * BLOCK,
                BLOCK,
                true,
                query_slice(&[
                    (BLOCK, 2 * BLOCK, RegionKind::UnmappedOrReserved),
                    (2 * BLOCK, 4 * BLOCK, RegionKind::UnmappedOrReserved),
                ])
            ),
            RangeWatchClass::DeferredUnmapped
        );
        // Without hole-walking (`holes = false`), an unmapped first region still defers.
        assert_eq!(
            classify_range_regions(
                BLOCK,
                4 * BLOCK,
                BLOCK,
                false,
                query_slice(&[
                    (BLOCK, 2 * BLOCK, RegionKind::UnmappedOrReserved),
                    (2 * BLOCK, 4 * BLOCK, RegionKind::MappedView),
                ])
            ),
            RangeWatchClass::DeferredUnmapped
        );

        // Leading hole followed by a mapped view is a View.
        assert_eq!(
            classify_range_regions(
                BLOCK,
                4 * BLOCK,
                BLOCK,
                true,
                query_slice(&[
                    (BLOCK, 2 * BLOCK, RegionKind::UnmappedOrReserved),
                    (2 * BLOCK, 3 * BLOCK, RegionKind::MappedView),
                    (3 * BLOCK, 4 * BLOCK, RegionKind::UnmappedOrReserved),
                ])
            ),
            RangeWatchClass::View
        );

        // Committed MEM_PRIVATE / MEM_IMAGE / non-RW (directly or after a hole) are NotWatchable.
        assert_eq!(
            classify_range_regions(
                BLOCK,
                2 * BLOCK,
                BLOCK,
                true,
                query_slice(&[(BLOCK, 2 * BLOCK, RegionKind::NotWatchable)])
            ),
            RangeWatchClass::NotWatchable
        );
        assert_eq!(
            classify_range_regions(
                BLOCK,
                4 * BLOCK,
                BLOCK,
                true,
                query_slice(&[
                    (BLOCK, 2 * BLOCK, RegionKind::UnmappedOrReserved),
                    (2 * BLOCK, 4 * BLOCK, RegionKind::NotWatchable),
                ])
            ),
            RangeWatchClass::NotWatchable
        );

        // Query failure is NotWatchable.
        assert_eq!(
            classify_range_regions(BLOCK, 2 * BLOCK, BLOCK, true, |_| None),
            RangeWatchClass::NotWatchable
        );
    }

    #[test]
    fn mapping_notifier_tracks_overlaps_boundaries_and_overflow() {
        let n = MappingNotifier::new();
        let s0 = n.seq();
        assert!(!n.changed_since(s0, 0x10000, 0x20000));

        // Disjoint and boundary-touching notifications do not trigger overlap.
        n.notify(0x00000, 0x10000);
        n.notify(0x20000, 0x10000);
        n.notify(0x10000, 0);
        assert!(!n.changed_since(s0, 0x10000, 0x20000));

        // Overlapping notification wakes `[0x10000, 0x20000)`.
        let s1 = n.seq();
        n.notify(0x18000, 0x10000);
        assert!(n.changed_since(s0, 0x10000, 0x20000));
        assert!(n.changed_since(s1, 0x10000, 0x20000));
        let s2 = n.seq();
        assert!(!n.changed_since(s2, 0x10000, 0x20000));

        // More than MAPPING_RING_CAP unrelated notifications overflow -> conservative true.
        for i in 0..=MAPPING_RING_CAP {
            n.notify(0x8000_0000 + i * 0x10000, 0x10000);
        }
        assert!(n.changed_since(s2, 0x10000, 0x20000));
    }

    #[test]
    fn shadow_watch_defers_unmapped_reprobes_on_notify_and_latches_not_watchable() {
        let notifier = MappingNotifier::new();
        let watch = ShadowWatch::new();
        assert_eq!(watch.state(), WATCH_UNKNOWN);
        assert!(!watch.is_not_watched());

        // 1. First probe on MEM_FREE / reserved-only defers instead of latching NOT_WATCHED.
        let seq0 = notifier.seq();
        assert_eq!(
            watch.record_probe(ProbeOutcome::DeferredUnmapped, seq0, 0x10_0000, 0x20_0000, 10, &notifier),
            DeferAction::NewlyDeferred
        );
        assert_eq!(watch.state(), WATCH_DEFERRED);
        assert!(!watch.is_not_watched());
        assert!(watch.is_still_deferred(0x10_0000, 0x20_0000, 10, 16, &notifier));
        assert!(watch.is_still_deferred(0x12_0000, 0x18_0000, 15, 16, &notifier));
        assert!(watch.skip_ask_ahead(0x10_0000, 0x20_0000, 15, 16, &notifier));

        // A subrange outside the deferred span is NOT suppressed.
        assert!(!watch.is_still_deferred(0x20_0000, 0x30_0000, 10, 16, &notifier));
        assert!(!watch.skip_ask_ahead(0x20_0000, 0x30_0000, 10, 16, &notifier));

        // An unrelated commit/remap keeps the span deferred.
        notifier.notify(0x90_0000, 0x10_0000);
        assert!(watch.is_still_deferred(0x10_0000, 0x20_0000, 15, 16, &notifier));

        // Periodic fallback re-probe when still unmapped and no overlapping
        // notification arrived returns StillDeferred (no redundant copy/bump).
        assert!(!watch.is_still_deferred(0x10_0000, 0x20_0000, 26, 16, &notifier));
        assert_eq!(
            watch.record_probe(ProbeOutcome::DeferredUnmapped, notifier.seq(), 0x10_0000, 0x20_0000, 26, &notifier),
            DeferAction::StillDeferred
        );
        assert!(watch.is_still_deferred(0x10_0000, 0x20_0000, 26, 16, &notifier));

        // 2. Overlapping commit/remap notification wakes it up for re-evaluation.
        notifier.notify(0x14_0000, 0x10000);
        assert!(!watch.is_still_deferred(0x10_0000, 0x20_0000, 27, 16, &notifier));
        assert!(!watch.skip_ask_ahead(0x10_0000, 0x20_0000, 27, 16, &notifier));

        // If still reserved-only after overlapping notification, it re-defers cleanly.
        let seq1 = notifier.seq();
        assert_eq!(
            watch.record_probe(ProbeOutcome::DeferredUnmapped, seq1, 0x10_0000, 0x20_0000, 27, &notifier),
            DeferAction::NewlyDeferred
        );
        assert_eq!(watch.state(), WATCH_DEFERRED);
        assert!(watch.is_still_deferred(0x10_0000, 0x20_0000, 27, 16, &notifier));

        // Periodic safety-net fallback wakes it up after `recheck_frames` even without notify.
        assert!(!watch.is_still_deferred(0x10_0000, 0x20_0000, 43, 16, &notifier));
        assert!(watch.is_still_deferred(0x10_0000, 0x20_0000, 43, 0, &notifier));

        // 3. Once mapped/committed and watchable, transitions Deferred -> Active.
        notifier.notify(0x10_0000, 0x10_0000);
        assert!(!watch.is_still_deferred(0x10_0000, 0x20_0000, 28, 16, &notifier));
        let seq2 = notifier.seq();
        assert_eq!(
            watch.record_probe(ProbeOutcome::Watched, seq2, 0x10_0000, 0x20_0000, 28, &notifier),
            DeferAction::NotDeferred
        );
        assert_eq!(watch.state(), WATCH_ACTIVE);
        assert!(!watch.is_not_watched());
        assert!(!watch.skip_ask_ahead(0x10_0000, 0x20_0000, 28, 16, &notifier));

        // 4. An already-active copy hitting an unmapped subrange never degrades to NOT_WATCHED.
        let seq3 = notifier.seq();
        assert_eq!(
            watch.record_probe(ProbeOutcome::DeferredUnmapped, seq3, 0x30_0000, 0x34_0000, 30, &notifier),
            DeferAction::NewlyDeferred
        );
        assert_eq!(watch.state(), WATCH_ACTIVE_WITH_DEFERRED);
        assert!(!watch.is_not_watched());
        assert!(watch.is_still_deferred(0x30_0000, 0x34_0000, 30, 16, &notifier));
        assert!(!watch.is_still_deferred(0x10_0000, 0x20_0000, 30, 16, &notifier));

        // Disjoint unmapped subrange replaces rather than merging across the mapped gap [0x34_0000..0x38_0000).
        assert_eq!(
            watch.record_probe(ProbeOutcome::DeferredUnmapped, seq3, 0x38_0000, 0x3c_0000, 30, &notifier),
            DeferAction::NewlyDeferred
        );
        assert!(!watch.is_still_deferred(0x34_0000, 0x38_0000, 30, 16, &notifier));
        assert!(watch.is_still_deferred(0x38_0000, 0x3c_0000, 30, 16, &notifier));

        // When the deferred subrange becomes watchable, state returns cleanly to WATCH_ACTIVE.
        notifier.notify(0x38_0000, 0x4_0000);
        assert!(!watch.is_still_deferred(0x38_0000, 0x3c_0000, 31, 16, &notifier));
        assert_eq!(
            watch.record_probe(ProbeOutcome::Watched, notifier.seq(), 0x38_0000, 0x3c_0000, 31, &notifier),
            DeferAction::NotDeferred
        );
        assert_eq!(watch.state(), WATCH_ACTIVE);

        // 5. Committed non-watchable memory (MEM_PRIVATE / MEM_IMAGE) latches NOT_WATCHED.
        let priv_watch = ShadowWatch::new();
        let s = notifier.seq();
        assert_eq!(
            priv_watch.record_probe(ProbeOutcome::DeferredUnmapped, s, 0x50_0000, 0x60_0000, 1, &notifier),
            DeferAction::NewlyDeferred
        );
        notifier.notify(0x50_0000, 0x10_0000);
        assert_eq!(
            priv_watch.record_probe(ProbeOutcome::NotWatchable, notifier.seq(), 0x50_0000, 0x60_0000, 2, &notifier),
            DeferAction::NotDeferred
        );
        assert_eq!(priv_watch.state(), WATCH_NOT_WATCHED);
        assert!(priv_watch.is_not_watched());
        assert!(priv_watch.skip_ask_ahead(0x50_0000, 0x60_0000, 2, 16, &notifier));

        // 6. Placed / in-place copies start permanently NOT_WATCHED and stay so.
        let placed = ShadowWatch::new_not_watched();
        assert!(placed.is_not_watched());
        assert_eq!(
            placed.record_probe(ProbeOutcome::DeferredUnmapped, MAPPING_EVENTS.seq(), 0x10_0000, 0x20_0000, 1, &MAPPING_EVENTS),
            DeferAction::NotDeferred
        );
        assert!(placed.is_not_watched());
    }

    #[test]
    fn watch_deferred_counter_tracks_deferred_probes() {
        let q = GuardReentry::new();
        q.record_watch_deferred(0);
        q.record_watch_deferred(2);
        q.record_watch_deferred(4);
        assert_eq!(q.stats().watch_deferred, 6);

        let before = stats().watch_deferred;
        record_watch_deferred(3);
        assert_eq!(stats().watch_deferred, before + 3);
    }
}
