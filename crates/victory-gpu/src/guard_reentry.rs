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
    /// Mixed / cross-reservation watch probes rescued by region splitting
    /// (subrange `GetWriteWatch` + view guards) instead of latching `NOT_WATCHED`.
    pub(crate) watch_split_rescued: u64,
    /// Watch probes treated as transient (remap in progress, `PAGE_GUARD`,
    /// partial unwatchable subrange, or active-copy subrange failure) without
    /// latching `NOT_WATCHED`.
    pub(crate) watch_transient: u64,
    /// Shadow copies that latched `WATCH_NOT_WATCHED` on stable non-watchable
    /// memory.
    pub(crate) watch_not_watched: u64,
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
    watch_split_rescued: AtomicU64,
    watch_transient: AtomicU64,
    watch_not_watched: AtomicU64,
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
            watch_split_rescued: AtomicU64::new(0),
            watch_transient: AtomicU64::new(0),
            watch_not_watched: AtomicU64::new(0),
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

    /// Records `count` mixed/cross-boundary probes rescued by per-region splitting.
    pub(crate) fn record_watch_split_rescued(&self, count: u64) {
        if count > 0 {
            self.watch_split_rescued.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Records `count` transient probes that retried without latching `NOT_WATCHED`.
    pub(crate) fn record_watch_transient(&self, count: u64) {
        if count > 0 {
            self.watch_transient.fetch_add(count, Ordering::Relaxed);
        }
    }

    /// Records `count` shadow copies that latched `WATCH_NOT_WATCHED`.
    pub(crate) fn record_watch_not_watched(&self, count: u64) {
        if count > 0 {
            self.watch_not_watched.fetch_add(count, Ordering::Relaxed);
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
            watch_split_rescued: self.watch_split_rescued.load(Ordering::Relaxed),
            watch_transient: self.watch_transient.load(Ordering::Relaxed),
            watch_not_watched: self.watch_not_watched.load(Ordering::Relaxed),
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

pub(crate) fn record_watch_split_rescued(count: u64) {
    REENTRY.record_watch_split_rescued(count);
}

pub(crate) fn record_watch_transient(count: u64) {
    REENTRY.record_watch_transient(count);
}

pub(crate) fn record_watch_not_watched(count: u64) {
    REENTRY.record_watch_not_watched(count);
}

// Win32 VirtualQuery constants kept OS-independent so MBI classification,
// region splitting, and diagnostic formatting run in host unit tests.
pub(crate) const VM_MEM_COMMIT: u32 = 0x1000;
pub(crate) const VM_MEM_RESERVE: u32 = 0x2000;
pub(crate) const VM_MEM_FREE: u32 = 0x10000;
pub(crate) const VM_MEM_PRIVATE: u32 = 0x20000;
pub(crate) const VM_MEM_MAPPED: u32 = 0x40000;
pub(crate) const VM_MEM_IMAGE: u32 = 0x1000000;

pub(crate) const VM_PAGE_NOACCESS: u32 = 0x01;
pub(crate) const VM_PAGE_READONLY: u32 = 0x02;
pub(crate) const VM_PAGE_READWRITE: u32 = 0x04;
pub(crate) const VM_PAGE_WRITECOPY: u32 = 0x08;
pub(crate) const VM_PAGE_EXECUTE: u32 = 0x10;
pub(crate) const VM_PAGE_EXECUTE_READ: u32 = 0x20;
pub(crate) const VM_PAGE_EXECUTE_READWRITE: u32 = 0x40;
pub(crate) const VM_PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
pub(crate) const VM_PAGE_GUARD: u32 = 0x100;

/// Snapshot of a single `VirtualQuery` (`MEMORY_BASIC_INFORMATION`) block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RegionInfo {
    pub(crate) base: usize,
    pub(crate) size: usize,
    pub(crate) state: u32,
    pub(crate) kind: u32,
    pub(crate) protect: u32,
    pub(crate) alloc_protect: u32,
}

/// Maximum `VirtualQuery` regions captured on the stack for release logging.
pub(crate) const MAX_LOG_REGIONS: usize = 16;

/// Stack-allocated, allocation-free capture of a watch probe's `VirtualQuery`
/// blocks and metadata, returned out of watch locks before formatting/logging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WatchProbeDetail {
    pub(crate) probe_start: usize,
    pub(crate) probe_end: usize,
    pub(crate) known_view: bool,
    pub(crate) gww_status: u32,
    pub(crate) gww_err: u32,
    pub(crate) remap_before: u64,
    pub(crate) remap_after: u64,
    pub(crate) remap_overlapped: bool,
    pub(crate) partial_watched: bool,
    pub(crate) split_rescued: bool,
    pub(crate) total_regions: u32,
    pub(crate) region_count: u8,
    pub(crate) regions: [RegionInfo; MAX_LOG_REGIONS],
}

impl WatchProbeDetail {
    pub(crate) fn push_region(&mut self, info: RegionInfo) {
        self.total_regions = self.total_regions.saturating_add(1);
        let idx = self.region_count as usize;
        if idx < MAX_LOG_REGIONS {
            self.regions[idx] = info;
            self.region_count = (idx + 1) as u8;
        }
    }
}

fn state_tag(state: u32) -> &'static str {
    match state {
        VM_MEM_COMMIT => "COMMIT",
        VM_MEM_RESERVE => "RESERVE",
        VM_MEM_FREE => "FREE",
        _ => "OTHER",
    }
}

fn kind_tag(kind: u32) -> &'static str {
    match kind {
        0 => "NONE",
        VM_MEM_PRIVATE => "PRIVATE",
        VM_MEM_MAPPED => "MAPPED",
        VM_MEM_IMAGE => "IMAGE",
        _ => "OTHER",
    }
}

fn protect_tag(protect: u32) -> &'static str {
    match protect & 0xff {
        0 => "0",
        VM_PAGE_NOACCESS => "NOACCESS",
        VM_PAGE_READONLY => "RO",
        VM_PAGE_READWRITE => "RW",
        VM_PAGE_WRITECOPY => "WC",
        VM_PAGE_EXECUTE => "X",
        VM_PAGE_EXECUTE_READ => "RX",
        VM_PAGE_EXECUTE_READWRITE => "RWX",
        VM_PAGE_EXECUTE_WRITECOPY => "WCX",
        _ => "OTHER",
    }
}

/// Formats captured `VirtualQuery` regions for release logging (call outside
/// `JOURNAL`, `GUARDS`, and `VIEWS`).
pub(crate) fn format_probe_regions(detail: &WatchProbeDetail) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    let shown = (detail.region_count as usize).min(MAX_LOG_REGIONS);
    for (i, r) in detail.regions[..shown].iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let guard_suffix = if (r.protect & VM_PAGE_GUARD) != 0 { "|GUARD" } else { "" };
        let _ = write!(
            out,
            "{:#x}+{:#x} state={:#x}({}) type={:#x}({}) prot={:#x}({}{}) alloc={:#x}({})",
            r.base,
            r.size,
            r.state,
            state_tag(r.state),
            r.kind,
            kind_tag(r.kind),
            r.protect,
            protect_tag(r.protect),
            guard_suffix,
            r.alloc_protect,
            protect_tag(r.alloc_protect),
        );
    }
    if (detail.total_regions as usize) > shown {
        let _ = write!(out, ", ...(+{} more)", detail.total_regions as usize - shown);
    }
    out
}

/// Coarse virtual-memory region classification for deciding whether a range
/// that failed whole-range `GetWriteWatch` can be write-watched per subregion,
/// view-guarded, deferred as unmapped/transient, or is permanently non-watchable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionKind {
    /// Mapped section view (`MEM_MAPPED`) with guardable RW, already-guarded RO,
    /// or `SEC_RESERVE` (`MEM_RESERVE`) state.
    MappedView,
    /// Committed `MEM_PRIVATE` with normal (non-`PAGE_NOACCESS`, non-`PAGE_GUARD`)
    /// protection: may belong to a `MEM_WRITE_WATCH` reservation (requires a
    /// subrange `GetWriteWatch` check when whole-range `GetWriteWatch` failed).
    PrivateCommitted,
    /// `MEM_FREE`, non-mapped `MEM_RESERVE`, or committed `MEM_PRIVATE` with
    /// `PAGE_NOACCESS` (unmapped/inaccessible; no CPU writes can land here).
    UnmappedOrReserved,
    /// Transient protection (`PAGE_GUARD` on any committed region, or
    /// `MEM_COMMIT | MEM_MAPPED | PAGE_NOACCESS`): defer/retry, never latch.
    Transient,
    /// Permanently non-watchable committed memory (`MEM_IMAGE`, `MEM_MAPPED`
    /// with `PAGE_WRITECOPY` or execute protections, unknown state/type).
    NotWatchable,
}

/// Classifies a single `VirtualQuery` region into [`RegionKind`].
pub(crate) fn classify_mbi_region(info: RegionInfo) -> RegionKind {
    match info.state {
        VM_MEM_FREE => RegionKind::UnmappedOrReserved,
        VM_MEM_RESERVE => {
            if info.kind == VM_MEM_MAPPED {
                RegionKind::MappedView
            } else {
                RegionKind::UnmappedOrReserved
            }
        }
        VM_MEM_COMMIT => {
            let guarded = (info.protect & VM_PAGE_GUARD) != 0;
            let base = info.protect & 0xff;
            if guarded {
                return RegionKind::Transient;
            }
            match info.kind {
                VM_MEM_MAPPED => {
                    if matches!(base, VM_PAGE_READWRITE | VM_PAGE_READONLY) {
                        RegionKind::MappedView
                    } else if base == VM_PAGE_NOACCESS {
                        RegionKind::Transient
                    } else {
                        RegionKind::NotWatchable
                    }
                }
                VM_MEM_PRIVATE => {
                    if base == VM_PAGE_NOACCESS {
                        RegionKind::UnmappedOrReserved
                    } else {
                        RegionKind::PrivateCommitted
                    }
                }
                _ => RegionKind::NotWatchable,
            }
        }
        _ => RegionKind::NotWatchable,
    }
}

/// Range-level classification returned by [`classify_range_regions`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RangeWatchClass {
    /// Contains a mapped view (`MEM_MAPPED`) -> use read-only view guards.
    View,
    /// Every queried region is `MEM_FREE` or non-mapped `MEM_RESERVE` -> not
    /// mapped/committed yet; defer and re-evaluate on commit/remap notifications.
    DeferredUnmapped,
    /// Transient protection (`PAGE_GUARD`, `MEM_MAPPED | PAGE_NOACCESS`) ->
    /// retry without latching `NOT_WATCHED`.
    Transient,
    /// Null/empty range, query failure, or committed non-view memory ->
    /// never guarded by `guard_into`.
    NotWatchable,
}

/// Pure range classifier shared by `watch::classify_view` and host unit tests.
///
/// Walks `[start, end)` region-by-region via `query(at) -> Option<(RegionKind, next_addr)>`.
/// - Rejects `[0, min_addr)` (null guard block) and empty ranges.
/// - Returns `View` as soon as a `MappedView` region is seen.
/// - Returns `Transient` on a `Transient` region.
/// - Returns `NotWatchable` on `PrivateCommitted`, `NotWatchable`, or query error.
/// - Returns `DeferredUnmapped` when the entire range (or the first region when
///   `holes == false`) is `UnmappedOrReserved`.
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
            RegionKind::Transient => return RangeWatchClass::Transient,
            RegionKind::PrivateCommitted | RegionKind::NotWatchable => {
                return RangeWatchClass::NotWatchable;
            }
            RegionKind::UnmappedOrReserved => {
                if !holes || next <= at || next >= end {
                    return RangeWatchClass::DeferredUnmapped;
                }
                at = next;
            }
        }
    }
}

/// Result of walking `[start, end)` region-by-region after whole-range
/// `GetWriteWatch` fails (or on a mixed view/private range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SplitWatchOutcome {
    /// Every active committed region in `[start, end)` was watched via subrange
    /// `GetWriteWatch` and/or `MEM_MAPPED` view guards (any remaining regions
    /// were unmapped/reserved holes). `split_rescued` is true when at least one
    /// `MEM_PRIVATE` subregion succeeded under subrange `GetWriteWatch`.
    Watched { split_rescued: bool },
    /// Every region in `[start, end)` was `MEM_FREE`, non-mapped `MEM_RESERVE`,
    /// or inaccessible `PAGE_NOACCESS`; defer until mapped/committed.
    DeferredUnmapped,
    /// Transient condition (overlapping `xmem` remap in progress / changed,
    /// `PAGE_GUARD`, or transient `MEM_MAPPED | PAGE_NOACCESS`). Do not latch
    /// `NOT_WATCHED` and do not suppress this refresh; retry next time.
    Transient,
    /// Stable, genuinely non-watchable committed memory (or null/empty range,
    /// or stable query failure). `partial_watched` is true when at least one
    /// other subregion of `[start, end)` WAS watchable.
    NotWatchable { partial_watched: bool },
}

/// Pure region-splitting watch fallback shared by `watch::watch_regions_split`
/// and host unit tests.
///
/// Walks `[start, end)` across `VirtualQuery` boundaries so cross-reservation
/// `MEM_WRITE_WATCH` ranges, partly-mapped `[MEM_WRITE_WATCH + MEM_FREE/MEM_RESERVE]`
/// ranges, and mixed `[MEM_WRITE_WATCH + MEM_MAPPED]` ranges stay watched instead
/// of latching `NOT_WATCHED`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_split_watch(
    start: usize,
    end: usize,
    min_addr: usize,
    remap_active_or_changed: impl Fn() -> bool,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
    mut try_write_watch: impl FnMut(usize, usize) -> bool,
    mut guard_mapped: impl FnMut(usize, usize) -> bool,
    mut detail: Option<&mut WatchProbeDetail>,
) -> SplitWatchOutcome {
    if start < min_addr || start >= end {
        return SplitWatchOutcome::NotWatchable { partial_watched: false };
    }
    let mut any_private_watched = false;
    let mut any_mapped_watched = false;
    let mut any_unmapped = false;
    let mut any_transient = false;
    let mut any_not_watchable = false;
    let mut saw_query_failure = false;

    let mut at = start;
    while at < end {
        let Some(info) = query(at) else {
            saw_query_failure = true;
            break;
        };
        if info.size == 0 {
            saw_query_failure = true;
            break;
        }
        let region_end = info.base.saturating_add(info.size);
        if region_end <= at {
            saw_query_failure = true;
            break;
        }
        let sub_end = region_end.min(end);
        if let Some(d) = detail.as_deref_mut() {
            d.push_region(info);
        }
        match classify_mbi_region(info) {
            RegionKind::PrivateCommitted => {
                if try_write_watch(at, sub_end) {
                    any_private_watched = true;
                } else {
                    any_not_watchable = true;
                }
            }
            RegionKind::MappedView => {
                if guard_mapped(at, sub_end) {
                    any_mapped_watched = true;
                } else {
                    any_transient = true;
                }
            }
            RegionKind::UnmappedOrReserved => {
                if info.state == VM_MEM_COMMIT && info.kind == VM_MEM_PRIVATE {
                    // Committed `MEM_PRIVATE | PAGE_NOACCESS` inside a
                    // `MEM_WRITE_WATCH` reservation still succeeds under
                    // `GetWriteWatch`; otherwise it is inaccessible like a hole.
                    if try_write_watch(at, sub_end) {
                        any_private_watched = true;
                    } else {
                        any_unmapped = true;
                    }
                } else {
                    any_unmapped = true;
                }
            }
            RegionKind::Transient => {
                any_transient = true;
            }
            RegionKind::NotWatchable => {
                any_not_watchable = true;
            }
        }
        at = sub_end;
    }

    let any_watched = any_private_watched || any_mapped_watched;
    let has_problem = any_not_watchable || any_transient || saw_query_failure;
    let remap_raced = has_problem && remap_active_or_changed();
    if let Some(d) = detail {
        d.remap_overlapped = remap_raced;
        d.partial_watched = any_watched && (any_not_watchable || saw_query_failure);
        d.split_rescued = !has_problem && !remap_raced && any_private_watched;
    }
    if remap_raced || any_transient {
        SplitWatchOutcome::Transient
    } else if any_not_watchable || saw_query_failure {
        SplitWatchOutcome::NotWatchable { partial_watched: any_watched }
    } else if any_watched {
        SplitWatchOutcome::Watched { split_rescued: any_private_watched }
    } else if any_unmapped {
        SplitWatchOutcome::DeferredUnmapped
    } else {
        SplitWatchOutcome::NotWatchable { partial_watched: false }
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

pub(crate) fn watch_state_name(state: u8) -> &'static str {
    match state {
        WATCH_UNKNOWN => "unknown",
        WATCH_ACTIVE => "active",
        WATCH_NOT_WATCHED => "not_watched",
        WATCH_DEFERRED => "deferred",
        WATCH_ACTIVE_WITH_DEFERRED => "active_with_deferred",
        _ => "invalid",
    }
}

/// Outcome of a watch probe (`watch::writes_into`) for a shadow buffer range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeOutcome {
    /// Watchable via kernel `GetWriteWatch` and/or view guards.
    Watched,
    /// Every queried region was `MEM_FREE`, non-mapped `MEM_RESERVE`, or
    /// inaccessible `PAGE_NOACCESS`; defer until mapped/committed rather than
    /// latching `NOT_WATCHED`.
    DeferredUnmapped,
    /// Transient condition (concurrent `xmem` remap, `PAGE_GUARD`, transient
    /// protection, or partially-watchable mixed range). Never latches
    /// `WATCH_NOT_WATCHED`; caller copies this refresh and re-probes next time.
    Transient,
    /// Permanently non-watchable committed memory (`MEM_PRIVATE` without
    /// write-watch, `MEM_IMAGE`, `MEM_MAPPED` with `PAGE_WRITECOPY`/execute,
    /// null/empty).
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
#[allow(clippy::enum_variant_names)] // the names read as the outcome: not, newly, still deferred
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
/// Ensures only memory that can never be watched latches `WATCH_NOT_WATCHED`:
/// transient unmapped/reserved ranges defer until mapped, transient remap or
/// protection states retry without latching, and an already-`WATCH_ACTIVE` copy
/// never degrades to `WATCH_NOT_WATCHED` on a subrange failure.
pub(crate) struct ShadowWatch {
    state: AtomicU8,
    logged_unwatched: AtomicBool,
    logged_event: AtomicBool,
    deferred: Mutex<Option<DeferredSpan>>,
}

impl ShadowWatch {
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicU8::new(WATCH_UNKNOWN),
            logged_unwatched: AtomicBool::new(false),
            logged_event: AtomicBool::new(false),
            deferred: Mutex::new(None),
        }
    }

    pub(crate) const fn new_not_watched() -> Self {
        Self {
            state: AtomicU8::new(WATCH_NOT_WATCHED),
            logged_unwatched: AtomicBool::new(false),
            logged_event: AtomicBool::new(false),
            deferred: Mutex::new(None),
        }
    }

    #[inline]
    pub(crate) fn is_not_watched(&self) -> bool {
        self.state.load(Ordering::Relaxed) == WATCH_NOT_WATCHED
    }

    #[inline]
    pub(crate) fn state(&self) -> u8 {
        self.state.load(Ordering::Relaxed)
    }

    /// Claims the one-shot per-copy log token for becoming `NOT_WATCHED`.
    #[inline]
    pub(crate) fn take_first_unwatched_log(&self) -> bool {
        !self.logged_unwatched.swap(true, Ordering::Relaxed)
    }

    /// Claims the one-shot per-copy log token for transient/split-rescued events.
    #[inline]
    pub(crate) fn take_first_event_log(&self) -> bool {
        !self.logged_event.swap(true, Ordering::Relaxed)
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
            ProbeOutcome::Transient => {
                let st = self.state.load(Ordering::Relaxed);
                if st == WATCH_DEFERRED || st == WATCH_ACTIVE_WITH_DEFERRED {
                    let mut guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                    let cur = self.state.load(Ordering::Relaxed);
                    match cur {
                        WATCH_DEFERRED => {
                            if guard.is_none_or(|d| from < d.to && d.from < to) {
                                *guard = None;
                                self.state.store(WATCH_UNKNOWN, Ordering::Release);
                            }
                        }
                        WATCH_ACTIVE_WITH_DEFERRED => {
                            if guard.is_none_or(|d| from < d.to && d.from < to) {
                                *guard = None;
                                self.state.store(WATCH_ACTIVE, Ordering::Release);
                            }
                        }
                        _ => {}
                    }
                }
                DeferAction::NotDeferred
            }
            ProbeOutcome::NotWatchable => {
                let mut guard = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
                let cur = self.state.load(Ordering::Relaxed);
                match cur {
                    // Never degrade an already-active copy to permanent
                    // `WATCH_NOT_WATCHED` on a subrange failure: clear any
                    // overlapping deferred span so it rechecks cleanly while
                    // keeping the rest of the copy watched.
                    WATCH_ACTIVE => {}
                    WATCH_ACTIVE_WITH_DEFERRED => {
                        if guard.is_none_or(|d| from < d.to && d.from < to) {
                            *guard = None;
                            self.state.store(WATCH_ACTIVE, Ordering::Release);
                        }
                    }
                    WATCH_NOT_WATCHED => {}
                    _ => {
                        *guard = None;
                        self.state.store(WATCH_NOT_WATCHED, Ordering::Release);
                    }
                }
                DeferAction::NotDeferred
            }
        }
    }
}

/// Maximum total busy bytes compared directly against a shadow copy's CPU side
/// or snapshot in `Shadow::merge_under_writes` / `Shadow::stale_under_writes`
/// when a copy is genuinely unwatched (or hit a transient probe failure).
/// Spans larger than this settle conservatively.
pub(crate) const UNWATCHED_MERGE_MAX_BYTES: usize = 4 << 20;

/// Sorts and merges overlapping or touching `[a, e)` intervals in place,
/// dropping empty intervals, and returns the total covered bytes.
pub(crate) fn coalesce_ranges(ranges: &mut Vec<(usize, usize)>) -> usize {
    ranges.retain(|&(a, e)| a < e);
    if ranges.is_empty() {
        return 0;
    }
    ranges.sort_unstable();
    let mut write = 0usize;
    let mut total = 0usize;
    for read in 1..ranges.len() {
        let (a, e) = ranges[read];
        if a <= ranges[write].1 {
            ranges[write].1 = ranges[write].1.max(e);
        } else {
            total = total.saturating_add(ranges[write].1 - ranges[write].0);
            write += 1;
            ranges[write] = (a, e);
        }
    }
    total = total.saturating_add(ranges[write].1 - ranges[write].0);
    ranges.truncate(write + 1);
    total
}

/// Outcome of bounded direct-compare merging on an unwatched (or transiently
/// unwatchable) shadow copy's busy ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnwatchedMergeOutcome {
    /// No bytes differed in title memory: nothing written in flight, no settle.
    Clean,
    /// Changed bytes were merged directly into the copy without settling.
    Merged { pages: u64, runs: u64, bytes: u64 },
    /// Total busy bytes exceeded `max_bytes`: caller must settle (`MERGE_WHY[0/1]`).
    SettleOverBudget,
    /// Changed runs exceeded `runs_left`: caller must settle (`MERGE_WHY[2]`).
    SettleOverRuns,
    /// Shared copy has no snapshot to compare against: caller must settle (`MERGE_WHY[3]`).
    SettleNoSnapshot,
}

/// Pure changed-byte run finder (matches `shadow::changed_runs` + `joined_over`),
/// kept OS-independent so bounded unwatched merging runs in host unit tests.
#[cfg(test)]
pub(crate) fn diff_runs_joined(a: &[u8], b: &[u8], gap: usize) -> Vec<(usize, usize)> {
    debug_assert_eq!(a.len(), b.len());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0usize;
    let n = a.len();
    while i < n {
        while i < n && a[i] == b[i] {
            i += 1;
        }
        let start = i;
        while i < n && a[i] != b[i] {
            i += 1;
        }
        if i > start {
            match runs.last_mut() {
                Some(last) if gap > 0 && start - (last.0 + last.1) <= gap => {
                    last.1 = i - last.0;
                }
                _ => runs.push((start, i - start)),
            }
        }
    }
    runs
}

/// Pure bounded page-compare-and-merge helper for unwatched copies.
///
/// Coalesces `busy`, enforces `max_bytes`, and invokes
/// `visit_page(lo, scratch_slice, runs_left)` for each page slice so the caller
/// can hold its reference lock across both the title read and the diff/merge.
/// `visit_page` returns `Ok((read_ok, runs_added, bytes_added))` on success, or
/// `Err(UnwatchedMergeOutcome::SettleOverRuns | SettleNoSnapshot)` on settle.
pub(crate) fn merge_unwatched_plan(
    busy: &mut Vec<(usize, usize)>,
    page_size: usize,
    max_bytes: usize,
    runs_left: &mut usize,
    scratch: &mut [u8],
    mut visit_page: impl FnMut(usize, &mut [u8], &mut usize) -> Result<(bool, u64, u64), UnwatchedMergeOutcome>,
) -> UnwatchedMergeOutcome {
    let total = coalesce_ranges(busy);
    if total == 0 {
        return UnwatchedMergeOutcome::Clean;
    }
    if total > max_bytes {
        return UnwatchedMergeOutcome::SettleOverBudget;
    }
    let (mut pages, mut runs, mut bytes) = (0u64, 0u64, 0u64);
    for &(a, e) in busy.iter() {
        for page in a / page_size..e.div_ceil(page_size) {
            let lo = (page * page_size).max(a);
            let hi = ((page + 1) * page_size).min(e);
            if lo >= hi {
                continue;
            }
            let slice = &mut scratch[..hi - lo];
            match visit_page(lo, slice, runs_left) {
                Ok((read_ok, r, b)) => {
                    if read_ok {
                        pages += 1;
                    }
                    runs += r;
                    bytes += b;
                }
                Err(settle) => return settle,
            }
        }
    }
    if runs == 0 {
        UnwatchedMergeOutcome::Clean
    } else {
        UnwatchedMergeOutcome::Merged { pages, runs, bytes }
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
        q.record_watch_split_rescued(3);
        q.record_watch_transient(5);
        q.record_watch_not_watched(1);
        let s = q.stats();
        assert_eq!(s.watch_deferred, 6);
        assert_eq!(s.watch_split_rescued, 3);
        assert_eq!(s.watch_transient, 5);
        assert_eq!(s.watch_not_watched, 1);

        let before = stats();
        record_watch_deferred(3);
        record_watch_split_rescued(2);
        record_watch_transient(4);
        record_watch_not_watched(1);
        let after = stats();
        assert_eq!(after.watch_deferred, before.watch_deferred + 3);
        assert_eq!(after.watch_split_rescued, before.watch_split_rescued + 2);
        assert_eq!(after.watch_transient, before.watch_transient + 4);
        assert_eq!(after.watch_not_watched, before.watch_not_watched + 1);
        assert_eq!(watch_state_name(WATCH_UNKNOWN), "unknown");
        assert_eq!(watch_state_name(WATCH_ACTIVE), "active");
        assert_eq!(watch_state_name(WATCH_NOT_WATCHED), "not_watched");
        assert_eq!(watch_state_name(WATCH_DEFERRED), "deferred");
        assert_eq!(watch_state_name(WATCH_ACTIVE_WITH_DEFERRED), "active_with_deferred");
        assert_eq!(watch_state_name(99), "invalid");
    }

    #[test]
    fn classify_mbi_region_handles_all_states_types_and_protections() {
        let mk = |state, kind, protect| RegionInfo {
            base: 0x10_0000,
            size: 0x10_0000,
            state,
            kind,
            protect,
            alloc_protect: protect,
        };
        // Free and non-mapped reserve defer as unmapped.
        assert_eq!(classify_mbi_region(mk(VM_MEM_FREE, 0, VM_PAGE_NOACCESS)), RegionKind::UnmappedOrReserved);
        assert_eq!(classify_mbi_region(mk(VM_MEM_RESERVE, VM_MEM_PRIVATE, VM_PAGE_NOACCESS)), RegionKind::UnmappedOrReserved);
        // SEC_RESERVE mapped view is a MappedView.
        assert_eq!(classify_mbi_region(mk(VM_MEM_RESERVE, VM_MEM_MAPPED, VM_PAGE_READWRITE)), RegionKind::MappedView);
        // Committed MEM_MAPPED: RW and RO (including our own guard!) are MappedView.
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_READWRITE)), RegionKind::MappedView);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_READONLY)), RegionKind::MappedView);
        // Committed MEM_MAPPED transient states defer/retry rather than latching.
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_NOACCESS)), RegionKind::Transient);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_READWRITE | VM_PAGE_GUARD)), RegionKind::Transient);
        // Committed MEM_MAPPED non-guardable protections stay NotWatchable.
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_WRITECOPY)), RegionKind::NotWatchable);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_MAPPED, VM_PAGE_EXECUTE_READWRITE)), RegionKind::NotWatchable);
        // Committed MEM_PRIVATE: RW/RO/WC need subrange GetWriteWatch check; NOACCESS is hole; GUARD is transient.
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_PRIVATE, VM_PAGE_READWRITE)), RegionKind::PrivateCommitted);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_PRIVATE, VM_PAGE_READONLY)), RegionKind::PrivateCommitted);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_PRIVATE, VM_PAGE_WRITECOPY)), RegionKind::PrivateCommitted);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_PRIVATE, VM_PAGE_NOACCESS)), RegionKind::UnmappedOrReserved);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_PRIVATE, VM_PAGE_READWRITE | VM_PAGE_GUARD)), RegionKind::Transient);
        // Committed MEM_IMAGE is permanently NotWatchable.
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_IMAGE, VM_PAGE_READONLY)), RegionKind::NotWatchable);
        assert_eq!(classify_mbi_region(mk(VM_MEM_COMMIT, VM_MEM_IMAGE, VM_PAGE_READWRITE)), RegionKind::NotWatchable);
    }

    #[test]
    fn run_split_watch_rescues_cross_reservation_and_partly_mapped_ranges() {
        const BLOCK: usize = 64 << 10;
        const MIB2: usize = 2 << 20;
        const BASE: usize = 0xb_0000_0000;

        let mk_query = |regions: Vec<RegionInfo>| {
            move |at: usize| {
                regions
                    .iter()
                    .copied()
                    .find(|r| r.base <= at && at < r.base + r.size)
            }
        };

        // 1. Exact 0xb00000000+0x400000 pattern: leading 2 MiB MEM_FREE / MEM_RESERVE
        //    + trailing 2 MiB MEM_PRIVATE | MEM_WRITE_WATCH (2 MiB aligned pool).
        //    Previously GetWriteWatch failed across 0xb00200000 and classify_view
        //    returned NotWatchable; now split-watch rescues it!
        let regions = vec![
            RegionInfo { base: BASE, size: MIB2, state: VM_MEM_FREE, kind: 0, protect: VM_PAGE_NOACCESS, alloc_protect: 0 },
            RegionInfo { base: BASE + MIB2, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
        ];
        let mut gww_calls = Vec::new();
        let mut detail = WatchProbeDetail::default();
        let out = run_split_watch(
            BASE,
            BASE + 2 * MIB2,
            BLOCK,
            || false,
            mk_query(regions),
            |a, b| {
                gww_calls.push((a, b));
                true
            },
            |_, _| panic!("no mapped view expected"),
            Some(&mut detail),
        );
        assert_eq!(out, SplitWatchOutcome::Watched { split_rescued: true });
        assert_eq!(gww_calls, vec![(BASE + MIB2, BASE + 2 * MIB2)]);
        assert!(detail.split_rescued);
        assert_eq!(detail.total_regions, 2);
        let fmt = format_probe_regions(&detail);
        assert!(fmt.contains("FREE") && fmt.contains("PRIVATE") && fmt.contains("RW"), "{fmt}");

        // 2. Two adjacent MEM_WRITE_WATCH reservations inside one 4 MiB loose window.
        let two_res = vec![
            RegionInfo { base: BASE, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
            RegionInfo { base: BASE + MIB2, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
        ];
        let mut calls = Vec::new();
        let out = run_split_watch(
            BASE,
            BASE + 2 * MIB2,
            BLOCK,
            || false,
            mk_query(two_res),
            |a, b| {
                calls.push((a, b));
                true
            },
            |_, _| panic!("no mapped view expected"),
            None,
        );
        assert_eq!(out, SplitWatchOutcome::Watched { split_rescued: true });
        assert_eq!(calls, vec![(BASE, BASE + MIB2), (BASE + MIB2, BASE + 2 * MIB2)]);

        // 3. Mixed MEM_MAPPED (including RO from our own guard!) + MEM_PRIVATE | MEM_WRITE_WATCH.
        let mixed = vec![
            RegionInfo { base: BASE, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_MAPPED, protect: VM_PAGE_READONLY, alloc_protect: VM_PAGE_READWRITE },
            RegionInfo { base: BASE + MIB2, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
        ];
        let mut guarded_calls = Vec::new();
        let mut gww_calls = Vec::new();
        let out = run_split_watch(
            BASE,
            BASE + 2 * MIB2,
            BLOCK,
            || false,
            mk_query(mixed),
            |a, b| {
                gww_calls.push((a, b));
                true
            },
            |a, b| {
                guarded_calls.push((a, b));
                true
            },
            None,
        );
        assert_eq!(out, SplitWatchOutcome::Watched { split_rescued: true });
        assert_eq!(guarded_calls, vec![(BASE, BASE + MIB2)]);
        assert_eq!(gww_calls, vec![(BASE + MIB2, BASE + 2 * MIB2)]);

        // 4. Trailing MEM_RESERVE hole after MEM_PRIVATE | MEM_WRITE_WATCH.
        let trailing_hole = vec![
            RegionInfo { base: BASE, size: MIB2, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
            RegionInfo { base: BASE + MIB2, size: MIB2, state: VM_MEM_RESERVE, kind: VM_MEM_PRIVATE, protect: VM_PAGE_NOACCESS, alloc_protect: VM_PAGE_NOACCESS },
        ];
        let out = run_split_watch(
            BASE,
            BASE + 2 * MIB2,
            BLOCK,
            || false,
            mk_query(trailing_hole),
            |_, _| true,
            |_, _| false,
            None,
        );
        assert_eq!(out, SplitWatchOutcome::Watched { split_rescued: true });
    }

    #[test]
    fn run_split_watch_defers_transients_and_remaps_and_isolates_real_not_watchable() {
        const BLOCK: usize = 64 << 10;
        const BASE: usize = 0x7_1000_0000;
        let mk_query = |regions: Vec<RegionInfo>| {
            move |at: usize| {
                regions
                    .iter()
                    .copied()
                    .find(|r| r.base <= at && at < r.base + r.size)
            }
        };

        // 1. Overlapping xmem remap in progress turns a failing query into Transient (never latches).
        let mut detail = WatchProbeDetail::default();
        assert_eq!(
            run_split_watch(BASE, BASE + 2 * BLOCK, BLOCK, || true, |_| None, |_, _| false, |_, _| false, Some(&mut detail)),
            SplitWatchOutcome::Transient
        );
        assert!(detail.remap_overlapped);

        // 2. PAGE_GUARD or MEM_MAPPED | PAGE_NOACCESS -> Transient.
        let guard_page = vec![RegionInfo {
            base: BASE,
            size: BLOCK,
            state: VM_MEM_COMMIT,
            kind: VM_MEM_MAPPED,
            protect: VM_PAGE_READWRITE | VM_PAGE_GUARD,
            alloc_protect: VM_PAGE_READWRITE,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + BLOCK, BLOCK, || false, mk_query(guard_page), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::Transient
        );
        let mapped_noaccess = vec![RegionInfo {
            base: BASE,
            size: BLOCK,
            state: VM_MEM_COMMIT,
            kind: VM_MEM_MAPPED,
            protect: VM_PAGE_NOACCESS,
            alloc_protect: VM_PAGE_READWRITE,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + BLOCK, BLOCK, || false, mk_query(mapped_noaccess), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::Transient
        );

        // 3. Pure MEM_FREE / MEM_RESERVE -> DeferredUnmapped.
        let unmapped = vec![RegionInfo {
            base: BASE,
            size: 2 * BLOCK,
            state: VM_MEM_RESERVE,
            kind: VM_MEM_PRIVATE,
            protect: VM_PAGE_NOACCESS,
            alloc_protect: VM_PAGE_NOACCESS,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + 2 * BLOCK, BLOCK, || false, mk_query(unmapped), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::DeferredUnmapped
        );

        // 4. Genuine non-write-watch MEM_PRIVATE (subrange GetWriteWatch fails) -> NotWatchable { partial_watched: false }.
        let plain_priv = vec![RegionInfo {
            base: BASE,
            size: BLOCK,
            state: VM_MEM_COMMIT,
            kind: VM_MEM_PRIVATE,
            protect: VM_PAGE_READWRITE,
            alloc_protect: VM_PAGE_READWRITE,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + BLOCK, BLOCK, || false, mk_query(plain_priv), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::NotWatchable { partial_watched: false }
        );

        // 5. Mixed plain MEM_PRIVATE (fails GWW) + write-watched MEM_PRIVATE (succeeds GWW) -> partial_watched: true.
        let mixed_priv = vec![
            RegionInfo { base: BASE, size: BLOCK, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
            RegionInfo { base: BASE + BLOCK, size: BLOCK, state: VM_MEM_COMMIT, kind: VM_MEM_PRIVATE, protect: VM_PAGE_READWRITE, alloc_protect: VM_PAGE_READWRITE },
        ];
        let mut detail = WatchProbeDetail::default();
        assert_eq!(
            run_split_watch(
                BASE,
                BASE + 2 * BLOCK,
                BLOCK,
                || false,
                mk_query(mixed_priv),
                |a, _| a >= BASE + BLOCK,
                |_, _| false,
                Some(&mut detail),
            ),
            SplitWatchOutcome::NotWatchable { partial_watched: true }
        );
        assert!(detail.partial_watched);

        // 6. Genuine MEM_IMAGE and MEM_MAPPED | PAGE_WRITECOPY -> NotWatchable { partial_watched: false }.
        let img = vec![RegionInfo {
            base: BASE,
            size: BLOCK,
            state: VM_MEM_COMMIT,
            kind: VM_MEM_IMAGE,
            protect: VM_PAGE_READWRITE,
            alloc_protect: VM_PAGE_WRITECOPY,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + BLOCK, BLOCK, || false, mk_query(img), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::NotWatchable { partial_watched: false }
        );
        let wc_mapped = vec![RegionInfo {
            base: BASE,
            size: BLOCK,
            state: VM_MEM_COMMIT,
            kind: VM_MEM_MAPPED,
            protect: VM_PAGE_WRITECOPY,
            alloc_protect: VM_PAGE_WRITECOPY,
        }];
        assert_eq!(
            run_split_watch(BASE, BASE + BLOCK, BLOCK, || false, mk_query(wc_mapped), |_, _| false, |_, _| false, None),
            SplitWatchOutcome::NotWatchable { partial_watched: false }
        );
    }

    #[test]
    fn shadow_watch_transient_and_active_copy_never_degrade_to_not_watched() {
        let notifier = MappingNotifier::new();

        // Transient probe from UNKNOWN or DEFERRED never latches NOT_WATCHED,
        // and clears an overlapping DEFERRED span so the next refresh re-probes.
        let w = ShadowWatch::new();
        let s0 = notifier.seq();
        assert_eq!(
            w.record_probe(ProbeOutcome::DeferredUnmapped, s0, 0x10_0000, 0x20_0000, 1, &notifier),
            DeferAction::NewlyDeferred
        );
        assert_eq!(w.state(), WATCH_DEFERRED);
        w.record_probe(ProbeOutcome::Transient, notifier.seq(), 0x10_0000, 0x20_0000, 2, &notifier);
        assert_eq!(w.state(), WATCH_UNKNOWN);
        assert!(!w.is_not_watched());
        assert!(!w.is_still_deferred(0x10_0000, 0x20_0000, 2, 16, &notifier));

        // Already-ACTIVE copy hitting NotWatchable on a subrange stays ACTIVE.
        w.record_probe(ProbeOutcome::Watched, notifier.seq(), 0x20_0000, 0x30_0000, 3, &notifier);
        assert_eq!(w.state(), WATCH_ACTIVE);
        w.record_probe(ProbeOutcome::NotWatchable, notifier.seq(), 0x10_0000, 0x20_0000, 4, &notifier);
        assert_eq!(w.state(), WATCH_ACTIVE);
        assert!(!w.is_not_watched());

        // WATCH_ACTIVE_WITH_DEFERRED hitting NotWatchable clears deferred and returns to WATCH_ACTIVE.
        w.record_probe(ProbeOutcome::DeferredUnmapped, notifier.seq(), 0x10_0000, 0x20_0000, 5, &notifier);
        assert_eq!(w.state(), WATCH_ACTIVE_WITH_DEFERRED);
        w.record_probe(ProbeOutcome::NotWatchable, notifier.seq(), 0x10_0000, 0x20_0000, 6, &notifier);
        assert_eq!(w.state(), WATCH_ACTIVE);
        assert!(!w.is_not_watched());

        // One-shot logging tokens fire exactly once per copy.
        assert!(w.take_first_unwatched_log());
        assert!(!w.take_first_unwatched_log());
        assert!(w.take_first_event_log());
        assert!(!w.take_first_event_log());
    }

    #[test]
    fn coalesce_ranges_and_bounded_unwatched_merge_avoid_spurious_settles() {
        const PAGE: usize = 64 << 10;
        // 1. Overlapping / unsorted / empty ranges coalesce cleanly.
        let mut r = vec![(0x3000, 0x4000), (0x1000, 0x2500), (0x2000, 0x3000), (0x5000, 0x5000)];
        assert_eq!(coalesce_ranges(&mut r), 0x3000);
        assert_eq!(r, vec![(0x1000, 0x4000)]);

        // 2. Unchanged unwatched memory -> Clean (0 settles, 0 runs).
        let base = 0x10_0000usize;
        let mut title_mem = vec![0x42u8; 2 * PAGE];
        let mut copy_mem = title_mem.clone();
        let mut scratch = vec![0u8; PAGE];
        let mut busy = vec![(base + 0x1000, base + 0x9000), (base + 0x2000, base + 0x8000)];
        let mut runs_left = 16usize;
        let out = merge_unwatched_plan(
            &mut busy,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut runs_left,
            &mut scratch,
            |lo, slice, rl| {
                let off = lo - base;
                slice.copy_from_slice(&title_mem[off..off + slice.len()]);
                let held = &mut copy_mem[off..off + slice.len()];
                let runs = diff_runs_joined(slice, held, 0);
                if runs.len() > *rl {
                    return Err(UnwatchedMergeOutcome::SettleOverRuns);
                }
                *rl -= runs.len();
                let mut bytes = 0u64;
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&slice[r..r + m]);
                    bytes += m as u64;
                }
                Ok((true, runs.len() as u64, bytes))
            },
        );
        assert_eq!(out, UnwatchedMergeOutcome::Clean);
        assert_eq!(runs_left, 16);

        // 3. Small CPU writes in flight merge cleanly without settling, leaving
        //    shader-written bytes outside those offsets untouched.
        title_mem[0x1200] = 0xAA;
        title_mem[0x1201] = 0xBB;
        title_mem[0x4000] = 0xCC;
        copy_mem[0x1300] = 0x99; // untouched byte outside [0x1200..0x1202) and 0x4000
        let mut busy = vec![(base + 0x1000, base + 0x1210), (base + 0x3f00, base + 0x4100)];
        let out = merge_unwatched_plan(
            &mut busy,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut runs_left,
            &mut scratch,
            |lo, slice, rl| {
                let off = lo - base;
                slice.copy_from_slice(&title_mem[off..off + slice.len()]);
                let held = &mut copy_mem[off..off + slice.len()];
                let runs = diff_runs_joined(slice, held, 0);
                if runs.len() > *rl {
                    return Err(UnwatchedMergeOutcome::SettleOverRuns);
                }
                *rl -= runs.len();
                let mut bytes = 0u64;
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&slice[r..r + m]);
                    bytes += m as u64;
                }
                Ok((true, runs.len() as u64, bytes))
            },
        );
        assert_eq!(out, UnwatchedMergeOutcome::Merged { pages: 2, runs: 2, bytes: 3 });
        assert_eq!(runs_left, 14);
        assert_eq!(&copy_mem[0x1200..0x1202], &[0xAA, 0xBB]);
        assert_eq!(copy_mem[0x4000], 0xCC);
        assert_eq!(copy_mem[0x1300], 0x99);

        // 4. Exceeding runs_left settles with SettleOverRuns.
        title_mem[0x1000] ^= 1;
        title_mem[0x1002] ^= 1;
        title_mem[0x1004] ^= 1;
        let mut busy = vec![(base + 0x1000, base + 0x1010)];
        let mut tiny_runs = 2usize;
        let out = merge_unwatched_plan(
            &mut busy,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut tiny_runs,
            &mut scratch,
            |lo, slice, rl| {
                let off = lo - base;
                slice.copy_from_slice(&title_mem[off..off + slice.len()]);
                let held = &mut copy_mem[off..off + slice.len()];
                let runs = diff_runs_joined(slice, held, 0);
                if runs.len() > *rl {
                    return Err(UnwatchedMergeOutcome::SettleOverRuns);
                }
                Ok((true, 0, 0))
            },
        );
        assert_eq!(out, UnwatchedMergeOutcome::SettleOverRuns);

        // 5. Busy span larger than max_bytes settles immediately with SettleOverBudget.
        let mut huge = vec![(base, base + UNWATCHED_MERGE_MAX_BYTES + PAGE)];
        let out = merge_unwatched_plan(
            &mut huge,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut runs_left,
            &mut scratch,
            |_, _, _| panic!("must not visit pages when over budget"),
        );
        assert_eq!(out, UnwatchedMergeOutcome::SettleOverBudget);

        // 6. Missing snapshot settles with SettleNoSnapshot.
        let mut busy = vec![(base, base + 0x1000)];
        let out = merge_unwatched_plan(
            &mut busy,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut runs_left,
            &mut scratch,
            |_, _, _| Err(UnwatchedMergeOutcome::SettleNoSnapshot),
        );
        assert_eq!(out, UnwatchedMergeOutcome::SettleNoSnapshot);

        // 7. Unreadable/unmapped page is skipped cleanly without settling.
        let mut busy = vec![(base, base + 0x1000)];
        let out = merge_unwatched_plan(
            &mut busy,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            &mut runs_left,
            &mut scratch,
            |_, _, _| Ok((false, 0, 0)),
        );
        assert_eq!(out, UnwatchedMergeOutcome::Clean);
    }
}
