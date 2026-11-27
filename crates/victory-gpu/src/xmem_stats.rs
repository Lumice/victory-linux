//! Console-shaped working-set statistics and XMem allocation accounting
//! (`VICTORY_XMEM_STATS=console`).
//!
//! Pure, Windows-API-free module so stats calculation, interval accounting, and
//! switch parsing compile and unit-test directly on Linux.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Environment variable selecting how `XMemGetWorkingSetStatistics` reports
/// title usage: unset/`host` keeps legacy host `PagefileUsage`; `console`
/// reports live XMem accounting clamped within the selected console's budget.
pub const XMEM_STATS_ENV: &str = "VICTORY_XMEM_STATS";

/// Physical page size allocated by `XMemAllocatePhysicalPages` (64 KiB).
pub const PHYSICAL_PAGE_SIZE: usize = 64 << 10;

/// Host virtual-memory commit granularity (4 KiB).
const VIRTUAL_PAGE_SIZE: usize = 4 << 10;

/// Bit 9 in `XMemVirtualAlloc` / `XMemAllocatePhysicalPages` flags marks
/// GPU-optimal (high-bandwidth) console memory (`0x283` for the title's GPU
/// heap, `0x280`/`0x380` for GPU/streaming physical pages; standard CPU pools
/// pass `0x183`/`0x180`).
pub const GPU_OPTIMAL_FLAG: u64 = 0x200;

/// Returns whether XMem allocation `flags` request GPU-optimal memory.
pub const fn is_gpu_optimal(flags: u64) -> bool {
    flags & GPU_OPTIMAL_FLAG != 0
}

/// Reporting mode for `XMemGetWorkingSetStatistics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatsMode {
    /// Legacy behaviour: report host process `PagefileUsage` as `title_used`.
    Host,
    /// Console behaviour: report tracked XMem allocations bounded by the
    /// selected console's title memory budget.
    Console,
}

/// Parses `VICTORY_XMEM_STATS`.
///
/// Unset, empty, or `"host"` (case-insensitive) selects [`StatsMode::Host`].
/// `"console"` (case-insensitive) selects [`StatsMode::Console`]. Any other
/// value returns `Err` with the raw value so the caller can warn and fall back
/// to [`StatsMode::Host`].
pub fn parse_stats_mode(value: Option<&OsStr>) -> Result<StatsMode, String> {
    let Some(raw) = value else {
        return Ok(StatsMode::Host);
    };
    let Some(text) = raw.to_str() else {
        return Err(raw.to_string_lossy().into_owned());
    };
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("host") {
        Ok(StatsMode::Host)
    } else if trimmed.eq_ignore_ascii_case("console") {
        Ok(StatsMode::Console)
    } else {
        Err(trimmed.to_owned())
    }
}

/// Console `XMEM_WORKING_SET_STATISTICS` layout (0x50 bytes).
///
/// Titles pass flags such as `0x2000_0001` or `0x2000_000a` and read these
/// leading fields (`title_limit` at `+0x00`, `title_used` at `+0x08`,
/// `tools_limit` at `+0x10`, `tools_used` at `+0x18`, `gpu_optimal_limit` at
/// `+0x28`, `gpu_optimal_used` at `+0x30`, `kernel_pool_used` at `+0x48`,
/// `kernel_pool_limit` at `+0x4c`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

const _: () = {
    assert!(size_of::<WorkingSet>() == 0x50);
    assert!(std::mem::offset_of!(WorkingSet, title_limit) == 0x00);
    assert!(std::mem::offset_of!(WorkingSet, title_used) == 0x08);
    assert!(std::mem::offset_of!(WorkingSet, tools_limit) == 0x10);
    assert!(std::mem::offset_of!(WorkingSet, tools_used) == 0x18);
    assert!(std::mem::offset_of!(WorkingSet, stack_used) == 0x20);
    assert!(std::mem::offset_of!(WorkingSet, physical_pages) == 0x24);
    assert!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit) == 0x28);
    assert!(std::mem::offset_of!(WorkingSet, gpu_optimal_used) == 0x30);
    assert!(std::mem::offset_of!(WorkingSet, tools_gpu_optimal_limit) == 0x38);
    assert!(std::mem::offset_of!(WorkingSet, tools_gpu_optimal_used) == 0x40);
    assert!(std::mem::offset_of!(WorkingSet, kernel_pool_used) == 0x48);
    assert!(std::mem::offset_of!(WorkingSet, kernel_pool_limit) == 0x4c);
};

/// Point-in-time snapshot of live title XMem allocations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct UsageSnapshot {
    /// Committed private virtual bytes (standard bandwidth class).
    pub virtual_standard_bytes: usize,
    /// Committed private virtual bytes (GPU-optimal bandwidth class).
    pub virtual_gpu_optimal_bytes: usize,
    /// Live 64 KiB physical pages (standard bandwidth class).
    pub physical_standard_pages: usize,
    /// Live 64 KiB physical pages (GPU-optimal bandwidth class).
    pub physical_gpu_optimal_pages: usize,
    /// Live non-32-bit `XMemAllocDefault` heap bytes (standard).
    pub default_heap_bytes: usize,
}

/// Computes legacy host-backed `WorkingSet` statistics (`VICTORY_XMEM_STATS=host`
/// or unset).
pub fn compute_host_working_set(
    console_budget: (usize, usize),
    transferred: usize,
    host_pagefile_usage: usize,
) -> WorkingSet {
    let (gpu_optimal, standard) = console_budget;
    WorkingSet {
        title_limit: gpu_optimal
            .saturating_add(standard)
            .saturating_sub(transferred),
        title_used: host_pagefile_usage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    }
}

/// Computes console-shaped `WorkingSet` statistics from `console_budget`
/// (`(gpu_optimal_limit, standard_limit)`), `transferred` standard bytes
/// handed to the system via `XMemTransferMemory`, and a live `UsageSnapshot`.
///
/// Guarantees real-console invariants:
/// - `title_limit = (gpu_optimal_limit + standard_limit).saturating_sub(transferred)`
/// - `title_used <= title_limit` so `title_limit - title_used` never underflows
/// - `gpu_optimal_used <= gpu_optimal_limit <= title_limit` and `gpu_optimal_used <= title_used`
/// - On Series S (`gpu_optimal_limit == 0`), `gpu_optimal_used == 0` and all
///   allocations count against `title_used`
/// - On Series X (`gpu_optimal_limit > 0`), GPU-optimal allocations beyond
///   `gpu_optimal_limit` clamp `gpu_optimal_used` and spill into `title_used`
/// - Retail console: `tools_*` and `kernel_pool_*` stay 0
pub fn compute_console_working_set(
    console_budget: (usize, usize),
    transferred: usize,
    usage: UsageSnapshot,
) -> WorkingSet {
    let (gpu_opt_budget, std_budget) = console_budget;
    let total_budget = gpu_opt_budget.saturating_add(std_budget);
    let title_limit = total_budget.saturating_sub(transferred);
    let gpu_optimal_limit = gpu_opt_budget.min(title_limit);

    let phys_std_bytes = usage
        .physical_standard_pages
        .saturating_mul(PHYSICAL_PAGE_SIZE);
    let phys_gpu_bytes = usage
        .physical_gpu_optimal_pages
        .saturating_mul(PHYSICAL_PAGE_SIZE);
    let raw_gpu_opt = usage
        .virtual_gpu_optimal_bytes
        .saturating_add(phys_gpu_bytes);
    let raw_std = usage
        .virtual_standard_bytes
        .saturating_add(phys_std_bytes)
        .saturating_add(usage.default_heap_bytes);
    let raw_total = raw_gpu_opt.saturating_add(raw_std);

    let title_used = raw_total.min(title_limit);
    let gpu_optimal_used = raw_gpu_opt.min(gpu_optimal_limit).min(title_used);
    let total_phys_pages = usage
        .physical_standard_pages
        .saturating_add(usage.physical_gpu_optimal_pages);
    let physical_pages = u32::try_from(total_phys_pages).unwrap_or(u32::MAX);

    WorkingSet {
        title_limit,
        title_used,
        physical_pages,
        gpu_optimal_limit,
        gpu_optimal_used,
        ..Default::default()
    }
}

/// Aligns `[base, base + size)` outward to 4 KiB virtual pages. Returns `None`
/// for empty or overflow-collapsed ranges.
fn align_virtual_range(base: usize, size: usize) -> Option<(usize, usize)> {
    if size == 0 {
        return None;
    }
    let start = base & !(VIRTUAL_PAGE_SIZE - 1);
    let raw_end = base.saturating_add(size);
    let end = raw_end
        .checked_next_multiple_of(VIRTUAL_PAGE_SIZE)
        .unwrap_or(usize::MAX & !(VIRTUAL_PAGE_SIZE - 1));
    (end > start).then_some((start, end))
}

fn atomic_saturating_add(target: &AtomicUsize, delta: usize) {
    if delta == 0 {
        return;
    }
    let mut cur = target.load(Ordering::Relaxed);
    while let Err(next) = target.compare_exchange_weak(
        cur,
        cur.saturating_add(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}

fn atomic_saturating_sub(target: &AtomicUsize, delta: usize) {
    if delta == 0 {
        return;
    }
    let mut cur = target.load(Ordering::Relaxed);
    while let Err(next) = target.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = next;
    }
}

/// Disjoint committed virtual intervals and their parent reservations.
#[derive(Default)]
struct VirtualTracker {
    /// Non-placeholder reservations: `base -> (size, gpu_optimal)`.
    reservations: BTreeMap<usize, (usize, bool)>,
    /// Disjoint committed intervals: `start -> (end, gpu_optimal)`.
    committed: BTreeMap<usize, (usize, bool)>,
    standard_bytes: usize,
    gpu_optimal_bytes: usize,
}

impl VirtualTracker {
    fn record_reserve(&mut self, base: usize, size: usize, gpu_optimal: bool) {
        if let Some((start, end)) = align_virtual_range(base, size) {
            self.reservations.insert(start, (end - start, gpu_optimal));
        }
    }

    fn reservation_is_gpu_optimal(&self, at: usize) -> bool {
        self.reservations
            .range(..=at)
            .next_back()
            .is_some_and(|(&base, &(len, gpu_opt))| gpu_opt && at < base.saturating_add(len))
    }

    fn add_class_bytes(&mut self, bytes: usize, gpu_optimal: bool) {
        if gpu_optimal {
            self.gpu_optimal_bytes = self.gpu_optimal_bytes.saturating_add(bytes);
        } else {
            self.standard_bytes = self.standard_bytes.saturating_add(bytes);
        }
    }

    fn sub_class_bytes(&mut self, bytes: usize, gpu_optimal: bool) {
        if gpu_optimal {
            self.gpu_optimal_bytes = self.gpu_optimal_bytes.saturating_sub(bytes);
        } else {
            self.standard_bytes = self.standard_bytes.saturating_sub(bytes);
        }
    }

    /// Removes `[start, end)` from `committed`, splitting any overlapping
    /// intervals that extend past either endpoint.
    fn remove_range(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let first = self
            .committed
            .range(..=start)
            .next_back()
            .filter(|&(_, &(iv_end, _))| iv_end > start)
            .map(|(&iv_start, _)| iv_start);
        let keys: Vec<usize> = first
            .into_iter()
            .chain(
                self.committed
                    .range(start.saturating_add(1)..end)
                    .map(|(&iv_start, _)| iv_start),
            )
            .collect();
        for key in keys {
            let Some((iv_end, gpu_opt)) = self.committed.remove(&key) else {
                continue;
            };
            let cut_lo = key.max(start);
            let cut_hi = iv_end.min(end);
            if cut_hi > cut_lo {
                self.sub_class_bytes(cut_hi - cut_lo, gpu_opt);
            }
            if key < start {
                self.committed.insert(key, (start, gpu_opt));
            }
            if iv_end > end {
                self.committed.insert(end, (iv_end, gpu_opt));
            }
        }
    }

    fn record_commit(&mut self, base: usize, size: usize, gpu_optimal: bool) {
        let Some((mut start, mut end)) = align_virtual_range(base, size) else {
            return;
        };
        let gpu_optimal = gpu_optimal || self.reservation_is_gpu_optimal(start);
        self.remove_range(start, end);
        // Coalesce with an immediately preceding same-class interval.
        if let Some((&prev_start, &(prev_end, prev_gpu))) = self.committed.range(..start).next_back()
            && prev_end == start
            && prev_gpu == gpu_optimal
        {
            self.committed.remove(&prev_start);
            self.sub_class_bytes(prev_end - prev_start, prev_gpu);
            start = prev_start;
        }
        // Coalesce with an immediately following same-class interval.
        if let Some(&(next_end, next_gpu)) = self.committed.get(&end)
            && next_gpu == gpu_optimal
        {
            self.committed.remove(&end);
            self.sub_class_bytes(next_end - end, next_gpu);
            end = next_end;
        }
        self.committed.insert(start, (end, gpu_optimal));
        self.add_class_bytes(end - start, gpu_optimal);
    }

    fn record_decommit(&mut self, base: usize, size: usize) {
        if size == 0 {
            let aligned = base & !(VIRTUAL_PAGE_SIZE - 1);
            if let Some(&(len, _)) = self.reservations.get(&aligned) {
                self.remove_range(aligned, aligned.saturating_add(len));
            }
            return;
        }
        if let Some((start, end)) = align_virtual_range(base, size) {
            self.remove_range(start, end);
        }
    }

    fn record_release(&mut self, base: usize) {
        let aligned = base & !(VIRTUAL_PAGE_SIZE - 1);
        if let Some((len, _)) = self.reservations.remove(&aligned) {
            self.remove_range(aligned, aligned.saturating_add(len));
        }
    }
}

/// Thread-safe XMem allocation accounting with lock-free [`Accounting::snapshot`].
///
/// `snapshot()` reads only atomic mirrors so `XMemGetWorkingSetStatistics`
/// never takes a mutex (safe even if invoked from a crash handler).
pub struct Accounting {
    virtual_state: Mutex<VirtualTracker>,
    virtual_standard_bytes: AtomicUsize,
    virtual_gpu_optimal_bytes: AtomicUsize,
    physical_standard_pages: AtomicUsize,
    physical_gpu_optimal_pages: AtomicUsize,
    default_heap_bytes: AtomicUsize,
}

impl Default for Accounting {
    fn default() -> Self {
        Self::new()
    }
}

impl Accounting {
    pub const fn new() -> Self {
        Accounting {
            virtual_state: Mutex::new(VirtualTracker {
                reservations: BTreeMap::new(),
                committed: BTreeMap::new(),
                standard_bytes: 0,
                gpu_optimal_bytes: 0,
            }),
            virtual_standard_bytes: AtomicUsize::new(0),
            virtual_gpu_optimal_bytes: AtomicUsize::new(0),
            physical_standard_pages: AtomicUsize::new(0),
            physical_gpu_optimal_pages: AtomicUsize::new(0),
            default_heap_bytes: AtomicUsize::new(0),
        }
    }

    fn sync_virtual_mirrors(&self, state: &VirtualTracker) {
        self.virtual_standard_bytes
            .store(state.standard_bytes, Ordering::Relaxed);
        self.virtual_gpu_optimal_bytes
            .store(state.gpu_optimal_bytes, Ordering::Relaxed);
    }

    pub fn record_reserve(&self, base: usize, size: usize, gpu_optimal: bool) {
        let mut state = self
            .virtual_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.record_reserve(base, size, gpu_optimal);
    }

    pub fn record_commit(&self, base: usize, size: usize, gpu_optimal: bool) {
        let mut state = self
            .virtual_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.record_commit(base, size, gpu_optimal);
        self.sync_virtual_mirrors(&state);
    }

    pub fn record_decommit(&self, base: usize, size: usize) {
        let mut state = self
            .virtual_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.record_decommit(base, size);
        self.sync_virtual_mirrors(&state);
    }

    pub fn record_release(&self, base: usize) {
        let mut state = self
            .virtual_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.record_release(base);
        self.sync_virtual_mirrors(&state);
    }

    pub fn add_physical_pages(&self, count: usize, gpu_optimal: bool) {
        let target = if gpu_optimal {
            &self.physical_gpu_optimal_pages
        } else {
            &self.physical_standard_pages
        };
        atomic_saturating_add(target, count);
    }

    pub fn sub_physical_pages(&self, count: usize, gpu_optimal: bool) {
        let target = if gpu_optimal {
            &self.physical_gpu_optimal_pages
        } else {
            &self.physical_standard_pages
        };
        atomic_saturating_sub(target, count);
    }

    pub fn add_default_heap(&self, bytes: usize) {
        atomic_saturating_add(&self.default_heap_bytes, bytes);
    }

    pub fn sub_default_heap(&self, bytes: usize) {
        atomic_saturating_sub(&self.default_heap_bytes, bytes);
    }

    /// Lock-free snapshot of live XMem allocations.
    pub fn snapshot(&self) -> UsageSnapshot {
        UsageSnapshot {
            virtual_standard_bytes: self.virtual_standard_bytes.load(Ordering::Relaxed),
            virtual_gpu_optimal_bytes: self.virtual_gpu_optimal_bytes.load(Ordering::Relaxed),
            physical_standard_pages: self.physical_standard_pages.load(Ordering::Relaxed),
            physical_gpu_optimal_pages: self.physical_gpu_optimal_pages.load(Ordering::Relaxed),
            default_heap_bytes: self.default_heap_bytes.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console::Console;

    const MIB: usize = 1 << 20;

    #[test]
    fn parse_stats_mode_accepts_host_console_and_rejects_unknown() {
        assert_eq!(parse_stats_mode(None), Ok(StatsMode::Host));
        for host in ["", "   ", "host", "HOST", " Host "] {
            assert_eq!(
                parse_stats_mode(Some(OsStr::new(host))),
                Ok(StatsMode::Host),
                "{host:?}"
            );
        }
        for console in ["console", "CONSOLE", " Console "] {
            assert_eq!(
                parse_stats_mode(Some(OsStr::new(console))),
                Ok(StatsMode::Console),
                "{console:?}"
            );
        }
        for bad in ["1", "0", "true", "auto", "series-s"] {
            assert!(
                parse_stats_mode(Some(OsStr::new(bad))).is_err(),
                "{bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn flag_classification_matches_title_pools() {
        // Title's standard pools: pool[0]/pool[4]/pool[5] (0x183), +0x22163d0 (0x180).
        assert!(!is_gpu_optimal(0));
        assert!(!is_gpu_optimal(0x180));
        assert!(!is_gpu_optimal(0x183));
        // Title's GPU-optimal pools: pool[2] (0x283), +0x5eb2780 (0x280), +0x1e6c110 (0x380).
        assert!(is_gpu_optimal(0x280));
        assert!(is_gpu_optimal(0x283));
        assert!(is_gpu_optimal(0x380));
    }

    #[test]
    fn series_x_console_working_set_splits_gpu_optimal_and_standard() {
        let budget = Console::SeriesX.title_memory();
        // Realistic Series X title allocations:
        // virtual std = 1172 + 563 + 596 = 2331 MiB; virtual gpu_opt = 2199 MiB;
        // physical gpu_opt = 6236 + 710 = 6946 MiB (111,136 64-KiB pages).
        let phys_gpu_pages = (6_946 * MIB) / PHYSICAL_PAGE_SIZE;
        let usage = UsageSnapshot {
            virtual_standard_bytes: 2_331 * MIB,
            virtual_gpu_optimal_bytes: 2_199 * MIB,
            physical_standard_pages: 0,
            physical_gpu_optimal_pages: phys_gpu_pages,
            default_heap_bytes: 4 * MIB,
        };
        let ws = compute_console_working_set(budget, 0, usage);
        assert_eq!(ws.title_limit, 13_824 * MIB);
        assert_eq!(ws.gpu_optimal_limit, 10_240 * MIB);
        assert_eq!(ws.gpu_optimal_used, 9_145 * MIB);
        assert_eq!(ws.title_used, 11_480 * MIB);
        assert_eq!(ws.physical_pages as usize, phys_gpu_pages);
        assert_eq!(ws.tools_limit, 0);
        assert_eq!(ws.tools_used, 0);
        assert_eq!(ws.kernel_pool_used, 0);
        assert_eq!(ws.kernel_pool_limit, 0);
        assert!(ws.title_used <= ws.title_limit);
        assert!(ws.gpu_optimal_used <= ws.gpu_optimal_limit);
    }

    #[test]
    fn series_s_console_working_set_reports_zero_gpu_optimal_within_budget() {
        let budget = Console::SeriesS.title_memory();
        // Realistic Series S title allocations:
        // virtual std = 1162 + 194 + 258 = 1614 MiB; virtual gpu_opt = 1277 MiB;
        // physical std = 220 MiB; physical gpu_opt = 3977 + 297 = 4274 MiB.
        let phys_std_pages = (220 * MIB) / PHYSICAL_PAGE_SIZE;
        let phys_gpu_pages = (4_274 * MIB) / PHYSICAL_PAGE_SIZE;
        let usage = UsageSnapshot {
            virtual_standard_bytes: 1_614 * MIB,
            virtual_gpu_optimal_bytes: 1_277 * MIB,
            physical_standard_pages: phys_std_pages,
            physical_gpu_optimal_pages: phys_gpu_pages,
            default_heap_bytes: 0,
        };
        let ws = compute_console_working_set(budget, 0, usage);
        assert_eq!(ws.title_limit, 7_776 * MIB);
        assert_eq!(ws.title_used, 7_385 * MIB);
        assert_eq!(ws.gpu_optimal_limit, 0);
        assert_eq!(ws.gpu_optimal_used, 0);
        assert_eq!(ws.physical_pages as usize, phys_std_pages + phys_gpu_pages);
        // Matches title's +0x2474556 headroom check (>= 100 MiB free).
        assert_eq!(ws.title_limit - ws.title_used, 391 * MIB);
    }

    #[test]
    fn console_working_set_clamps_overflows_and_prevents_underflow() {
        let sx = Console::SeriesX.title_memory();
        // GPU-optimal spills past 10 GiB into standard partition without exceeding 13.5 GiB.
        let spill = compute_console_working_set(
            sx,
            0,
            UsageSnapshot {
                virtual_gpu_optimal_bytes: 11 * 1024 * MIB,
                virtual_standard_bytes: 1 * 1024 * MIB,
                ..Default::default()
            },
        );
        assert_eq!(spill.gpu_optimal_used, 10 * 1024 * MIB);
        assert_eq!(spill.title_used, 12 * 1024 * MIB);

        // Over total budget: title_used clamps to title_limit, so title_limit - title_used == 0.
        let ss = Console::SeriesS.title_memory();
        let over = compute_console_working_set(
            ss,
            0,
            UsageSnapshot {
                virtual_standard_bytes: 20 * 1024 * MIB,
                ..Default::default()
            },
        );
        assert_eq!(over.title_used, over.title_limit);
        assert_eq!(over.title_limit.wrapping_sub(over.title_used), 0);
        assert_eq!(over.gpu_optimal_used, 0);
    }

    #[test]
    fn console_working_set_respects_transfers_and_saturation() {
        let sx = Console::SeriesX.title_memory();
        let usage = UsageSnapshot {
            virtual_standard_bytes: 3_500 * MIB,
            virtual_gpu_optimal_bytes: 10_240 * MIB,
            physical_standard_pages: usize::MAX,
            physical_gpu_optimal_pages: 10,
            default_heap_bytes: 0,
        };
        let ws = compute_console_working_set(sx, 512 * MIB, usage);
        assert_eq!(ws.title_limit, 13_824 * MIB - 512 * MIB);
        assert_eq!(ws.title_used, ws.title_limit);
        assert_eq!(ws.gpu_optimal_limit, 10_240 * MIB);
        assert_eq!(ws.gpu_optimal_used, 10_240 * MIB);
        assert_eq!(ws.physical_pages, u32::MAX);

        // Degenerate transfer exceeding total budget saturates safely to 0.
        let zeroed = compute_console_working_set(sx, 100 * 1024 * MIB, usage);
        assert_eq!(zeroed.title_limit, 0);
        assert_eq!(zeroed.title_used, 0);
        assert_eq!(zeroed.gpu_optimal_limit, 0);
        assert_eq!(zeroed.gpu_optimal_used, 0);
    }

    #[test]
    fn host_working_set_preserves_legacy_pagefile_reporting() {
        let ss = Console::SeriesS.title_memory();
        let host_commit = 20 * 1024 * MIB;
        let ws = compute_host_working_set(ss, 128 * MIB, host_commit);
        assert_eq!(ws.title_limit, 7_776 * MIB - 128 * MIB);
        assert_eq!(ws.title_used, host_commit);
        assert_eq!(ws.gpu_optimal_limit, 0);
        assert_eq!(ws.gpu_optimal_used, 0);
        assert_eq!(ws.physical_pages, 0);
        // Demonstrates the legacy wraparound that console mode eliminates.
        assert!(ws.title_used > ws.title_limit);
    }

    #[test]
    fn accounting_virtual_commit_is_idempotent_and_handles_splits_and_release() {
        let acc = Accounting::new();
        let base_a = 0x1_0000_0000usize;
        let base_b = 0x2_0000_0000usize;

        // Reserve-only adds 0 committed bytes.
        acc.record_reserve(base_a, 16 * MIB, true);
        acc.record_reserve(base_b, 8 * MIB, false);
        assert_eq!(acc.snapshot(), UsageSnapshot::default());

        // Two-step commit inside a GPU-optimal reservation inherits gpu_optimal=true
        // even when the commit call passes flags=0.
        acc.record_commit(base_a, 4 * MIB, false);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 4 * MIB);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 0);

        // Re-committing an overlapping range does not double-count.
        acc.record_commit(base_a + 2 * MIB, 4 * MIB, true);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 6 * MIB);

        // Interior decommit splits [0..6M) into [0..1M) and [3M..6M) -> 4 MiB left.
        acc.record_decommit(base_a + MIB, 2 * MIB);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 4 * MIB);

        // Commit in a second reservation is tracked independently.
        acc.record_commit(base_b, 3 * MIB, false);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 3 * MIB);

        // Releasing base_a removes only base_a's remaining committed intervals.
        acc.record_release(base_a);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 0);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 3 * MIB);

        // Unknown/untracked decommit and release are harmless no-ops.
        acc.record_decommit(0x9_0000_0000, MIB);
        acc.record_release(0x9_0000_0000);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 3 * MIB);

        // Releasing base_b brings virtual usage back to 0.
        acc.record_release(base_b);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 0);
    }

    #[test]
    fn accounting_physical_and_default_heap_track_and_saturate() {
        let acc = Accounting::new();
        acc.add_physical_pages(100, true);
        acc.add_physical_pages(40, false);
        acc.add_default_heap(2 * MIB);
        let snap = acc.snapshot();
        assert_eq!(snap.physical_gpu_optimal_pages, 100);
        assert_eq!(snap.physical_standard_pages, 40);
        assert_eq!(snap.default_heap_bytes, 2 * MIB);

        acc.sub_physical_pages(30, true);
        acc.sub_physical_pages(999, false); // saturates to 0
        acc.sub_default_heap(5 * MIB); // saturates to 0
        let snap = acc.snapshot();
        assert_eq!(snap.physical_gpu_optimal_pages, 70);
        assert_eq!(snap.physical_standard_pages, 0);
        assert_eq!(snap.default_heap_bytes, 0);
    }

    #[test]
    fn crash_handler_headroom_check_never_underflows_in_console_mode() {
        // Mirrors game_scarlett_master.exe +0x247454e..+0x2474560:
        //   mov rax, [rdi]        ; title_limit
        //   sub rax, [rdi + 8]    ; title_used
        //   cmp rax, 0x6400001    ; >= 100 MiB + 1 byte (unsigned)
        const THRESHOLD: usize = 0x640_0001;
        let ss = Console::SeriesS.title_memory();

        // In legacy host mode, 20 GiB host PagefileUsage wraps unsigned subtraction!
        let legacy = compute_host_working_set(ss, 0, 20 * 1024 * MIB);
        assert!(legacy.title_limit.wrapping_sub(legacy.title_used) >= THRESHOLD);

        // In console mode, realistic Series S allocations (~7,385 MiB) leave 391 MiB free.
        let healthy = compute_console_working_set(
            ss,
            0,
            UsageSnapshot {
                virtual_standard_bytes: 2_891 * MIB,
                physical_standard_pages: (4_494 * MIB) / PHYSICAL_PAGE_SIZE,
                ..Default::default()
            },
        );
        assert!(healthy.title_limit.wrapping_sub(healthy.title_used) >= THRESHOLD);

        // When allocations reach or exceed budget, free headroom is 0 (< THRESHOLD),
        // never a wrapped huge number.
        let full = compute_console_working_set(
            ss,
            0,
            UsageSnapshot {
                virtual_standard_bytes: 9_000 * MIB,
                ..Default::default()
            },
        );
        assert_eq!(full.title_limit.wrapping_sub(full.title_used), 0);
        assert!(full.title_limit.wrapping_sub(full.title_used) < THRESHOLD);
    }

    #[test]
    fn accounting_coalesces_adjacent_and_reclassifies_overwritten_commits() {
        let acc = Accounting::new();
        let base = 0x4_0000_0000usize;
        acc.record_reserve(base, 16 * MIB, false);

        // Two adjacent standard commits coalesce cleanly.
        acc.record_commit(base, 2 * MIB, false);
        acc.record_commit(base + 2 * MIB, 2 * MIB, false);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 4 * MIB);

        // Re-committing the middle 2 MiB as GPU-optimal moves only those 2 MiB.
        acc.record_commit(base + MIB, 2 * MIB, true);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 2 * MIB);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 2 * MIB);

        // Sub-page commit rounds outward to 4 KiB pages without panicking on zero.
        acc.record_commit(base + 8 * MIB + 17, 100, false);
        assert_eq!(
            acc.snapshot().virtual_standard_bytes,
            2 * MIB + VIRTUAL_PAGE_SIZE
        );
        acc.record_commit(base, 0, false);
        // Unknown base with size 0 is a no-op; known reservation base with
        // size 0 matches Win32 `VirtualFree(base, 0, MEM_DECOMMIT)` and
        // decommits the entire region while preserving the reservation.
        acc.record_decommit(0x9_0000_0000, 0);
        assert_eq!(
            acc.snapshot().virtual_standard_bytes,
            2 * MIB + VIRTUAL_PAGE_SIZE
        );
        acc.record_decommit(base, 0);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 0);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 0);

        // Reservation is still intact after full decommit: re-committing works,
        // and subsequent release clears it.
        acc.record_commit(base, MIB, false);
        assert_eq!(acc.snapshot().virtual_standard_bytes, MIB);
        acc.record_release(base);
        assert_eq!(acc.snapshot().virtual_standard_bytes, 0);
        assert_eq!(acc.snapshot().virtual_gpu_optimal_bytes, 0);
    }
}
