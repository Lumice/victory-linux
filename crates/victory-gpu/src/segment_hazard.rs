//! Pure hazard tracking and closure counters for mid-list indirect-argument
//! gather segments (`VICTORY_GATHER_SEGMENTS` / `VICTORY_SEGMENTS_ACROSS`).
//!
//! A segment pass records its compute clamp at `T_open` (the first indirect
//! command that opened the pass), while later commands append offsets to its
//! upload table retroactively on the CPU. Any GPU write to a source argument
//! buffer that runs *after* `T_open` therefore creates a read-before-write
//! hazard for subsequent indirect commands that would otherwise join that
//! pass.
//!
//! This module keeps the per-pass overlap/taint logic and the diagnostic
//! counters OS-independent so unit tests execute natively on Linux hosts.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum disjoint tainted byte-offset ranges kept per open segment pass
/// before conservatively closing the pass as [`CloseReason::UavUnknown`].
pub(crate) const MAX_TAINTED: usize = 64;

/// Why one or more open segment passes were closed before the end of the list.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CloseReason {
    /// A dispatch bound a UAV or root UAV overlapping a pass's gathered
    /// argument offset, or a later indirect command hit a tainted byte range.
    UavOverlap = 0,
    /// Conservative closure: unknown pipeline, bindless buffer heap
    /// (`SLOT_STRIDES`), raw title memory (`SLOT_MEMORY`), unresolvable table
    /// UAV, or tainted-range table overflow.
    UavUnknown = 1,
    /// A draw whose shaders can store to buffers.
    StoreDraw = 2,
    /// An indirect draw (`kind != DISPATCH_KIND`) arriving after a dispatch
    /// that the open pass outlived.
    DrawAfterDispatch = 3,
    /// A title barrier, enhanced barrier group, pipeline sync, or non-cutting
    /// memory-value wait.
    TitleSync = 4,
    /// A buffer/memory copy, read-back, query resolve, or console memory write.
    CopyOrWrite = 5,
    /// A render-target/depth clear or MSAA resolve.
    ClearOrResolve = 6,
    /// A dispatch closing segments when `VICTORY_SEGMENTS_ACROSS` is off.
    DispatchPlain = 7,
}

impl CloseReason {
    pub(crate) const COUNT: usize = 8;
}

/// Closed open segment passes since process start, broken down by reason.
pub(crate) static CLOSURES: [AtomicU64; CloseReason::COUNT] =
    [const { AtomicU64::new(0) }; CloseReason::COUNT];

/// Records `closed_passes` segment passes closed for `reason`.
pub(crate) fn record_closure(reason: CloseReason, closed_passes: usize) {
    if closed_passes > 0 {
        CLOSURES[reason as usize].fetch_add(closed_passes as u64, Ordering::Relaxed);
    }
}

/// Snapshot of closure counters in [`CloseReason`] discriminant order.
pub(crate) fn closure_counts() -> [u64; CloseReason::COUNT] {
    std::array::from_fn(|i| CLOSURES[i].load(Ordering::Relaxed))
}

/// Formats closure counters for the `"segments so far"` log line.
pub(crate) fn format_closures() -> String {
    format_closure_counts(&closure_counts())
}

pub(crate) fn format_closure_counts(c: &[u64; CloseReason::COUNT]) -> String {
    let total: u64 = c.iter().sum();
    format!(
        "hazard closures: {total} (uav_overlap={}, uav_unknown={}, store_draw={}, draw_after_dispatch={}, sync={}, copy_write={}, clear_resolve={}, dispatch_plain={})",
        c[CloseReason::UavOverlap as usize],
        c[CloseReason::UavUnknown as usize],
        c[CloseReason::StoreDraw as usize],
        c[CloseReason::DrawAfterDispatch as usize],
        c[CloseReason::TitleSync as usize],
        c[CloseReason::CopyOrWrite as usize],
        c[CloseReason::ClearOrResolve as usize],
        c[CloseReason::DispatchPlain as usize],
    )
}

/// A buffer byte range that a GPU dispatch or write command may modify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferWrite {
    /// Host shadow copy id (`Shadow::id()`, 0 if title-VA-only write).
    pub(crate) src_id: u64,
    /// Host `ID3D12Resource` pointer identity (`as_raw() as usize`, 0 if unknown).
    pub(crate) src_raw: usize,
    /// Title virtual address span `[title_start, title_end)`.
    pub(crate) title_start: u64,
    pub(crate) title_end: u64,
    /// Byte offset span `[off_start, off_end)` inside `src_id`.
    pub(crate) off_start: u64,
    pub(crate) off_end: u64,
}

impl BufferWrite {
    /// A write identified only by its title virtual address range `[address, address + len)`.
    pub(crate) fn title_range(address: u64, len: u64) -> Self {
        Self {
            src_id: 0,
            src_raw: 0,
            title_start: address,
            title_end: address.saturating_add(len),
            off_start: 0,
            off_end: 0,
        }
    }
}

/// Outcome of checking whether a new indirect record can join an open pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TakeCheck {
    /// Pass has a different buffer/kind/stride or is already full.
    NoMatch,
    /// Pass matches and the requested byte range is untainted: safe to join.
    Take,
    /// Pass matches, but the requested byte range overlaps a write recorded
    /// since the pass opened: close this pass (`CloseReason::UavOverlap`) and
    /// open a fresh pass at the current command-list position.
    TaintedConflict,
}

/// Pure hazard state tracked for one open `SegmentPass`.
#[derive(Clone, Debug)]
pub(crate) struct PassHazard {
    pub(crate) src_id: u64,
    pub(crate) src_raw: usize,
    /// Title VA span `[title_start, title_end)` backed by `src`.
    pub(crate) title_start: u64,
    pub(crate) title_end: u64,
    /// Byte offset in `src` corresponding to `title_start` (non-zero only for
    /// in-place heap shadows whose title start is unaligned to 64 KiB).
    pub(crate) title_base_off: u64,
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) records: u32,
    /// Byte offsets of records already placed into this pass.
    pub(crate) offsets: Vec<u32>,
    /// Sorted, disjoint byte-offset intervals `[start, end)` in `src` written
    /// since this pass opened.
    pub(crate) tainted: Vec<(u64, u64)>,
    /// Whether any compute dispatch has executed since this pass opened.
    pub(crate) dispatched: bool,
}

impl PassHazard {
    pub(crate) fn new(
        src_id: u64,
        src_raw: usize,
        (title_start, title_end, title_base_off): (u64, u64, u64),
        kind: u32,
        stride: u32,
    ) -> Self {
        Self {
            src_id,
            src_raw,
            title_start,
            title_end,
            title_base_off,
            kind,
            stride,
            records: 0,
            offsets: Vec::with_capacity(16),
            tainted: Vec::new(),
            dispatched: false,
        }
    }

    /// Maps `write` into this pass's source-buffer byte-offset coordinates
    /// `[start, end)` if `write` can alias this pass's argument buffer.
    pub(crate) fn write_overlap_offsets(&self, write: &BufferWrite) -> Option<(u64, u64)> {
        if (write.src_id != 0 && write.src_id == self.src_id)
            || (write.src_raw != 0 && write.src_raw == self.src_raw)
        {
            if write.off_start < write.off_end {
                return Some((write.off_start, write.off_end));
            }
            return None;
        }
        if write.title_start < write.title_end && self.title_start < self.title_end {
            let lo = write.title_start.max(self.title_start);
            let hi = write.title_end.min(self.title_end);
            if lo < hi {
                let s = self.title_base_off.saturating_add(lo - self.title_start);
                let e = self.title_base_off.saturating_add(hi - self.title_start);
                if s < e {
                    return Some((s, e));
                }
            }
        }
        None
    }

    /// Records a potential buffer write against this pass.
    ///
    /// Returns `Some(CloseReason::UavOverlap)` if the write overlaps any
    /// already-gathered record in this pass, `Some(CloseReason::UavUnknown)` if
    /// tracking capacity overflows, or `None` if the pass may stay open (with
    /// any overlapping byte range recorded in `self.tainted` to block future
    /// conflicting records).
    pub(crate) fn apply_write(&mut self, write: &BufferWrite) -> Option<CloseReason> {
        let (ws, we) = self.write_overlap_offsets(write)?;
        let stride = u64::from(self.stride);
        if self.offsets.iter().any(|&off| {
            let rs = u64::from(off);
            let re = rs.saturating_add(stride);
            rs < we && ws < re
        }) {
            return Some(CloseReason::UavOverlap);
        }
        insert_interval(&mut self.tainted, (ws, we));
        if self.tainted.len() > MAX_TAINTED {
            return Some(CloseReason::UavUnknown);
        }
        None
    }

    /// Checks whether a new record `(src_id, src_raw, kind, stride, offset)`
    /// can safely join this pass.
    pub(crate) fn can_take(
        &self,
        src_id: u64,
        src_raw: usize,
        kind: u32,
        stride: u32,
        offset: u32,
        max_records: u32,
    ) -> TakeCheck {
        if self.src_id != src_id
            || self.src_raw != src_raw
            || self.kind != kind
            || self.stride != stride
            || self.records >= max_records
        {
            return TakeCheck::NoMatch;
        }
        let rs = u64::from(offset);
        let re = rs.saturating_add(u64::from(stride));
        if self.tainted.iter().any(|&(ts, te)| rs < te && ts < re) {
            return TakeCheck::TaintedConflict;
        }
        TakeCheck::Take
    }

    /// Notes that `offset` was appended to this pass's upload table.
    pub(crate) fn record_offset(&mut self, offset: u32) {
        self.records += 1;
        self.offsets.push(offset);
    }

    /// Marks that a compute dispatch executed after this pass opened.
    pub(crate) fn mark_dispatched(&mut self) {
        self.dispatched = true;
    }
}

/// Inserts `[start, end)` into a sorted, disjoint interval vector, coalescing
/// overlapping or adjacent intervals.
fn insert_interval(intervals: &mut Vec<(u64, u64)>, (mut start, mut end): (u64, u64)) {
    if start >= end {
        return;
    }
    let mut i = 0;
    while i < intervals.len() && intervals[i].1 < start {
        i += 1;
    }
    let first = i;
    while i < intervals.len() && intervals[i].0 <= end {
        start = start.min(intervals[i].0);
        end = end.max(intervals[i].1);
        i += 1;
    }
    intervals.splice(first..i, std::iter::once((start, end)));
}

/// Parses `VICTORY_INDIRECT_WINDOW_CHECK`:
/// - unset, `""`, `"0"`, or invalid -> `0` (disabled)
/// - `"1"` -> `1` (check every window / gathered hit)
/// - integer `N >= 2` -> `N` (sample 1 in `N` hits)
pub(crate) fn parse_window_check_stride(value: Option<&str>) -> u64 {
    match value.map(str::trim).and_then(|v| v.parse::<u64>().ok()) {
        Some(n) if n > 0 => n,
        _ => 0,
    }
}

/// Returns `true` when the next hit should be verified given `stride` and
/// `counter`.
pub(crate) fn should_sample_check(stride: u64, counter: &AtomicU64) -> bool {
    match stride {
        0 => false,
        1 => true,
        n => counter.fetch_add(1, Ordering::Relaxed).is_multiple_of(n),
    }
}

/// Optional synchronization/state emulation (`VICTORY_SEGMENT_SYNC`) inserted
/// at the position where an inline indirect clamp was skipped by segment or
/// dispatch gathering (`GatherSource::Segment { recorded: false }`, or
/// `GatherSource::Prelude` for an indirect dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegmentSync {
    /// Default: no extra barrier or state reset on skipped inline clamps.
    Off,
    /// Emit a global UAV barrier (`pResource = NULL`) before the draw/dispatch.
    Uav,
    /// Reset host pipeline and compute root signature tracking
    /// (`host_pipeline = 0; host_roots[1] = 0`) so `State::bind` re-binds.
    State,
    /// Emit a global UAV barrier and reset host pipeline / compute root state.
    Both,
    /// Emulate all GPU-visible effects of an inline clamp except `Dispatch`:
    /// pre/post global UAV barriers + `INDIRECT_ARGUMENT <-> UNORDERED_ACCESS`
    /// transitions on the scratch buffer + compute clamp root/PSO switch +
    /// `host_pipeline = 0; host_roots[1] = 0`.
    Full,
    /// Targeted: emit a global UAV barrier only when a UAV-writing dispatch or
    /// draw executed on this host list since the last global UAV barrier.
    AfterWrites,
}

impl SegmentSync {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            SegmentSync::Off => "off",
            SegmentSync::Uav => "uav",
            SegmentSync::State => "state",
            SegmentSync::Both => "both",
            SegmentSync::Full => "full",
            SegmentSync::AfterWrites => "after_writes",
        }
    }
}

/// Parses `VICTORY_SEGMENT_SYNC`. Returns `Err(trimmed)` on an unrecognized
/// value so the caller can warn and fall back to [`SegmentSync::Off`].
pub(crate) fn parse_segment_sync(value: Option<&str>) -> Result<SegmentSync, &str> {
    let Some(raw) = value else {
        return Ok(SegmentSync::Off);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "0"
        || trimmed.eq_ignore_ascii_case("off")
        || trimmed.eq_ignore_ascii_case("none")
    {
        Ok(SegmentSync::Off)
    } else if trimmed.eq_ignore_ascii_case("uav") {
        Ok(SegmentSync::Uav)
    } else if trimmed.eq_ignore_ascii_case("state") {
        Ok(SegmentSync::State)
    } else if trimmed.eq_ignore_ascii_case("both") {
        Ok(SegmentSync::Both)
    } else if trimmed.eq_ignore_ascii_case("full") {
        Ok(SegmentSync::Full)
    } else if trimmed.eq_ignore_ascii_case("after_writes") {
        Ok(SegmentSync::AfterWrites)
    } else {
        Err(trimmed)
    }
}

/// Exact actions to take at one batched indirect record site under
/// [`SegmentSync`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SegmentSyncAction {
    pub(crate) uav_barrier: bool,
    pub(crate) reset_state: bool,
    pub(crate) full_clamp_emulation: bool,
}

impl SegmentSyncAction {
    pub(crate) fn any(self) -> bool {
        self.uav_barrier || self.reset_state || self.full_clamp_emulation
    }
}

/// Decides which emulation steps to emit for a batched indirect record.
pub(crate) fn decide_segment_sync(
    mode: SegmentSync,
    skipped_inline: bool,
    uav_dirty: bool,
) -> SegmentSyncAction {
    if !skipped_inline {
        return SegmentSyncAction::default();
    }
    match mode {
        SegmentSync::Off => SegmentSyncAction::default(),
        SegmentSync::Uav => SegmentSyncAction {
            uav_barrier: true,
            ..Default::default()
        },
        SegmentSync::State => SegmentSyncAction {
            reset_state: true,
            ..Default::default()
        },
        SegmentSync::Both => SegmentSyncAction {
            uav_barrier: true,
            reset_state: true,
            ..Default::default()
        },
        SegmentSync::Full => SegmentSyncAction {
            uav_barrier: true,
            reset_state: true,
            full_clamp_emulation: true,
        },
        SegmentSync::AfterWrites => SegmentSyncAction {
            uav_barrier: uav_dirty,
            ..Default::default()
        },
    }
}

/// Total syncs inserted by `VICTORY_SEGMENT_SYNC` since process start.
static SEGMENT_SYNCS: AtomicU64 = AtomicU64::new(0);
/// `(total_syncs, presented_frames)` at the previous `"segments so far"` log
/// line, for computing interval syncs/frame.
static SEGMENT_SYNCS_SNAP: Mutex<(u64, u64)> = Mutex::new((0, 0));

/// Counts one inserted segment sync.
pub(crate) fn record_segment_sync() {
    SEGMENT_SYNCS.fetch_add(1, Ordering::Relaxed);
}

/// Formats inserted segment sync totals and interval per-frame rate for the
/// `"segments so far"` log line.
pub(crate) fn format_segment_sync(mode: SegmentSync, presented: u64) -> String {
    let total = SEGMENT_SYNCS.load(Ordering::Relaxed);
    let mut snap = SEGMENT_SYNCS_SNAP.lock().unwrap_or_else(|e| e.into_inner());
    let (prev_total, prev_presented) = *snap;
    let out = format_segment_sync_rate(mode, total, prev_total, presented, prev_presented);
    if presented > prev_presented {
        *snap = (total, presented);
    }
    out
}

pub(crate) fn format_segment_sync_rate(
    mode: SegmentSync,
    total: u64,
    prev_total: u64,
    presented: u64,
    prev_presented: u64,
) -> String {
    let delta_syncs = total.saturating_sub(prev_total);
    let delta_frames = presented.saturating_sub(prev_presented);
    let per_frame = if delta_frames > 0 {
        delta_syncs as f64 / delta_frames as f64
    } else if presented > 0 {
        total as f64 / presented as f64
    } else {
        0.0
    };
    format!(
        "segment sync ({}): {} total ({:.1}/frame)",
        mode.as_str(),
        total,
        per_frame,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const DISPATCH: u32 = 2;
    const MESH: u32 = 10;

    #[test]
    fn non_overlapping_uav_keeps_pass_open_and_allows_unrelated_offset() {
        let mut pass = PassHazard::new(10, 0x1000, (0x1_0000, 0x2_0000, 0), DISPATCH, 12);
        pass.record_offset(0x100);

        // Write to a completely different shadow and disjoint title VA.
        let other = BufferWrite {
            src_id: 20,
            src_raw: 0x2000,
            title_start: 0x5_0000,
            title_end: 0x6_0000,
            off_start: 0,
            off_end: 0x1000,
        };
        assert_eq!(pass.apply_write(&other), None);
        assert!(pass.tainted.is_empty());
        assert_eq!(pass.can_take(10, 0x1000, DISPATCH, 12, 0x200, 64), TakeCheck::Take);
    }

    #[test]
    fn overlapping_uav_on_gathered_offset_closes_pass_immediately() {
        let mut pass = PassHazard::new(10, 0x1000, (0x1_0000, 0x2_0000, 0), DISPATCH, 12);
        pass.record_offset(0x100); // covers [0x100, 0x10c)

        let write = BufferWrite {
            src_id: 10,
            src_raw: 0x1000,
            title_start: 0x1_0108,
            title_end: 0x1_0200,
            off_start: 0x108,
            off_end: 0x200,
        };
        assert_eq!(pass.apply_write(&write), Some(CloseReason::UavOverlap));
    }

    #[test]
    fn bounded_uav_taints_future_offset_and_blocks_reuse_on_same_buffer() {
        // Shared 174 MiB heap buffer: pass gathers 0x100, dispatch writes [0x400, 0x500).
        let mut pass = PassHazard::new(42, 0x4200, (0x1000_0000, 0x1ae0_0000, 0), DISPATCH, 12);
        pass.record_offset(0x100);

        let write = BufferWrite {
            src_id: 42,
            src_raw: 0x4200,
            title_start: 0x1000_0400,
            title_end: 0x1000_0500,
            off_start: 0x400,
            off_end: 0x500,
        };
        assert_eq!(pass.apply_write(&write), None);
        assert_eq!(pass.tainted, vec![(0x400, 0x500)]);

        // Unrelated offset stays safe to batch.
        assert_eq!(pass.can_take(42, 0x4200, DISPATCH, 12, 0x120, 64), TakeCheck::Take);
        // Offset touching the written range conflicts and forces closure.
        assert_eq!(
            pass.can_take(42, 0x4200, DISPATCH, 12, 0x3f8, 64),
            TakeCheck::TaintedConflict
        );
        assert_eq!(
            pass.can_take(42, 0x4200, DISPATCH, 12, 0x400, 64),
            TakeCheck::TaintedConflict
        );
        assert_eq!(
            pass.can_take(42, 0x4200, DISPATCH, 12, 0x4fc, 64),
            TakeCheck::TaintedConflict
        );
        // Immediately past end is untainted.
        assert_eq!(pass.can_take(42, 0x4200, DISPATCH, 12, 0x500, 64), TakeCheck::Take);
    }

    #[test]
    fn root_uav_taints_tail_of_buffer_aligned_down_to_16() {
        let mut pass = PassHazard::new(7, 0x7000, (0x2000_0000, 0x2010_0000, 0), DISPATCH, 12);
        pass.record_offset(0x80);

        // Root UAV bound at offset 0x208 -> aligned down to 0x200, extends to end of buffer.
        let write = BufferWrite {
            src_id: 7,
            src_raw: 0x7000,
            title_start: 0x2000_0200,
            title_end: 0x2010_0000,
            off_start: 0x200,
            off_end: 0x10_0000,
        };
        assert_eq!(pass.apply_write(&write), None);
        assert_eq!(pass.can_take(7, 0x7000, DISPATCH, 12, 0x1f0, 64), TakeCheck::Take);
        assert_eq!(
            pass.can_take(7, 0x7000, DISPATCH, 12, 0x200, 64),
            TakeCheck::TaintedConflict
        );
        assert_eq!(
            pass.can_take(7, 0x7000, DISPATCH, 12, 0x5000, 64),
            TakeCheck::TaintedConflict
        );
    }

    #[test]
    fn title_va_alias_overlap_across_different_shadow_ids_respects_inplace_bias() {
        // In-place shadow with 0x200 base offset for title VA [0x5000_0200, 0x5001_0200).
        let mut pass = PassHazard::new(1, 0x100, (0x5000_0200, 0x5001_0200, 0x200), MESH, 12);
        pass.record_offset(0x240); // corresponds to title VA 0x5000_0240

        // Different shadow id (e.g. exact view or title_range write) touching VA 0x5000_0500..0x5000_0520.
        let w1 = BufferWrite::title_range(0x5000_0500, 0x20);
        assert_eq!(pass.apply_write(&w1), None);
        // Offset 0x500 in shadow maps to VA 0x5000_0500.
        assert_eq!(pass.can_take(1, 0x100, MESH, 12, 0x500, 64), TakeCheck::TaintedConflict);
        assert_eq!(pass.can_take(1, 0x100, MESH, 12, 0x400, 64), TakeCheck::Take);

        // Write hitting already-gathered VA 0x5000_0244 closes immediately.
        let w2 = BufferWrite::title_range(0x5000_0244, 4);
        assert_eq!(pass.apply_write(&w2), Some(CloseReason::UavOverlap));
    }

    #[test]
    fn tainted_interval_coalescing_and_overflow_closes_conservatively() {
        let mut pass = PassHazard::new(1, 0x100, (0, 0x10_0000, 0), DISPATCH, 12);
        pass.record_offset(0);

        // Adjacent / overlapping intervals merge into one.
        for (s, e) in [(0x100, 0x110), (0x110, 0x120), (0x108, 0x130)] {
            let w = BufferWrite {
                src_id: 1,
                src_raw: 0x100,
                title_start: s,
                title_end: e,
                off_start: s,
                off_end: e,
            };
            assert_eq!(pass.apply_write(&w), None);
        }
        assert_eq!(pass.tainted, vec![(0x100, 0x130)]);

        // Exceeding MAX_TAINTED disjoint intervals triggers conservative UavUnknown closure.
        let mut closed = None;
        for i in 1..=(MAX_TAINTED + 2) as u64 {
            let s = i * 0x1000;
            let w = BufferWrite {
                src_id: 1,
                src_raw: 0x100,
                title_start: s,
                title_end: s + 0x10,
                off_start: s,
                off_end: s + 0x10,
            };
            if let Some(reason) = pass.apply_write(&w) {
                closed = Some(reason);
                break;
            }
        }
        assert_eq!(closed, Some(CloseReason::UavUnknown));
    }

    #[test]
    fn multi_pass_stale_timestamp_taint_blocks_old_pass_while_keeping_new_pass() {
        // Pass 0 opens at T1 on srcA; writer W writes srcA[0x200..0x220) at T2;
        // Pass 1 opens at T3 on srcB (after W).
        let mut pass0 = PassHazard::new(1, 0x100, (0x1000, 0x2000, 0), DISPATCH, 12);
        pass0.record_offset(0x100);
        let write_a = BufferWrite {
            src_id: 1,
            src_raw: 0x100,
            title_start: 0x1200,
            title_end: 0x1220,
            off_start: 0x200,
            off_end: 0x220,
        };
        assert_eq!(pass0.apply_write(&write_a), None);
        pass0.mark_dispatched();

        let mut pass1 = PassHazard::new(2, 0x200, (0x3000, 0x4000, 0), DISPATCH, 12);
        pass1.record_offset(0x100);

        // At T4, indirect dispatch on srcA[0x200] conflicts with Pass 0,
        // while Pass 1 on srcB remains valid and untainted.
        assert_eq!(pass0.can_take(1, 0x100, DISPATCH, 12, 0x200, 64), TakeCheck::TaintedConflict);
        assert_eq!(pass1.can_take(2, 0x200, DISPATCH, 12, 0x120, 64), TakeCheck::Take);
        assert!(pass0.dispatched);
        assert!(!pass1.dispatched);
    }

    #[test]
    fn window_check_stride_parsing_and_sampling() {
        assert_eq!(parse_window_check_stride(None), 0);
        assert_eq!(parse_window_check_stride(Some("")), 0);
        assert_eq!(parse_window_check_stride(Some("0")), 0);
        assert_eq!(parse_window_check_stride(Some("bogus")), 0);
        assert_eq!(parse_window_check_stride(Some("1")), 1);
        assert_eq!(parse_window_check_stride(Some(" 64 ")), 64);

        let c = AtomicU64::new(0);
        assert!(!should_sample_check(0, &c));
        assert!(should_sample_check(1, &c));
        assert!(should_sample_check(1, &c));

        let c4 = AtomicU64::new(0);
        let hits: Vec<bool> = (0..8).map(|_| should_sample_check(4, &c4)).collect();
        assert_eq!(hits, vec![true, false, false, false, true, false, false, false]);
    }

    #[test]
    fn closure_summary_formats_all_reasons_and_records_nonzero_only() {
        let counts = [3, 5, 7, 11, 13, 17, 19, 23];
        let s = format_closure_counts(&counts);
        assert!(s.contains("hazard closures: 98 "));
        assert!(s.contains("uav_overlap=3"));
        assert!(s.contains("uav_unknown=5"));
        assert!(s.contains("store_draw=7"));
        assert!(s.contains("draw_after_dispatch=11"));
        assert!(s.contains("sync=13"));
        assert!(s.contains("copy_write=17"));
        assert!(s.contains("clear_resolve=19"));
        assert!(s.contains("dispatch_plain=23"));

        let before = closure_counts();
        record_closure(CloseReason::TitleSync, 0);
        assert_eq!(closure_counts(), before);
        record_closure(CloseReason::UavOverlap, 2);
        let after = closure_counts();
        assert_eq!(
            after[CloseReason::UavOverlap as usize],
            before[CloseReason::UavOverlap as usize] + 2
        );
        assert!(format_closures().contains("uav_overlap="));
    }

    #[test]
    fn segment_sync_mode_parsing_accepts_all_modes_and_rejects_unknown() {
        assert_eq!(parse_segment_sync(None), Ok(SegmentSync::Off));
        assert_eq!(parse_segment_sync(Some("")), Ok(SegmentSync::Off));
        assert_eq!(parse_segment_sync(Some("0")), Ok(SegmentSync::Off));
        assert_eq!(parse_segment_sync(Some(" off ")), Ok(SegmentSync::Off));
        assert_eq!(parse_segment_sync(Some("NONE")), Ok(SegmentSync::Off));
        assert_eq!(parse_segment_sync(Some("uav")), Ok(SegmentSync::Uav));
        assert_eq!(parse_segment_sync(Some(" UAV ")), Ok(SegmentSync::Uav));
        assert_eq!(parse_segment_sync(Some("state")), Ok(SegmentSync::State));
        assert_eq!(parse_segment_sync(Some("both")), Ok(SegmentSync::Both));
        assert_eq!(parse_segment_sync(Some("full")), Ok(SegmentSync::Full));
        assert_eq!(
            parse_segment_sync(Some("after_writes")),
            Ok(SegmentSync::AfterWrites)
        );
        assert_eq!(
            parse_segment_sync(Some("AFTER_WRITES")),
            Ok(SegmentSync::AfterWrites)
        );
        assert_eq!(parse_segment_sync(Some(" bogus ")), Err("bogus"));
    }

    #[test]
    fn decide_segment_sync_matches_each_mode_and_gates_on_skipped_inline() {
        // Non-skipped records (e.g. Segment { recorded: true } or Prelude draws) never fire.
        for mode in [
            SegmentSync::Off,
            SegmentSync::Uav,
            SegmentSync::State,
            SegmentSync::Both,
            SegmentSync::Full,
            SegmentSync::AfterWrites,
        ] {
            assert_eq!(
                decide_segment_sync(mode, false, true),
                SegmentSyncAction::default()
            );
            assert!(!decide_segment_sync(mode, false, true).any());
        }

        assert_eq!(
            decide_segment_sync(SegmentSync::Off, true, true),
            SegmentSyncAction::default()
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::Uav, true, false),
            SegmentSyncAction {
                uav_barrier: true,
                reset_state: false,
                full_clamp_emulation: false,
            }
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::State, true, false),
            SegmentSyncAction {
                uav_barrier: false,
                reset_state: true,
                full_clamp_emulation: false,
            }
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::Both, true, false),
            SegmentSyncAction {
                uav_barrier: true,
                reset_state: true,
                full_clamp_emulation: false,
            }
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::Full, true, false),
            SegmentSyncAction {
                uav_barrier: true,
                reset_state: true,
                full_clamp_emulation: true,
            }
        );
        // Targeted after_writes fires strictly when uav_dirty is true.
        assert_eq!(
            decide_segment_sync(SegmentSync::AfterWrites, true, false),
            SegmentSyncAction::default()
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::AfterWrites, true, true),
            SegmentSyncAction {
                uav_barrier: true,
                reset_state: false,
                full_clamp_emulation: false,
            }
        );
    }

    #[test]
    fn segment_sync_rate_formatting_uses_interval_delta_with_fallbacks() {
        // Before any frame is presented: 0.0/frame.
        assert_eq!(
            format_segment_sync_rate(SegmentSync::Uav, 42, 0, 0, 0),
            "segment sync (uav): 42 total (0.0/frame)"
        );
        // Same frame (delta_frames == 0): falls back to total / presented.
        assert_eq!(
            format_segment_sync_rate(SegmentSync::State, 300, 100, 10, 10),
            "segment sync (state): 300 total (30.0/frame)"
        );
        // Normal interval across frames: delta_syncs / delta_frames.
        assert_eq!(
            format_segment_sync_rate(SegmentSync::AfterWrites, 10_500, 5_500, 120, 100),
            "segment sync (after_writes): 10500 total (250.0/frame)"
        );

        // Stateful global counter + snapshot advance on frame progression.
        record_segment_sync();
        record_segment_sync();
        let line0 = format_segment_sync(SegmentSync::Uav, 0);
        assert!(line0.starts_with("segment sync (uav): "));
        assert!(line0.ends_with("(0.0/frame)"));
        let line1 = format_segment_sync(SegmentSync::Uav, 2);
        assert!(line1.contains("segment sync (uav): "));
        assert!(line1.ends_with("(1.0/frame)"));
        record_segment_sync();
        record_segment_sync();
        record_segment_sync();
        record_segment_sync();
        // Same frame (2): does not advance snapshot, falls back to total/2 = 3.0/frame.
        let line2 = format_segment_sync(SegmentSync::Uav, 2);
        assert!(line2.ends_with("(3.0/frame)"));
        // Next frame (4): delta is 4 syncs over 2 frames = 2.0/frame.
        let line3 = format_segment_sync(SegmentSync::Uav, 4);
        assert!(line3.ends_with("(2.0/frame)"));
    }
}
