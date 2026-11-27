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

/// Closes prelude gathering (`*prelude_closed = true`) and clears every open
/// mid-list segment pass, attributing any closed passes to `reason`.
///
/// Only commands that can modify GPU buffer memory mid-list (compute dispatches
/// when `VICTORY_SEGMENTS_ACROSS` is off, and store-bearing draws) should call
/// this.
pub(crate) fn close_prelude_and_segments<T>(
    prelude_closed: &mut bool,
    open: &mut Vec<T>,
    reason: CloseReason,
) -> usize {
    *prelude_closed = true;
    let n = open.len();
    if n > 0 {
        open.clear();
        record_closure(reason, n);
    }
    n
}

/// Closes every open mid-list segment pass for `reason` without modifying
/// prelude gathering (`gather.closed` stays untouched).
///
/// Returns `0` immediately when `segments_enabled` is false (segments off), so
/// barriers, syncs, clears, resolves, waits, deferred copies, read-backs, query
/// resolves, and deferred value writes never disable prelude gathering or take
/// hazard closures when `VICTORY_SEGMENTS_ACROSS` / `VICTORY_GATHER_SEGMENTS`
/// are off.
pub(crate) fn close_open_segments<T>(
    segments_enabled: bool,
    open: &mut Vec<T>,
    reason: CloseReason,
) -> usize {
    if !segments_enabled || open.is_empty() {
        return 0;
    }
    let n = open.len();
    open.clear();
    record_closure(reason, n);
    n
}

/// Closes only open mid-list segment passes that have outlived a compute
/// dispatch, leaving prelude gathering untouched. Returns `0` immediately when
/// `segments_enabled` is false.
pub(crate) fn close_dispatched_segments<T>(
    segments_enabled: bool,
    open: &mut Vec<T>,
    mut is_dispatched: impl FnMut(&T) -> bool,
    reason: CloseReason,
) -> usize {
    if !segments_enabled || open.is_empty() {
        return 0;
    }
    let before = open.len();
    open.retain(|p| !is_dispatched(p));
    let closed = before - open.len();
    record_closure(reason, closed);
    closed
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

/// Maximum mid-list GPU buffer copy destination ranges tracked for prelude
/// gathering before conservatively closing prelude gathering on a list.
pub(crate) const MAX_PRELUDE_COPIES: usize = 64;

/// Exact destination ranges written by mid-list GPU buffer copies
/// (`VICTORY_GPU_COPIES=1`) before prelude gathering closes on a list.
///
/// A prelude clamp runs at T=0 before the list begins, so:
/// - Indirect records gathered *before* a mid-list GPU copy see pre-copy bytes
///   (exact).
/// - Later indirect records whose argument bytes are disjoint from every prior
///   mid-list GPU copy destination cannot observe any copied byte and stay
///   eligible for prelude gathering.
/// - Later indirect records whose argument bytes overlap any prior mid-list GPU
///   copy destination (by shadow id, host resource pointer, or aliased title
///   virtual address) must not join the prelude and fall back to inline clamp
///   (or a post-copy segment pass) after `flush_copy_barriers()`.
#[derive(Default, Debug)]
pub(crate) struct PreludeCopyTaint {
    pub(crate) writes: Vec<BufferWrite>,
    pub(crate) overflowed: bool,
}

impl PreludeCopyTaint {
    /// Records one mid-list GPU copy destination range while prelude gathering
    /// is still open. On capacity overflow, conservatively closes prelude
    /// gathering (`*prelude_closed = true`).
    pub(crate) fn record(&mut self, prelude_closed: &mut bool, write: BufferWrite) {
        if *prelude_closed {
            return;
        }
        if self.writes.len() >= MAX_PRELUDE_COPIES {
            self.overflowed = true;
            *prelude_closed = true;
            return;
        }
        self.writes.push(write);
    }

    /// Returns `true` if `[offset, offset + stride)` in `(src_id, src_raw, src_span)`
    /// overlaps any prior mid-list GPU copy destination recorded on this list
    /// (or if copy tracking overflowed).
    pub(crate) fn overlaps(
        &self,
        src_id: u64,
        src_raw: usize,
        src_span: (u64, u64, u64),
        offset: u32,
        stride: u32,
    ) -> bool {
        if self.overflowed {
            return true;
        }
        if self.writes.is_empty() {
            return false;
        }
        let rs = u64::from(offset);
        let re = rs.saturating_add(u64::from(stride));
        if rs >= re {
            return false;
        }
        let (title_start, title_end, title_base_off) = src_span;
        for write in &self.writes {
            if (write.src_id != 0 && write.src_id == src_id)
                || (write.src_raw != 0 && write.src_raw == src_raw)
            {
                if rs < write.off_end && write.off_start < re {
                    return true;
                }
            } else if write.title_start < write.title_end && title_start < title_end {
                let lo = write.title_start.max(title_start);
                let hi = write.title_end.min(title_end);
                if lo < hi {
                    let ws = title_base_off.saturating_add(lo - title_start);
                    let we = title_base_off.saturating_add(hi - title_start);
                    if rs < we && ws < re {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn clear(&mut self) {
        self.writes.clear();
        self.overflowed = false;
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
    /// Legacy targeted mode: emit a global UAV barrier only when a UAV-writing
    /// dispatch or draw (by the original `cfb6bcc7` classifier) executed on
    /// this host list since the last global UAV barrier.
    AfterWrites,
    /// Precise targeted mode: emit a global UAV barrier when any classified
    /// memory-writing dispatch, draw, or runtime pass (including `Mimg` stores
    /// and atomics, GDS/append-consume, bindless/heap-indexed UAV access,
    /// unknown writers, and ambient/clamp/compare/stretch runtime passes) ran
    /// on this host list since the last global UAV barrier.
    Writes,
    /// Combines [`SegmentSync::Writes`] (targeted UAV barriers) with
    /// [`SegmentSync::State`] (always resetting `host_pipeline` and
    /// `host_roots[1]` on skipped inline clamps).
    WritesState,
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
            SegmentSync::Writes => "writes",
            SegmentSync::WritesState => "writes+state",
        }
    }

    /// Whether this mode tracks per-list write dirtiness (`uav_dirty`).
    pub(crate) fn tracks_writes(self) -> bool {
        matches!(
            self,
            SegmentSync::AfterWrites | SegmentSync::Writes | SegmentSync::WritesState
        )
    }

    /// Whether this mode uses the precise memory-write classifier (and runtime
    /// pass dirtying for unwaited clamps, compare, and upscale stretch) rather
    /// than the legacy `after_writes` classifier.
    pub(crate) fn uses_precise_writes(self) -> bool {
        matches!(self, SegmentSync::Writes | SegmentSync::WritesState)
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
    } else if trimmed.eq_ignore_ascii_case("writes") {
        Ok(SegmentSync::Writes)
    } else if trimmed.eq_ignore_ascii_case("writes+state")
        || trimmed.eq_ignore_ascii_case("state+writes")
    {
        Ok(SegmentSync::WritesState)
    } else {
        Err(trimmed)
    }
}

/// Primary category explaining why `uav_dirty` was set before a write-gated
/// segment sync emitted a global UAV barrier.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteReason {
    /// Buffer store/atomic (`Mubuf`/`Mtbuf`/`Smem`/`Flat`/`Global`), GDS /
    /// append-consume (`Ds`), or explicit root / 4-dword table UAV.
    BufferStore = 0,
    /// Texture/image store or atomic (`Mimg`), or explicit 8-dword table UAV.
    ImageStore = 1,
    /// Bindless or heap-indexed UAV access (`SLOT_MEMORY`, `root_indexed_views`,
    /// or compute `SLOT_STRIDES` without a decoded explicit store).
    Bindless = 2,
    /// Our own runtime GPU pass on the title list (ambient stand-in, unwaited
    /// inline indirect clamp, window-check compare, or upscale stretch).
    RuntimePass = 3,
    /// Conservative fallback: unbuilt/missing pipeline, absent XDAT native code,
    /// decode failure, unknown opcode in a memory/DS/SOP1 encoding, indirect
    /// jump (`s_setpc_b64`/`s_swappc_b64`), or `ResourceType::Other`.
    Unknown = 4,
}

impl WriteReason {
    pub(crate) const COUNT: usize = 5;
}

/// Bitmask of memory-write categories tracked per shader, pipeline, and host
/// command list. Stored in an `AtomicU8` on `HostList`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WriteFlags(u8);

impl WriteFlags {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const BUFFER_STORE: Self = Self(1 << (WriteReason::BufferStore as u8));
    pub(crate) const IMAGE_STORE: Self = Self(1 << (WriteReason::ImageStore as u8));
    pub(crate) const BINDLESS: Self = Self(1 << (WriteReason::Bindless as u8));
    pub(crate) const RUNTIME_PASS: Self = Self(1 << (WriteReason::RuntimePass as u8));
    pub(crate) const UNKNOWN: Self = Self(1 << (WriteReason::Unknown as u8));
    const ALL_MASK: u8 = (1 << WriteReason::COUNT) - 1;

    pub(crate) const fn bits(self) -> u8 {
        self.0
    }

    pub(crate) const fn from_bits_truncate(bits: u8) -> Self {
        Self(bits & Self::ALL_MASK)
    }

    pub(crate) const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub(crate) const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Picks one deterministic primary reason for diagnostic attribution when
    /// one or more write categories accumulated since the last global UAV
    /// barrier: `BufferStore > ImageStore > Bindless > RuntimePass > Unknown`.
    pub(crate) const fn primary_reason(self) -> Option<WriteReason> {
        if self.contains(Self::BUFFER_STORE) {
            Some(WriteReason::BufferStore)
        } else if self.contains(Self::IMAGE_STORE) {
            Some(WriteReason::ImageStore)
        } else if self.contains(Self::BINDLESS) {
            Some(WriteReason::Bindless)
        } else if self.contains(Self::RUNTIME_PASS) {
            Some(WriteReason::RuntimePass)
        } else if self.contains(Self::UNKNOWN) {
            Some(WriteReason::Unknown)
        } else {
            None
        }
    }
}

impl std::ops::BitOr for WriteFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for WriteFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Classifies the GFX10 native machine code of one shader program into
/// [`WriteFlags`].
///
/// Covers:
/// - `Mubuf`, `Mtbuf`, `Smem`, `Flat`, `Global` stores and atomics (excluding
///   thread-private `scratch` ops) -> `BUFFER_STORE`; unknown opcodes -> `UNKNOWN`.
/// - `Mimg` stores (`image_store*`) and atomics (`image_atomic_*`) -> `IMAGE_STORE`;
///   unknown opcodes -> `UNKNOWN`.
/// - `Ds` GDS operations (`w0` bit 17 set), `ds_append`, `ds_consume`,
///   `ds_ordered_count`, and `ds_gws*` -> `BUFFER_STORE`; unknown opcodes -> `UNKNOWN`.
///   Plain workgroup-local LDS ops (`gds == 0`) are not global writes.
/// - `Sop1` indirect jumps (`s_setpc_b64`, `s_swappc_b64`) or unknown opcodes -> `UNKNOWN`.
/// - Decode errors -> `UNKNOWN`.
pub(crate) fn classify_gfx10_writes(code: &[u8]) -> WriteFlags {
    classify_gfx10_writes_with(code, false)
}

/// [`classify_gfx10_writes`]; with `fetch_call` an `s_swappc_b64` is not
/// `UNKNOWN`: it is the vertex fetch call, which the translation drops (its
/// results arrive as inputs, `emit::lower`), so the host shader stores
/// nothing through it. Only for questions about what the host shader writes
/// (`page_writes`), not about the console program's control flow.
pub(crate) fn classify_gfx10_writes_with(code: &[u8], fetch_call: bool) -> WriteFlags {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(insts) = decode(code) else {
        return WriteFlags::UNKNOWN;
    };
    let mut flags = WriteFlags::NONE;
    for i in &insts {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => match name {
                None => flags |= WriteFlags::UNKNOWN,
                Some(n)
                    if (n.contains("store") || n.contains("atomic"))
                        && !n.contains("scratch") =>
                {
                    flags |= WriteFlags::BUFFER_STORE;
                }
                Some(_) => {}
            },
            Encoding::Mimg => match name {
                None => flags |= WriteFlags::UNKNOWN,
                Some(n) if n.contains("store") || n.contains("atomic") => {
                    flags |= WriteFlags::IMAGE_STORE;
                }
                Some(_) => {}
            },
            Encoding::Ds => match name {
                None => flags |= WriteFlags::UNKNOWN,
                Some(n) => {
                    let gds = i.words.first().is_some_and(|&w0| (w0 >> 17) & 1 != 0);
                    if gds
                        || matches!(n, "ds_append" | "ds_consume" | "ds_ordered_count")
                        || n.starts_with("ds_gws")
                    {
                        flags |= WriteFlags::BUFFER_STORE;
                    }
                }
            },
            Encoding::Sop1 => match name {
                Some("s_swappc_b64") if fetch_call => {}
                None | Some("s_setpc_b64" | "s_swappc_b64") => flags |= WriteFlags::UNKNOWN,
                Some(_) => {}
            },
            Encoding::Sop2
            | Encoding::Sopk
            | Encoding::Sopc
            | Encoding::Sopp
            | Encoding::Vop2
            | Encoding::Vop1
            | Encoding::Vopc
            | Encoding::Vop3
            | Encoding::Vop3p
            | Encoding::Vintrp
            | Encoding::Exp
            | Encoding::Scratch => {}
        }
    }
    flags
}

/// Pure per-stage metadata fed into [`classify_stage_writes`] and
/// [`classify_stage_writes_legacy`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageWriteMeta {
    /// Whether this stage belongs to a compute pipeline.
    pub(crate) compute: bool,
    /// Legacy buffer-only `Translated::stores` boolean (used solely by
    /// [`classify_stage_writes_legacy`] to preserve `after_writes` parity).
    pub(crate) legacy_stores: bool,
    /// Instruction-level write flags from [`classify_gfx10_writes`] (or
    /// `WriteFlags::UNKNOWN` when native programs are absent).
    pub(crate) code_writes: WriteFlags,
    /// Stage binds a non-fault root UAV (`slot != SLOT_FAULTS`).
    pub(crate) has_root_uav: bool,
    /// Stage declares a 4-dword (buffer) `ResourceType::Uav` in `UsedResource`.
    pub(crate) has_table_buffer_uav: bool,
    /// Stage declares an 8-dword (image/texture) `ResourceType::Uav` in `UsedResource`.
    pub(crate) has_table_image_uav: bool,
    /// Stage declares an unrecognized `ResourceType::Other(_)` in `UsedResource`.
    pub(crate) has_other_resource: bool,
    /// Stage accesses dynamically root-constant-indexed descriptor tables.
    pub(crate) has_root_indexed_views: bool,
    /// Stage binds `SLOT_STRIDES` (bindless heap buffer stride table).
    pub(crate) has_slot_strides: bool,
    /// Stage binds `SLOT_MEMORY` (raw 40-bit title memory access + `SLOT_FAULTS`).
    pub(crate) has_slot_memory: bool,
    /// Stage layout or user data references `RootType::ResourceHeap` (SM 6.6
    /// bindless resource heap, including bindless images without `SLOT_STRIDES`).
    pub(crate) has_resource_heap: bool,
}

/// Legacy `VICTORY_SEGMENT_SYNC=after_writes` classifier matching `cfb6bcc7`'s
/// `State::pipeline_writes_uav` boolean behavior exactly, while still attributing
/// a [`WriteFlags`] category for diagnostic counters.
pub(crate) fn classify_stage_writes_legacy(m: StageWriteMeta) -> WriteFlags {
    let mut flags = WriteFlags::NONE;
    if m.legacy_stores {
        if m.code_writes.contains(WriteFlags::BUFFER_STORE) {
            flags |= WriteFlags::BUFFER_STORE;
        } else {
            flags |= WriteFlags::UNKNOWN;
        }
    }
    if m.has_root_uav || m.has_table_buffer_uav {
        flags |= WriteFlags::BUFFER_STORE;
    }
    if m.has_table_image_uav {
        flags |= WriteFlags::IMAGE_STORE;
    }
    if !flags.is_empty() {
        return flags;
    }
    if m.compute && (m.has_root_indexed_views || m.has_slot_strides || m.has_slot_memory) {
        flags |= WriteFlags::BINDLESS;
    }
    flags
}

/// Precise `VICTORY_SEGMENT_SYNC=writes` / `writes+state` per-stage classifier.
///
/// Marks a stage as a writer when any of the following holds:
/// 1. GFX10 instructions include buffer/SMEM/flat/global stores or atomics,
///    `Mimg` image stores or atomics, GDS/append-consume/GWS ops, unknown
///    memory/DS/SOP1 opcodes, indirect jumps, decode errors, or absent native
///    code (`m.code_writes`).
/// 2. Explicit non-fault root UAV or `UsedResource` `ResourceType::Uav`
///    (4-dword -> `BUFFER_STORE`, 8-dword -> `IMAGE_STORE`), or unrecognized
///    `ResourceType::Other` -> `UNKNOWN`.
/// 3. Raw title memory (`SLOT_MEMORY`) or dynamically root-indexed descriptor
///    tables (`root_indexed_views`) on either compute or graphics -> `BINDLESS`.
/// 4. Compute pipelines using `SLOT_STRIDES` -> `BINDLESS` (strict superset of
///    `after_writes`).
/// 5. Any compute or graphics stage with `SLOT_STRIDES` or `ResourceHeap` that
///    emits a buffer/image store or atomic without static UAV declarations also
///    tags `BINDLESS`. Graphics stages with `SLOT_STRIDES`/`ResourceHeap` whose
///    decoded GFX10 code has zero store/atomic/GDS/unknown ops stay read-only.
pub(crate) fn classify_stage_writes(m: StageWriteMeta) -> WriteFlags {
    let mut flags = m.code_writes;
    if m.has_root_uav || m.has_table_buffer_uav {
        flags |= WriteFlags::BUFFER_STORE;
    }
    if m.has_table_image_uav {
        flags |= WriteFlags::IMAGE_STORE;
    }
    if m.has_other_resource {
        flags |= WriteFlags::UNKNOWN;
    }
    if m.has_slot_memory || m.has_root_indexed_views {
        flags |= WriteFlags::BINDLESS;
    }
    if m.compute && m.has_slot_strides {
        flags |= WriteFlags::BINDLESS;
    }
    let has_static_uav = m.has_root_uav || m.has_table_buffer_uav || m.has_table_image_uav;
    let has_decoded_write = m.code_writes.contains(WriteFlags::BUFFER_STORE)
        || m.code_writes.contains(WriteFlags::IMAGE_STORE);
    if !has_static_uav && (m.has_slot_strides || m.has_resource_heap) && has_decoded_write {
        flags |= WriteFlags::BINDLESS;
    }
    flags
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
        SegmentSync::AfterWrites | SegmentSync::Writes => SegmentSyncAction {
            uav_barrier: uav_dirty,
            ..Default::default()
        },
        SegmentSync::WritesState => SegmentSyncAction {
            uav_barrier: uav_dirty,
            reset_state: true,
            full_clamp_emulation: false,
        },
    }
}

/// Total sync actions inserted by `VICTORY_SEGMENT_SYNC` since process start.
static SEGMENT_SYNCS: AtomicU64 = AtomicU64::new(0);
/// Write-gated UAV barriers inserted since process start, split by the primary
/// [`WriteReason`] that set `uav_dirty`.
static SEGMENT_SYNC_REASONS: [AtomicU64; WriteReason::COUNT] =
    [const { AtomicU64::new(0) }; WriteReason::COUNT];
/// `(total_syncs, presented_frames)` at the previous `"segments so far"` log
/// line, for computing interval syncs/frame.
static SEGMENT_SYNCS_SNAP: Mutex<(u64, u64)> = Mutex::new((0, 0));

/// Counts one inserted segment sync action, plus its triggering [`WriteReason`]
/// when a write-gated global UAV barrier was emitted.
pub(crate) fn record_segment_sync(reason: Option<WriteReason>) {
    SEGMENT_SYNCS.fetch_add(1, Ordering::Relaxed);
    if let Some(r) = reason {
        SEGMENT_SYNC_REASONS[r as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Snapshot of write-gated segment sync reason counters in [`WriteReason`]
/// discriminant order.
pub(crate) fn segment_sync_reason_counts() -> [u64; WriteReason::COUNT] {
    std::array::from_fn(|i| SEGMENT_SYNC_REASONS[i].load(Ordering::Relaxed))
}

/// Formats inserted segment sync totals, interval per-frame rate, and (for
/// write-gated modes) the per-reason dirty split for the `"segments so far"`
/// log line.
pub(crate) fn format_segment_sync(mode: SegmentSync, presented: u64) -> String {
    let total = SEGMENT_SYNCS.load(Ordering::Relaxed);
    let reasons = segment_sync_reason_counts();
    let mut snap = SEGMENT_SYNCS_SNAP.lock().unwrap_or_else(|e| e.into_inner());
    let (prev_total, prev_presented) = *snap;
    let out = format_segment_sync_rate(mode, total, prev_total, presented, prev_presented, &reasons);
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
    reasons: &[u64; WriteReason::COUNT],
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
    let buf = reasons[WriteReason::BufferStore as usize];
    let img = reasons[WriteReason::ImageStore as usize];
    let bind = reasons[WriteReason::Bindless as usize];
    let rt = reasons[WriteReason::RuntimePass as usize];
    let unk = reasons[WriteReason::Unknown as usize];
    match mode {
        SegmentSync::AfterWrites | SegmentSync::Writes => format!(
            "segment sync ({}): {} total ({:.1}/frame; buffer_store={}, image_store={}, bindless={}, runtime_pass={}, unknown={})",
            mode.as_str(),
            total,
            per_frame,
            buf,
            img,
            bind,
            rt,
            unk,
        ),
        SegmentSync::WritesState => {
            let uav_total = buf + img + bind + rt + unk;
            format!(
                "segment sync ({}): {} total ({:.1}/frame; uav={}: buffer_store={}, image_store={}, bindless={}, runtime_pass={}, unknown={})",
                mode.as_str(),
                total,
                per_frame,
                uav_total,
                buf,
                img,
                bind,
                rt,
                unk,
            )
        }
        _ => format!(
            "segment sync ({}): {} total ({:.1}/frame)",
            mode.as_str(),
            total,
            per_frame,
        ),
    }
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
        assert_eq!(parse_segment_sync(Some("writes")), Ok(SegmentSync::Writes));
        assert_eq!(parse_segment_sync(Some(" WRITES ")), Ok(SegmentSync::Writes));
        assert_eq!(
            parse_segment_sync(Some("writes+state")),
            Ok(SegmentSync::WritesState)
        );
        assert_eq!(
            parse_segment_sync(Some("STATE+WRITES")),
            Ok(SegmentSync::WritesState)
        );
        assert_eq!(SegmentSync::Writes.as_str(), "writes");
        assert_eq!(SegmentSync::WritesState.as_str(), "writes+state");
        assert!(SegmentSync::AfterWrites.tracks_writes());
        assert!(!SegmentSync::AfterWrites.uses_precise_writes());
        assert!(SegmentSync::Writes.tracks_writes());
        assert!(SegmentSync::Writes.uses_precise_writes());
        assert!(SegmentSync::WritesState.tracks_writes());
        assert!(SegmentSync::WritesState.uses_precise_writes());
        assert!(!SegmentSync::Uav.tracks_writes());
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
            SegmentSync::Writes,
            SegmentSync::WritesState,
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
        // Targeted after_writes and writes fire strictly when uav_dirty is true.
        for mode in [SegmentSync::AfterWrites, SegmentSync::Writes] {
            assert_eq!(
                decide_segment_sync(mode, true, false),
                SegmentSyncAction::default()
            );
            assert_eq!(
                decide_segment_sync(mode, true, true),
                SegmentSyncAction {
                    uav_barrier: true,
                    reset_state: false,
                    full_clamp_emulation: false,
                }
            );
        }
        // writes+state always resets state on skipped inline clamps, and emits
        // a global UAV barrier only when uav_dirty is true.
        assert_eq!(
            decide_segment_sync(SegmentSync::WritesState, true, false),
            SegmentSyncAction {
                uav_barrier: false,
                reset_state: true,
                full_clamp_emulation: false,
            }
        );
        assert_eq!(
            decide_segment_sync(SegmentSync::WritesState, true, true),
            SegmentSyncAction {
                uav_barrier: true,
                reset_state: true,
                full_clamp_emulation: false,
            }
        );
    }

    #[test]
    fn segment_sync_rate_formatting_uses_interval_delta_with_fallbacks() {
        let zero = [0u64; WriteReason::COUNT];
        // Before any frame is presented: 0.0/frame.
        assert_eq!(
            format_segment_sync_rate(SegmentSync::Uav, 42, 0, 0, 0, &zero),
            "segment sync (uav): 42 total (0.0/frame)"
        );
        // Same frame (delta_frames == 0): falls back to total / presented.
        assert_eq!(
            format_segment_sync_rate(SegmentSync::State, 300, 100, 10, 10, &zero),
            "segment sync (state): 300 total (30.0/frame)"
        );
        // Write-gated modes include the 5-reason split.
        let split = [1000, 2500, 3000, 1500, 2500];
        assert_eq!(
            format_segment_sync_rate(SegmentSync::AfterWrites, 10_500, 5_500, 120, 100, &split),
            "segment sync (after_writes): 10500 total (250.0/frame; buffer_store=1000, image_store=2500, bindless=3000, runtime_pass=1500, unknown=2500)"
        );
        assert_eq!(
            format_segment_sync_rate(SegmentSync::Writes, 10_500, 5_500, 120, 100, &split),
            "segment sync (writes): 10500 total (250.0/frame; buffer_store=1000, image_store=2500, bindless=3000, runtime_pass=1500, unknown=2500)"
        );
        // Combined writes+state distinguishes total actions from UAV barriers.
        let ws_split = [10, 20, 30, 40, 5];
        assert_eq!(
            format_segment_sync_rate(SegmentSync::WritesState, 500, 100, 12, 10, &ws_split),
            "segment sync (writes+state): 500 total (200.0/frame; uav=105: buffer_store=10, image_store=20, bindless=30, runtime_pass=40, unknown=5)"
        );

        // Stateful global counters + snapshot advance on frame progression.
        let before_reasons = segment_sync_reason_counts();
        record_segment_sync(Some(WriteReason::ImageStore));
        record_segment_sync(Some(WriteReason::RuntimePass));
        let after_reasons = segment_sync_reason_counts();
        assert_eq!(
            after_reasons[WriteReason::ImageStore as usize],
            before_reasons[WriteReason::ImageStore as usize] + 1
        );
        assert_eq!(
            after_reasons[WriteReason::RuntimePass as usize],
            before_reasons[WriteReason::RuntimePass as usize] + 1
        );
        let line0 = format_segment_sync(SegmentSync::Uav, 0);
        assert!(line0.starts_with("segment sync (uav): "));
        assert!(line0.ends_with("(0.0/frame)"));
        let line1 = format_segment_sync(SegmentSync::Uav, 2);
        assert!(line1.contains("segment sync (uav): "));
        assert!(line1.ends_with("(1.0/frame)"));
        record_segment_sync(None);
        record_segment_sync(None);
        record_segment_sync(None);
        record_segment_sync(None);
        // Same frame (2): does not advance snapshot, falls back to total/2 = 3.0/frame.
        let line2 = format_segment_sync(SegmentSync::Uav, 2);
        assert!(line2.ends_with("(3.0/frame)"));
        // Next frame (4): delta is 4 syncs over 2 frames = 2.0/frame.
        let line3 = format_segment_sync(SegmentSync::Uav, 4);
        assert!(line3.ends_with("(2.0/frame)"));
    }

    fn gfx10_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn classify_gfx10_writes_covers_buffers_images_gds_scratch_and_unknowns() {
        const S_ENDPGM: u32 = 0xBF81_0000;

        // Read-only buffer/image/global/LDS/scratch/export program: no writes.
        let read_only = gfx10_bytes(&[
            0xE030_0000, 0, // MUBUF buffer_load_dword (op 0x0c)
            0xE800_0000, 0, // MTBUF tbuffer_load_format_x (op 0x00)
            0xF000_0000, 0, // MIMG image_load (op 0x00)
            0xF080_0000, 0, // MIMG image_sample (op 0x20)
            0xF420_0000, 0, // SMEM s_buffer_load_dword (op 0x08)
            0xF454_0000, 0, // SMEM s_scratch_store_dword (op 0x15, scratch ignored)
            0xDC30_8000, 0, // GLOBAL global_load_dword (seg=2, op 0x0c)
            0xDC70_4000, 0, // SCRATCH scratch_store_dword (seg=1, op 0x1c, scratch ignored)
            0xD834_0000, 0, // DS ds_write_b32 with gds=0 (workgroup-local LDS)
            0xF800_080F, 0, // EXP mrt0
            S_ENDPGM,
        ]);
        assert_eq!(classify_gfx10_writes(&read_only), WriteFlags::NONE);

        // Buffer / typed-buffer / SMEM / flat / global stores & atomics -> BUFFER_STORE.
        for words in [
            [0xE070_0000u32, 0], // MUBUF buffer_store_dword (op 0x1c)
            [0xE0C8_0000, 0],    // MUBUF buffer_atomic_add (op 0x32)
            [0xE804_0000, 0],    // MTBUF tbuffer_store_format_x (op 0x04)
            [0xF460_0000, 0],    // SMEM s_buffer_store_dword (op 0x18)
            [0xF608_0000, 0],    // SMEM s_atomic_add (op 0x82)
            [0xDC70_8000, 0],    // GLOBAL global_store_dword (seg=2, op 0x1c)
            [0xDCC8_0000, 0],    // FLAT flat_atomic_add (seg=0, op 0x32)
        ] {
            let code = gfx10_bytes(&[words[0], words[1], S_ENDPGM]);
            assert_eq!(
                classify_gfx10_writes(&code),
                WriteFlags::BUFFER_STORE,
                "expected BUFFER_STORE for {words:#010x?}"
            );
        }

        // MIMG image stores and atomics -> IMAGE_STORE.
        for words in [
            [0xF020_0000u32, 0], // MIMG image_store (op 0x08)
            [0xF024_0000, 0],    // MIMG image_store_mip (op 0x09)
            [0xF044_0000, 0],    // MIMG image_atomic_add (op 0x11)
            [0xF040_0000, 0],    // MIMG image_atomic_cmpswap (op 0x10)
        ] {
            let code = gfx10_bytes(&[words[0], words[1], S_ENDPGM]);
            assert_eq!(
                classify_gfx10_writes(&code),
                WriteFlags::IMAGE_STORE,
                "expected IMAGE_STORE for {words:#010x?}"
            );
        }

        // DS GDS / append / consume / ordered_count / GWS -> BUFFER_STORE.
        for words in [
            [0xD836_0000u32, 0], // DS ds_write_b32 with gds=1 (bit 17)
            [0xD8F8_0000, 0],    // DS ds_append (op 0x3e)
            [0xD8F4_0000, 0],    // DS ds_consume (op 0x3d)
            [0xD8FC_0000, 0],    // DS ds_ordered_count (op 0x3f)
            [0xD874_0000, 0],    // DS ds_gws_barrier (op 0x1d)
        ] {
            let code = gfx10_bytes(&[words[0], words[1], S_ENDPGM]);
            assert_eq!(
                classify_gfx10_writes(&code),
                WriteFlags::BUFFER_STORE,
                "expected BUFFER_STORE for DS/GDS op {words:#010x?}"
            );
        }

        // Unknown opcodes, indirect jumps, and decode errors -> UNKNOWN.
        let unknown_mimg = gfx10_bytes(&[0xF030_0000, 0, S_ENDPGM]); // MIMG op 0x0c (unlisted)
        assert_eq!(classify_gfx10_writes(&unknown_mimg), WriteFlags::UNKNOWN);
        let setpc = gfx10_bytes(&[0xBE80_2018, S_ENDPGM]); // SOP1 s_setpc_b64
        assert_eq!(classify_gfx10_writes(&setpc), WriteFlags::UNKNOWN);
        let swappc = gfx10_bytes(&[0xBE80_2118, S_ENDPGM]); // SOP1 s_swappc_b64
        assert_eq!(classify_gfx10_writes(&swappc), WriteFlags::UNKNOWN);
        assert_eq!(classify_gfx10_writes(&[0u8; 3]), WriteFlags::UNKNOWN);
    }

    #[test]
    fn stage_classification_separates_legacy_after_writes_from_precise_writes() {
        // 1. Read-only bindless mesh shader (SLOT_STRIDES + ResourceHeap, clean decode):
        // must remain barrier-free under both legacy and precise classifiers.
        let ro_mesh = StageWriteMeta {
            compute: false,
            has_slot_strides: true,
            has_resource_heap: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(ro_mesh), WriteFlags::NONE);
        assert_eq!(classify_stage_writes(ro_mesh), WriteFlags::NONE);

        // 2. Graphics shader writing a bindless texture UAV via Mimg image_store
        // (no static table UAV, no buffer store): missed by legacy, caught by precise.
        let gfx_bindless_img = StageWriteMeta {
            compute: false,
            legacy_stores: false,
            code_writes: WriteFlags::IMAGE_STORE,
            has_resource_heap: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(gfx_bindless_img), WriteFlags::NONE);
        let precise_img = classify_stage_writes(gfx_bindless_img);
        assert_eq!(precise_img, WriteFlags::IMAGE_STORE | WriteFlags::BINDLESS);
        assert_eq!(precise_img.primary_reason(), Some(WriteReason::ImageStore));

        // 3. Compute shader writing a bindless texture UAV via Mimg without SLOT_STRIDES:
        // missed by legacy, caught by precise.
        let cs_bindless_img = StageWriteMeta {
            compute: true,
            legacy_stores: false,
            code_writes: WriteFlags::IMAGE_STORE,
            has_resource_heap: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(cs_bindless_img), WriteFlags::NONE);
        assert_eq!(
            classify_stage_writes(cs_bindless_img),
            WriteFlags::IMAGE_STORE | WriteFlags::BINDLESS
        );

        // 4. Graphics shader with SLOT_MEMORY or root_indexed_views: missed by legacy,
        // counted as bindless writer by precise.
        let gfx_mem = StageWriteMeta {
            compute: false,
            has_slot_memory: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(gfx_mem), WriteFlags::NONE);
        assert_eq!(classify_stage_writes(gfx_mem), WriteFlags::BINDLESS);

        let gfx_riv = StageWriteMeta {
            compute: false,
            has_root_indexed_views: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(gfx_riv), WriteFlags::NONE);
        assert_eq!(classify_stage_writes(gfx_riv), WriteFlags::BINDLESS);

        // 5. Compute shader with SLOT_STRIDES (even without decoded stores):
        // caught as BINDLESS by both legacy and precise.
        let cs_strides = StageWriteMeta {
            compute: true,
            has_slot_strides: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes_legacy(cs_strides), WriteFlags::BINDLESS);
        assert_eq!(classify_stage_writes(cs_strides), WriteFlags::BINDLESS);

        // 6. Unrecognized ResourceType::Other -> UNKNOWN under precise.
        let other_res = StageWriteMeta {
            compute: false,
            has_other_resource: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes(other_res), WriteFlags::UNKNOWN);

        // 7. Unknown code write on a ResourceHeap shader keeps UNKNOWN (not Bindless).
        let unk_heap = StageWriteMeta {
            compute: false,
            code_writes: WriteFlags::UNKNOWN,
            has_resource_heap: true,
            ..Default::default()
        };
        assert_eq!(classify_stage_writes(unk_heap), WriteFlags::UNKNOWN);
        assert_eq!(
            classify_stage_writes(unk_heap).primary_reason(),
            Some(WriteReason::Unknown)
        );

        // 8. Priority order: BufferStore > ImageStore > Bindless > RuntimePass > Unknown.
        assert_eq!(
            (WriteFlags::UNKNOWN | WriteFlags::RUNTIME_PASS).primary_reason(),
            Some(WriteReason::RuntimePass)
        );
        assert_eq!(
            (WriteFlags::RUNTIME_PASS | WriteFlags::BINDLESS).primary_reason(),
            Some(WriteReason::Bindless)
        );
        assert_eq!(
            (WriteFlags::BINDLESS | WriteFlags::IMAGE_STORE).primary_reason(),
            Some(WriteReason::ImageStore)
        );
        assert_eq!(
            (WriteFlags::IMAGE_STORE | WriteFlags::BUFFER_STORE).primary_reason(),
            Some(WriteReason::BufferStore)
        );
        assert_eq!(WriteFlags::NONE.primary_reason(), None);
    }

    #[test]
    fn list_hazards_do_not_close_prelude_gathering_when_segments_off_or_before_dispatch() {
        // With segments off (VICTORY_SEGMENTS_ACROSS=0 / VICTORY_GATHER_SEGMENTS=0),
        // barriers, syncs, waits, deferred copies, read-backs, query resolves,
        // clears, resolves, and deferred value writes must never set
        // `prelude_closed` or record closures.
        let mut prelude_closed = false;
        let mut open: Vec<PassHazard> = Vec::new();
        let before = closure_counts();

        assert_eq!(close_open_segments(false, &mut open, CloseReason::TitleSync), 0);
        assert_eq!(close_open_segments(false, &mut open, CloseReason::CopyOrWrite), 0);
        assert_eq!(close_open_segments(false, &mut open, CloseReason::ClearOrResolve), 0);
        assert_eq!(
            close_dispatched_segments(false, &mut open, |p| p.dispatched, CloseReason::DrawAfterDispatch),
            0
        );
        assert!(!prelude_closed, "non-shader list commands must leave prelude gathering open");
        assert_eq!(closure_counts(), before);

        // Even with segments enabled, pre-dispatch list commands (no open
        // segment passes yet) must keep prelude gathering open.
        assert_eq!(close_open_segments(true, &mut open, CloseReason::TitleSync), 0);
        assert_eq!(close_open_segments(true, &mut open, CloseReason::CopyOrWrite), 0);
        assert_eq!(close_open_segments(true, &mut open, CloseReason::ClearOrResolve), 0);
        assert!(!prelude_closed, "pre-dispatch copies/writes/barriers must not disable prelude gathering");
        assert_eq!(closure_counts(), before);

        // Only a GPU-writing command (dispatch or store draw) closes prelude gathering.
        assert_eq!(
            close_prelude_and_segments(&mut prelude_closed, &mut open, CloseReason::StoreDraw),
            0
        );
        assert!(prelude_closed);
    }

    #[test]
    fn segment_hazard_closures_stay_active_when_segments_on() {
        let mut prelude_closed = true;
        let mut p1 = PassHazard::new(1, 0x100, (0x1000, 0x2000, 0), DISPATCH, 12);
        p1.mark_dispatched();
        let p2 = PassHazard::new(2, 0x200, (0x3000, 0x4000, 0), MESH, 12);
        let mut open = vec![p1, p2];

        // With segments off, close_dispatched_segments and close_open_segments are no-ops.
        assert_eq!(
            close_dispatched_segments(false, &mut open, |p| p.dispatched, CloseReason::DrawAfterDispatch),
            0
        );
        assert_eq!(close_open_segments(false, &mut open, CloseReason::CopyOrWrite), 0);
        assert_eq!(open.len(), 2);

        // With segments on, close_dispatched_segments closes only dispatched passes.
        let before = closure_counts();
        assert_eq!(
            close_dispatched_segments(true, &mut open, |p| p.dispatched, CloseReason::DrawAfterDispatch),
            1
        );
        assert_eq!(open.len(), 1);
        assert!(!open[0].dispatched);
        assert_eq!(
            closure_counts()[CloseReason::DrawAfterDispatch as usize],
            before[CloseReason::DrawAfterDispatch as usize] + 1
        );

        // With segments on, CopyOrWrite / TitleSync closes remaining open passes.
        assert_eq!(close_open_segments(true, &mut open, CloseReason::CopyOrWrite), 1);
        assert!(open.is_empty());
        assert_eq!(
            closure_counts()[CloseReason::CopyOrWrite as usize],
            before[CloseReason::CopyOrWrite as usize] + 1
        );

        // StoreDraw / DispatchPlain closes prelude and any open segment passes.
        open.push(PassHazard::new(3, 0x300, (0x5000, 0x6000, 0), MESH, 12));
        assert_eq!(
            close_prelude_and_segments(&mut prelude_closed, &mut open, CloseReason::StoreDraw),
            1
        );
        assert!(prelude_closed);
        assert!(open.is_empty());
        assert_eq!(
            closure_counts()[CloseReason::StoreDraw as usize],
            before[CloseReason::StoreDraw as usize] + 1
        );
    }

    #[test]
    fn prelude_copy_taint_blocks_only_overlapping_records_and_aliases() {
        let mut closed = false;
        let mut taint = PreludeCopyTaint::default();
        assert!(!taint.overlaps(10, 0x100, (0x10000, 0x20000, 0), 64, 16));

        // Mid-list GPU copy to shadow 10, bytes [0x400, 0xC00), title VA [0x10400, 0x10C00).
        taint.record(
            &mut closed,
            BufferWrite {
                src_id: 10,
                src_raw: 0x100,
                title_start: 0x10400,
                title_end: 0x10C00,
                off_start: 0x400,
                off_end: 0xC00,
            },
        );
        assert!(!closed, "single GPU copy must keep prelude gathering open");

        // Disjoint offset in the same shadow buffer stays eligible for prelude gathering.
        assert!(!taint.overlaps(10, 0x100, (0x10000, 0x20000, 0), 0x3F0, 16));
        assert!(!taint.overlaps(10, 0x100, (0x10000, 0x20000, 0), 0xC00, 16));
        // Completely unrelated shadow buffer stays eligible.
        assert!(!taint.overlaps(20, 0x200, (0x40000, 0x50000, 0), 0x400, 16));

        // Overlapping offset in the same shadow id is blocked.
        assert!(taint.overlaps(10, 0x999, (0x10000, 0x20000, 0), 0x3FC, 16));
        assert!(taint.overlaps(10, 0x999, (0x10000, 0x20000, 0), 0xBF0, 16));
        // Overlapping offset via shared host resource pointer (in-place heap alias) is blocked.
        assert!(taint.overlaps(99, 0x100, (0x80000, 0x90000, 0), 0x500, 12));
        // Overlapping title VA across a different shadow id/resource (with non-zero base offset) is blocked.
        assert!(taint.overlaps(30, 0x300, (0x10000, 0x20000, 0x100), 0x500, 16));
        assert!(!taint.overlaps(30, 0x300, (0x10000, 0x20000, 0x100), 0x4F0, 16));

        // Reset clears taint cleanly.
        taint.clear();
        assert!(!taint.overlaps(10, 0x100, (0x10000, 0x20000, 0), 0x500, 16));

        // Overflow closes prelude gathering conservatively.
        for i in 0..=MAX_PRELUDE_COPIES {
            taint.record(
                &mut closed,
                BufferWrite {
                    src_id: 100 + i as u64,
                    src_raw: 0x1000 + i,
                    title_start: 0x200000 + (i as u64) * 0x100,
                    title_end: 0x200000 + (i as u64) * 0x100 + 0x10,
                    off_start: 0,
                    off_end: 0x10,
                },
            );
        }
        assert!(closed);
        assert!(taint.overlaps(999, 0x9999, (0x900000, 0x910000, 0), 0, 16));
    }
}
