//! Page-level (4 KiB) per-flight GPU-write tracking (`VICTORY_PAGE_WRITES_TRACK=1`).
//!
//! Opt-in (off by default). Tracks per-flight GPU write sets at 4 KiB page
//! granularity from:
//! - exact GPU-side buffer copy destinations (`WriteSource::GpuCopy`),
//! - statically proven written table UAV bindings at their bound view range
//!   (`FirstElement` / `NumElements`, `WriteSource::TableUav`),
//! - root UAVs (`WriteSource::RootUav`) and `SLOT_MEMORY` (`WriteSource::SlotMemory`),
//!   falling back to whole-buffer spans when no narrower write range can be proven,
//!   counted by fallback source,
//! - texture read-back targets (`WriteSource::TextureBack`).
//!
//! Kept OS-independent so all page-set logic, flight-conflict narrowing, hot-spot
//! tracking, and GFX10 per-binding static UAV store analysis unit-test natively on
//! Linux hosts.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_shader::gfx10::{Encoding, decode};
use victory_shader::native::{NativeProgram, ResourceType, RootType};
use victory_shader::resource::{self, Address, Role, RootIndexedView, Site, Source};

use crate::segment_hazard::{WriteFlags, classify_gfx10_writes_with};

/// Granularity of per-flight GPU write tracking (4 KiB hardware/virtual page).
pub(crate) const WRITE_PAGE: usize = 4096;
const WRITE_PAGE_SHIFT: u32 = 12;

/// Minimum shadow size (1 MiB) for a full-buffer table UAV binding to be counted
/// as a whole-buffer fallback rather than an exact small-buffer write.
pub(crate) const WHOLE_TABLE_FALLBACK_MIN_BYTES: usize = 1 << 20;

/// Maximum distinct `(buffer_start, buffer_len, page_addr)` hot-spot entries
/// retained in [`HOT_OVERLAPS`] to bound memory in long runs.
const MAX_HOT_OVERLAPS: usize = 2048;

/// Pure parser for `VICTORY_PAGE_WRITES_TRACK`. Opt-in: only `"1"` enables it.
pub(crate) fn parse_enabled(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether `VICTORY_PAGE_WRITES_TRACK=1` is enabled for this process.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("VICTORY_PAGE_WRITES_TRACK").ok().as_deref());
        if on {
            tracing::info!(
                page_bytes = WRITE_PAGE,
                "page-level per-flight GPU-write tracking enabled (VICTORY_PAGE_WRITES_TRACK=1)"
            );
        }
        on
    })
}

/// Origin of a declared GPU write range.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WriteSource {
    /// Exact GPU-side `CopyBufferRegion` destination (`HostList::gpu_copy`).
    GpuCopy = 0,
    /// Bounded descriptor-table UAV (`FirstElement`/`NumElements`).
    TableUav = 1,
    /// Unsized root UAV descriptor (`draw.rs::root_uav`).
    RootUav = 2,
    /// Raw 40-bit title memory access (`memory.rs::ready` / `SLOT_MEMORY`).
    SlotMemory = 3,
    /// Texture read-back into title RAM (`texback`).
    TextureBack = 4,
    /// Any other / unspecified source.
    Other = 5,
}

impl WriteSource {
    pub(crate) const COUNT: usize = 6;
}

/// Why a GPU write declaration fell back to marking a whole buffer (or all UAVs
/// of a shader) instead of a narrower range.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FallbackSource {
    /// Unsized root UAV without a statically/runtime derivable write length.
    RootUav = 0,
    /// Raw 40-bit title memory access (`SLOT_MEMORY`, marks all numbered copies).
    SlotMemory = 1,
    /// Table UAV whose view covers an entire large buffer (`>= 1 MiB`), e.g. the
    /// 174 MiB shared heap bound whole for dynamic shader indexing.
    WholeTableUav = 2,
    /// Per-binding static UAV store analysis fell back conservatively (bindless
    /// `ResourceHeap`, dynamic table index, GDS/unknown op, or IR/track failure).
    ShaderFallback = 3,
}

impl FallbackSource {
    pub(crate) const COUNT: usize = 4;
}

/// Sorted, non-overlapping, coalesced half-open 4 KiB page intervals
/// `[first_page, end_page)` covering title virtual addresses
/// `[first_page * 4096, end_page * 4096)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PageSet {
    intervals: Vec<(usize, usize)>,
}

impl PageSet {
    pub(crate) const fn new() -> Self {
        Self {
            intervals: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    #[inline]
    pub(crate) fn interval_count(&self) -> usize {
        self.intervals.len()
    }

    /// Total number of distinct 4 KiB pages contained in this set.
    pub(crate) fn page_count(&self) -> usize {
        self.intervals.iter().map(|&(a, b)| b - a).sum()
    }

    #[inline]
    pub(crate) fn as_intervals(&self) -> &[(usize, usize)] {
        &self.intervals
    }

    /// Inserts all 4 KiB pages intersecting the half-open byte range `[from, to)`.
    pub(crate) fn insert_bytes(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let p0 = from >> WRITE_PAGE_SHIFT;
        let p1 = to.div_ceil(WRITE_PAGE);
        self.insert_pages(p0, p1);
    }

    /// Inserts the half-open 4 KiB page interval `[p0, p1)`, coalescing any
    /// overlapping or immediately adjacent intervals.
    pub(crate) fn insert_pages(&mut self, mut p0: usize, mut p1: usize) {
        if p0 >= p1 {
            return;
        }
        // First interval whose end >= p0 (touches or overlaps from the left).
        let first = self.intervals.partition_point(|&(_, e)| e < p0);
        let mut last = first;
        while last < self.intervals.len() && self.intervals[last].0 <= p1 {
            p0 = p0.min(self.intervals[last].0);
            p1 = p1.max(self.intervals[last].1);
            last += 1;
        }
        if first == last {
            self.intervals.insert(first, (p0, p1));
        } else {
            self.intervals[first] = (p0, p1);
            if last > first + 1 {
                self.intervals.drain(first + 1..last);
            }
        }
    }

    /// Unions all page intervals from `other` into `self`.
    pub(crate) fn extend_from(&mut self, other: &PageSet) {
        for &(p0, p1) in &other.intervals {
            self.insert_pages(p0, p1);
        }
    }

    /// Returns true if any 4 KiB page intersecting `[from, to)` is in `self`.
    #[inline]
    pub(crate) fn overlaps_bytes(&self, from: usize, to: usize) -> bool {
        if from >= to || self.intervals.is_empty() {
            return false;
        }
        self.overlaps_pages(from >> WRITE_PAGE_SHIFT, to.div_ceil(WRITE_PAGE))
    }

    /// Returns true if `[p0, p1)` overlaps any page interval in `self`.
    #[inline]
    pub(crate) fn overlaps_pages(&self, p0: usize, p1: usize) -> bool {
        if p0 >= p1 || self.intervals.is_empty() {
            return false;
        }
        let idx = self.intervals.partition_point(|&(_, e)| e <= p0);
        self.intervals.get(idx).is_some_and(|&(s, _)| s < p1)
    }

    /// Returns true if any 4 KiB page is shared between `self` and `other`.
    pub(crate) fn overlaps_set(&self, other: &PageSet) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < self.intervals.len() && j < other.intervals.len() {
            let (a0, a1) = self.intervals[i];
            let (b0, b1) = other.intervals[j];
            if a0 < b1 && b0 < a1 {
                return true;
            }
            if a1 <= b0 {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }

    /// Returns the intersection of `self` with byte range `[from, to)`, clamped
    /// to `[from, to)` as sorted disjoint byte intervals `(lo, hi)`.
    pub(crate) fn intersect_bytes(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if from >= to || self.intervals.is_empty() {
            return Vec::new();
        }
        let p0 = from >> WRITE_PAGE_SHIFT;
        let p1 = to.div_ceil(WRITE_PAGE);
        let mut idx = self.intervals.partition_point(|&(_, e)| e <= p0);
        let mut out = Vec::new();
        while let Some(&(s, e)) = self.intervals.get(idx) {
            if s >= p1 {
                break;
            }
            let lo = s.saturating_mul(WRITE_PAGE).max(from);
            let hi = e.saturating_mul(WRITE_PAGE).min(to);
            if lo < hi {
                out.push((lo, hi));
            }
            idx += 1;
        }
        out
    }
}

/// Inserts `[from, to)` into a sorted, disjoint byte-range list, coalescing
/// overlapping or immediately adjacent spans (WITHOUT merging across gaps).
pub(crate) fn insert_byte_range(ranges: &mut Vec<(usize, usize)>, mut from: usize, mut to: usize) {
    if from >= to {
        return;
    }
    let first = ranges.partition_point(|&(_, e)| e < from);
    let mut last = first;
    while last < ranges.len() && ranges[last].0 <= to {
        from = from.min(ranges[last].0);
        to = to.max(ranges[last].1);
        last += 1;
    }
    if first == last {
        ranges.insert(first, (from, to));
    } else {
        ranges[first] = (from, to);
        if last > first + 1 {
            ranges.drain(first + 1..last);
        }
    }
}

/// Per-flight GPU write set recorded on `Flight` and in `Line::in_hand_writes`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlightWriteSet {
    /// Monotonic submission number (`Flight::number`).
    pub(crate) flight_number: u64,
    /// Host fence value signalled behind this flight (`Flight::fence`).
    pub(crate) fence: u64,
    /// All 4 KiB title-memory pages this flight may write (across GPU copies,
    /// written table/root UAVs, `SLOT_MEMORY`, and texture readbacks).
    pub(crate) pages: PageSet,
}

impl FlightWriteSet {
    pub(crate) fn new(flight_number: u64, fence: u64) -> Self {
        Self {
            flight_number,
            fence,
            pages: PageSet::new(),
        }
    }

    pub(crate) fn record_write_sourced(&mut self, from: usize, to: usize, source: WriteSource) {
        if from >= to {
            return;
        }
        self.pages.insert_bytes(from, to);
        note_write_source(source);
    }

    #[cfg(test)]
    pub(crate) fn record_write(&mut self, from: usize, to: usize) {
        self.record_write_sourced(from, to, WriteSource::Other);
    }
}

/// Result of resolving which in-flight submissions conflict with a set of
/// CPU-written / refreshed pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConflictPlan {
    /// Highest `flight_number` among the flights whose write set overlaps the
    /// query. Because `victory-relay` lands flights strictly in FIFO submission
    /// order, waiting until `line.landed_flight >= target_flight_number` lands
    /// every conflicting flight while letting later non-conflicting flights
    /// remain in flight on the GPU.
    pub(crate) target_flight_number: u64,
    /// Highest `fence` among the conflicting flights.
    pub(crate) target_fence: u64,
    /// Number of distinct in-flight submissions that overlapped the query.
    pub(crate) conflicting_count: usize,
    /// Total in-flight submissions inspected.
    pub(crate) total_flights: usize,
}

/// Finds the narrowest set of in-flight submissions whose 4 KiB write pages
/// overlap any byte range in `query_ranges`, along with how many newer flights
/// can remain flying past `target_flight_number`.
#[cfg(test)]
pub(crate) fn conflicting_flights<'a>(
    flights: impl IntoIterator<Item = &'a FlightWriteSet>,
    query_ranges: &[(usize, usize)],
) -> Option<(ConflictPlan, usize)> {
    let mut query_pages = PageSet::new();
    for &(from, to) in query_ranges {
        query_pages.insert_bytes(from, to);
    }
    conflicting_flights_for_pages(flights, &query_pages)
}

/// Finds the narrowest set of in-flight submissions whose 4 KiB write pages
/// overlap `query_pages`. Returns `(plan, newer_flights_left_flying)`.
pub(crate) fn conflicting_flights_for_pages<'a>(
    flights: impl IntoIterator<Item = &'a FlightWriteSet>,
    query_pages: &PageSet,
) -> Option<(ConflictPlan, usize)> {
    if query_pages.is_empty() {
        return None;
    }
    let mut total_flights = 0usize;
    let mut conflicting_count = 0usize;
    let mut target_flight_number = 0u64;
    let mut target_fence = 0u64;
    let mut all_numbers = Vec::new();
    for flight in flights {
        total_flights += 1;
        all_numbers.push(flight.flight_number);
        if flight.pages.overlaps_set(query_pages) {
            conflicting_count += 1;
            if flight.flight_number >= target_flight_number {
                target_flight_number = flight.flight_number;
                target_fence = target_fence.max(flight.fence);
            }
        }
    }
    if conflicting_count == 0 {
        return None;
    }
    let left_flying = all_numbers
        .into_iter()
        .filter(|&n| n > target_flight_number)
        .count();
    Some((
        ConflictPlan {
            target_flight_number,
            target_fence,
            conflicting_count,
            total_flights,
        },
        left_flying,
    ))
}

/// Why static per-binding UAV store analysis fell back conservatively to
/// marking all UAV bindings on a shader as potentially written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShaderFallbackReason {
    NoNativePrograms,
    DecodeFailed,
    UnknownOrIndirectOp,
    GdsOrAppendOp,
    IrBuildFailed,
    ResourceTrackFailed,
    UntrackedStoreSite,
    UntrackedDescriptorLoad,
    ResourceHeapStore,
    UnknownRootStore,
}

/// Per-binding static buffer-write classification for a translated console
/// shader stage (computed from GFX10 native programs without modifying
/// `victory-shader` or `shader_cache.rs`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BufferWriteBindings {
    /// When `Some`, analysis could not prove a closed set of written bindings:
    /// every table UAV, root UAV, and `SLOT_MEMORY` binding on this stage must
    /// conservatively be treated as written.
    pub(crate) fallback: Option<ShaderFallbackReason>,
    /// Exact `(root_slot, table_offset_dwords)` table UAV bindings targeted by
    /// at least one buffer store or atomic instruction.
    pub(crate) table_uavs: Vec<(u8, u32)>,
    /// Table root slots accessed via a dynamically computed offset in a buffer
    /// store or atomic (e.g. descriptor array or `RootIndexedView`). Every UAV
    /// binding in these table slots is treated as written.
    pub(crate) dynamic_table_slots: Vec<u8>,
    /// Root UAV parameter slots (`RootType::Descriptor`) targeted by at least
    /// one buffer store or atomic instruction.
    pub(crate) root_uavs: Vec<u8>,
    /// True if any buffer store or atomic targets raw 40-bit title memory
    /// (`resource::MEMORY` / `SLOT_MEMORY`).
    pub(crate) writes_memory: bool,
    /// Buffer stores or atomics through a descriptor picked from a table at a
    /// byte offset the draw knows (`table base + byte_offset + (root constant
    /// << shift)`, [`RootIndexedView`]): only the descriptor the draw selects
    /// is written, not every UAV of the table (with [`s2b`]; off, they fold
    /// back into [`Self::dynamic_table_slots`]).
    pub(crate) root_indexed: Vec<RootIndexedView>,
}

impl BufferWriteBindings {
    pub(crate) fn conservative(reason: ShaderFallbackReason) -> Self {
        Self {
            fallback: Some(reason),
            ..Self::default()
        }
    }

    /// True if table UAV `(slot, table_offset_dwords)` may be written by this stage.
    pub(crate) fn table_uav_written(&self, slot: u8, table_offset_dwords: u32) -> bool {
        self.fallback.is_some()
            || self.dynamic_table_slots.contains(&slot)
            || self.table_uavs.contains(&(slot, table_offset_dwords))
    }

    /// True if a root-indexed view dynamically selected from `table_slot` may be written.
    pub(crate) fn root_indexed_table_written(&self, table_slot: u8) -> bool {
        self.fallback.is_some() || self.dynamic_table_slots.contains(&table_slot)
    }

    /// True if root UAV parameter `slot` may be written by this stage.
    pub(crate) fn root_uav_written(&self, slot: u8) -> bool {
        self.fallback.is_some() || self.root_uavs.contains(&slot)
    }

    /// True if raw 40-bit title memory (`SLOT_MEMORY`) may be written by this stage.
    pub(crate) fn memory_written(&self) -> bool {
        self.fallback.is_some() || self.writes_memory
    }

    /// True if this stage can write any buffer memory at all.
    pub(crate) fn any_buffer_write(&self) -> bool {
        self.fallback.is_some()
            || !self.table_uavs.is_empty()
            || !self.dynamic_table_slots.is_empty()
            || !self.root_uavs.is_empty()
            || self.writes_memory
            || !self.root_indexed.is_empty()
    }

    /// The written root-indexed descriptors as one draw selects them, given
    /// the draw's root constants (`constant(slot, dword)`).
    pub(crate) fn bind<'a>(&'a self, constant: impl Fn(u8, u32) -> u32) -> BindWrites<'a> {
        let indexed = self
            .root_indexed
            .iter()
            .map(|v| {
                let c = constant(v.constant_slot, v.constant_dword);
                let byte = v.byte_offset.wrapping_add(c.wrapping_shl(u32::from(v.shift)));
                (v.table_slot, (byte % 32 == 0).then_some(byte / 32))
            })
            .collect();
        BindWrites { b: self, indexed }
    }

    /// True if every dynamically indexed store goes through a root-indexed
    /// view (census only).
    #[cfg(test)]
    pub(crate) fn root_indexed_dynamic_only(&self) -> bool {
        self.dynamic_table_slots.is_empty() && !self.root_indexed.is_empty()
    }

    fn merge_from(&mut self, other: BufferWriteBindings) {
        if self.fallback.is_none() {
            self.fallback = other.fallback;
        }
        for entry in other.table_uavs {
            if !self.table_uavs.contains(&entry) {
                self.table_uavs.push(entry);
            }
        }
        for slot in other.dynamic_table_slots {
            if !self.dynamic_table_slots.contains(&slot) {
                self.dynamic_table_slots.push(slot);
            }
        }
        for slot in other.root_uavs {
            if !self.root_uavs.contains(&slot) {
                self.root_uavs.push(slot);
            }
        }
        for view in other.root_indexed {
            if !self.root_indexed.contains(&view) {
                self.root_indexed.push(view);
            }
        }
        self.writes_memory |= other.writes_memory;
    }
}

/// Where a table UAV binding of a draw sits: a `used` entry at a dword
/// offset in its table, or a descriptor a root-indexed view selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TableAt {
    Entry(u32),
    Selected(u32),
}

/// [`BufferWriteBindings`] of one stage as one draw binds it: its written
/// root-indexed descriptors evaluated with the draw's root constants.
#[derive(Clone, Debug)]
pub(crate) struct BindWrites<'a> {
    pub(crate) b: &'a BufferWriteBindings,
    /// `(table slot, descriptor index)`; `None` when the evaluated byte
    /// offset is not on a 32-byte descriptor (the whole table then counts).
    pub(crate) indexed: Vec<(u8, Option<u32>)>,
}

impl<'a> BindWrites<'a> {
    /// These bindings with every written root-indexed descriptor of a table
    /// slot `whole(slot)` picks counted as the whole table: for tables bound
    /// from the title's own slots, where the selected descriptor itself is
    /// not declared, so its entries stay as conservative as in S2.
    pub(crate) fn with_whole_slots(&self, whole: impl Fn(u8) -> bool) -> BindWrites<'a> {
        BindWrites {
            b: self.b,
            indexed: self
                .indexed
                .iter()
                .map(|&(s, k)| (s, if whole(s) { None } else { k }))
                .collect(),
        }
    }

    fn indexed_hits(&self, slot: u8, index: u32) -> bool {
        self.indexed
            .iter()
            .any(|&(s, k)| s == slot && k.is_none_or(|k| k == index))
    }

    /// True if the table UAV binding at `at` in table `slot` may be written.
    pub(crate) fn table_written(&self, slot: u8, at: TableAt) -> bool {
        match at {
            TableAt::Entry(off) => {
                self.b.table_uav_written(slot, off) || self.indexed_hits(slot, off / 8)
            }
            TableAt::Selected(k) => {
                self.b.root_indexed_table_written(slot)
                    || self.b.table_uavs.contains(&(slot, k.saturating_mul(8)))
                    || self.indexed_hits(slot, k)
            }
        }
    }
}

/// The S2b narrowings of the static analysis (`VICTORY_S2B`; default on,
/// `0` gives the S2 analysis back): root-indexed stores mark only the
/// descriptor the draw selects, and a vertex fetch call (`s_swappc_b64`,
/// dropped by the translation) no longer makes a stage conservative.
pub(crate) fn s2b() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on(std::env::var("VICTORY_S2B").ok().as_deref()))
}

/// Pure parser for a default-on switch: anything but `0` / `off` is on.
pub(crate) fn parse_default_on(val: Option<&str>) -> bool {
    !matches!(val.map(str::trim), Some("0" | "off"))
}

/// Analyzes all native programs in a shader container and returns the merged
/// per-binding buffer-write classification.
pub(crate) fn analyze_programs_buffer_writes(programs: &[NativeProgram]) -> BufferWriteBindings {
    analyze_programs_buffer_writes_with(programs, s2b())
}

/// [`analyze_programs_buffer_writes`] with the S2b narrowings chosen.
pub(crate) fn analyze_programs_buffer_writes_with(
    programs: &[NativeProgram],
    narrow_indexed: bool,
) -> BufferWriteBindings {
    if programs.is_empty() {
        return BufferWriteBindings::conservative(ShaderFallbackReason::NoNativePrograms);
    }
    let mut merged = BufferWriteBindings::default();
    for p in programs {
        merged.merge_from(analyze_program_buffer_writes_with(p, narrow_indexed));
        if merged.fallback.is_some() {
            break;
        }
    }
    merged.table_uavs.sort_unstable();
    merged.dynamic_table_slots.sort_unstable();
    merged.root_uavs.sort_unstable();
    merged
}

/// Analyzes one GFX10 [`NativeProgram`] to determine which table UAVs, root
/// UAVs, and raw-memory targets can receive buffer stores or atomics.
///
/// Soundness invariants:
/// - Any decode error, unknown memory/DS/SOP1 opcode, indirect jump
///   (`s_setpc_b64`; `s_swappc_b64` too unless it is excused as the vertex
///   fetch call the translation drops, [`s2b`]), GDS/append/consume/GWS op, IR build
///   failure, resource tracking failure, untracked store site, or `ResourceHeap`
///   bindless store conservatively returns `fallback: Some(...)`.
/// - Pure reads and image-only stores (`Mimg` only, zero `BUFFER_STORE` and
///   zero `UNKNOWN` in [`classify_gfx10_writes`]) return an empty
///   [`BufferWriteBindings`] with `fallback: None`.
pub(crate) fn analyze_program_buffer_writes(program: &NativeProgram) -> BufferWriteBindings {
    analyze_program_buffer_writes_with(program, true)
}

/// [`analyze_program_buffer_writes`]; `narrow_indexed` false (S2) keeps
/// root-indexed stores as whole dynamic table slots and a fetch call
/// conservative.
pub(crate) fn analyze_program_buffer_writes_with(
    program: &NativeProgram,
    narrow_indexed: bool,
) -> BufferWriteBindings {
    let flags = classify_gfx10_writes_with(&program.code, narrow_indexed);
    if flags.contains(WriteFlags::UNKNOWN) {
        return BufferWriteBindings::conservative(ShaderFallbackReason::UnknownOrIndirectOp);
    }
    if !flags.contains(WriteFlags::BUFFER_STORE) {
        // Statically proven: zero buffer/flat/global/smem/GDS stores or atomics
        // and zero unknown/indirect instructions (may still store images).
        return BufferWriteBindings::default();
    }
    let Ok(insts) = decode(&program.code) else {
        return BufferWriteBindings::conservative(ShaderFallbackReason::DecodeFailed);
    };
    for i in &insts {
        if i.encoding == Encoding::Ds {
            let gds = i.words.first().is_some_and(|&w0| (w0 >> 17) & 1 != 0);
            let name = i.name();
            if name.is_none()
                || gds
                || name.is_some_and(|n| {
                    matches!(n, "ds_append" | "ds_consume" | "ds_ordered_count")
                        || n.starts_with("ds_gws")
                })
            {
                return BufferWriteBindings::conservative(ShaderFallbackReason::GdsOrAppendOp);
            }
        }
    }

    let ir_prog = match victory_shader::spill::build(program) {
        Ok(p) => p,
        Err(_) => match victory_shader::ir::with_shared_slots(|| {
            victory_shader::spill::build(program)
        }) {
            Ok(p) => p,
            Err(_) => {
                return BufferWriteBindings::conservative(ShaderFallbackReason::IrBuildFailed);
            }
        },
    };
    let st = victory_shader::structure::structure(&ir_prog).ok();
    let Ok(res) = resource::track(&ir_prog, &program.layout, program.stage, st.as_ref()) else {
        return BufferWriteBindings::conservative(ShaderFallbackReason::ResourceTrackFailed);
    };

    let scalar_map: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let indexed_map: HashMap<Site, RootIndexedView> = if narrow_indexed {
        res.root_indexed_sites.iter().copied().collect()
    } else {
        HashMap::new()
    };
    let mut desc_map: HashMap<Site, Vec<&Source>> = HashMap::new();
    for d in &res.descriptors {
        if d.role == Role::Resource {
            desc_map.entry(d.site).or_default().push(&d.source);
        }
    }

    let mut out = BufferWriteBindings::default();
    for (b, block) in ir_prog.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            let name = inst.name();
            let enc = inst.machine.encoding;
            let is_buf_store = match enc {
                Encoding::Mubuf | Encoding::Mtbuf => {
                    (name.contains("store") || name.contains("atomic")) && !name.contains("scratch")
                }
                Encoding::Smem => name.contains("store") || name.contains("atomic"),
                Encoding::Flat | Encoding::Global => {
                    (name.contains("store") || name.contains("atomic")) && !name.contains("scratch")
                }
                _ => false,
            };
            if !is_buf_store {
                continue;
            }
            let uses_descriptor = matches!(enc, Encoding::Mubuf | Encoding::Mtbuf)
                || (enc == Encoding::Smem && name.starts_with("s_buffer_"));
            if uses_descriptor {
                let Some(sources) = desc_map.get(&site) else {
                    return BufferWriteBindings::conservative(
                        ShaderFallbackReason::UntrackedStoreSite,
                    );
                };
                // One descriptor, loaded directly from a table at an offset
                // the draw evaluates: only the selected descriptor is written.
                if let ([Source::Loaded { .. }], Some(view)) =
                    (sources.as_slice(), indexed_map.get(&site))
                {
                    out.root_indexed.push(*view);
                    continue;
                }
                for src in sources {
                    for leaf in src.leaves() {
                        if let Err(reason) = record_source_write(
                            program,
                            &scalar_map,
                            leaf,
                            &mut out,
                        ) {
                            return BufferWriteBindings::conservative(reason);
                        }
                    }
                }
            } else {
                let Some(&addr) = scalar_map.get(&site) else {
                    return BufferWriteBindings::conservative(
                        ShaderFallbackReason::UntrackedStoreSite,
                    );
                };
                if let Err(reason) = record_address_write(program, addr, 0, &mut out) {
                    return BufferWriteBindings::conservative(reason);
                }
            }
        }
    }
    out.table_uavs.sort_unstable();
    out.table_uavs.dedup();
    out.dynamic_table_slots.sort_unstable();
    out.dynamic_table_slots.dedup();
    out.root_uavs.sort_unstable();
    out.root_uavs.dedup();
    out.root_indexed.dedup();
    out
}

fn record_source_write(
    program: &NativeProgram,
    scalar_map: &HashMap<Site, Address>,
    leaf: &Source,
    out: &mut BufferWriteBindings,
) -> Result<(), ShaderFallbackReason> {
    match leaf {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            let Some(&addr) = scalar_map.get(load) else {
                return Err(ShaderFallbackReason::UntrackedDescriptorLoad);
            };
            // A descriptor loaded from raw title memory (`resource::MEMORY`)
            // could alias any buffer, not only `SLOT_MEMORY`: fall back
            // conservatively instead of marking only `writes_memory`.
            if addr.param == resource::MEMORY {
                return Err(ShaderFallbackReason::UnknownRootStore);
            }
            record_address_write(program, addr, u32::from(*first), out)
        }
        Source::Built { address, .. } => record_address_write(program, *address, 0, out),
        Source::Constant(_) => Err(ShaderFallbackReason::UnknownRootStore),
        Source::Phi { .. }
        | Source::Select { .. }
        | Source::Lanes { .. }
        | Source::LanePhi { .. } => {
            // `Source::leaves()` already flattened all composite sources.
            Err(ShaderFallbackReason::UnknownRootStore)
        }
    }
}

fn record_address_write(
    program: &NativeProgram,
    addr: Address,
    first_dword: u32,
    out: &mut BufferWriteBindings,
) -> Result<(), ShaderFallbackReason> {
    if addr.param == resource::MEMORY {
        out.writes_memory = true;
        return Ok(());
    }
    let Some(rp) = program.layout.get(addr.param) else {
        return Err(ShaderFallbackReason::UnknownRootStore);
    };
    match rp.root {
        RootType::Table => {
            if addr.dynamic.is_some() || addr.offset % 4 != 0 {
                out.dynamic_table_slots.push(rp.slot);
                return Ok(());
            }
            let dword = (addr.offset / 4).saturating_add(first_dword);
            let matched = program
                .used
                .iter()
                .filter(|u| {
                    u.root == RootType::Table
                        && u.user_data == rp.user_data
                        && u.table_offset_dwords <= dword
                })
                .max_by_key(|u| u.table_offset_dwords);
            match matched {
                Some(u)
                    if u.kind == ResourceType::Uav
                        && (u.dwords == 0
                            || dword < u.table_offset_dwords.saturating_add(u32::from(u.dwords))) =>
                {
                    out.table_uavs.push((u.slot, u.table_offset_dwords));
                }
                _ => {
                    // Descriptor offset did not match a single static table UAV
                    // entry (e.g. indexed beyond declared entry or aliased):
                    // mark the entire table slot conservatively.
                    out.dynamic_table_slots.push(rp.slot);
                }
            }
            Ok(())
        }
        RootType::Descriptor => {
            out.root_uavs.push(rp.slot);
            Ok(())
        }
        RootType::ResourceHeap => Err(ShaderFallbackReason::ResourceHeapStore),
        _ => Err(ShaderFallbackReason::UnknownRootStore),
    }
}

/// Per-5 s interval counters for `VICTORY_PAGE_WRITES_TRACK=1`.
///
/// Layout:
/// - `[0]` CPU writes checked (refreshed shadow ranges / dirty watch checks)
/// - `[1]` overlapping a GPU-written 4 KiB page
/// - `[2]` settles avoided (pending shadow with disjoint pages, or read-only UAV skipped)
/// - `[3]` settles kept (genuine overlap or unwatched overlap that waited)
/// - `[4]` narrow per-flight waits (`relay_wait` up to `target_flight_number`)
/// - `[5]` later in-flight submissions left running during narrow waits
/// - `[6]` read-only table/root UAV bindings skipped by static per-binding analysis
/// - `[7]` whole-buffer fallbacks: `RootUav`
/// - `[8]` whole-buffer fallbacks: `SlotMemory`
/// - `[9]` whole-buffer fallbacks: `WholeTableUav`
/// - `[10]` whole-buffer fallbacks: `ShaderFallback`
static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
static WRITE_SOURCES: [AtomicU64; WriteSource::COUNT] =
    [const { AtomicU64::new(0) }; WriteSource::COUNT];

#[inline]
pub(crate) fn note_write_source(source: WriteSource) {
    WRITE_SOURCES[source as usize].fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn note_cpu_check(n: u64) {
    if n > 0 {
        STATS[0].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_gpu_page_overlap(n: u64) {
    if n > 0 {
        STATS[1].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_settle_avoided(n: u64) {
    if n > 0 {
        STATS[2].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_settle_kept(narrow: bool, flights_left_flying: usize) {
    STATS[3].fetch_add(1, Ordering::Relaxed);
    if narrow {
        STATS[4].fetch_add(1, Ordering::Relaxed);
        STATS[5].fetch_add(flights_left_flying as u64, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_readonly_uav_skipped(n: u64) {
    if n > 0 {
        STATS[6].fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn note_fallback(source: FallbackSource) {
    STATS[7 + source as usize].fetch_add(1, Ordering::Relaxed);
}

/// Snapshot of interval counters (swapped to zero on each 5 s settle line).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatsSnapshot {
    pub(crate) cpu_checked: u64,
    pub(crate) overlapping_gpu_page: u64,
    pub(crate) settles_avoided: u64,
    pub(crate) settles_kept: u64,
    pub(crate) narrow_waits: u64,
    pub(crate) flights_left_flying: u64,
    pub(crate) readonly_uavs_skipped: u64,
    pub(crate) fallbacks: [u64; FallbackSource::COUNT],
    pub(crate) writes_by_source: [u64; WriteSource::COUNT],
}

pub(crate) fn take_stats() -> StatsSnapshot {
    StatsSnapshot {
        cpu_checked: STATS[0].swap(0, Ordering::Relaxed),
        overlapping_gpu_page: STATS[1].swap(0, Ordering::Relaxed),
        settles_avoided: STATS[2].swap(0, Ordering::Relaxed),
        settles_kept: STATS[3].swap(0, Ordering::Relaxed),
        narrow_waits: STATS[4].swap(0, Ordering::Relaxed),
        flights_left_flying: STATS[5].swap(0, Ordering::Relaxed),
        readonly_uavs_skipped: STATS[6].swap(0, Ordering::Relaxed),
        fallbacks: [
            STATS[7].swap(0, Ordering::Relaxed),
            STATS[8].swap(0, Ordering::Relaxed),
            STATS[9].swap(0, Ordering::Relaxed),
            STATS[10].swap(0, Ordering::Relaxed),
        ],
        writes_by_source: [
            WRITE_SOURCES[0].swap(0, Ordering::Relaxed),
            WRITE_SOURCES[1].swap(0, Ordering::Relaxed),
            WRITE_SOURCES[2].swap(0, Ordering::Relaxed),
            WRITE_SOURCES[3].swap(0, Ordering::Relaxed),
            WRITE_SOURCES[4].swap(0, Ordering::Relaxed),
            WRITE_SOURCES[5].swap(0, Ordering::Relaxed),
        ],
    }
}

/// Cumulative hot-spot tracker for pages genuinely written by both CPU and GPU
/// in flight, keyed by `(buffer_start, buffer_len, page_addr)`.
#[derive(Default)]
pub(crate) struct HotOverlapTracker {
    /// `(buffer_start, buffer_len, page_addr) -> conflict count`
    by_page: HashMap<(u64, u64, usize), u64>,
    /// `(buffer_start, buffer_len) -> conflict count`
    by_buffer: HashMap<(u64, u64), u64>,
    /// Count of distinct keys dropped once `MAX_HOT_OVERLAPS` was reached.
    dropped_keys: u64,
}

impl HotOverlapTracker {
    pub(crate) fn record(&mut self, buf_start: u64, buf_len: u64, page_addr: usize, count: u64) {
        if count == 0 {
            return;
        }
        let page_aligned = page_addr & !(WRITE_PAGE - 1);
        *self.by_buffer.entry((buf_start, buf_len)).or_insert(0) += count;
        let key = (buf_start, buf_len, page_aligned);
        if let Some(c) = self.by_page.get_mut(&key) {
            *c += count;
        } else if self.by_page.len() < MAX_HOT_OVERLAPS {
            self.by_page.insert(key, count);
        } else {
            self.dropped_keys += 1;
        }
    }

    /// Top `k` hottest overlapping `(buffer_start, buffer_len, page_addr, count)` entries.
    pub(crate) fn top_pages(&self, k: usize) -> Vec<(u64, u64, usize, u64)> {
        let mut entries: Vec<_> = self
            .by_page
            .iter()
            .map(|(&(bs, bl, p), &c)| (bs, bl, p, c))
            .collect();
        entries.sort_unstable_by(|a, b| b.3.cmp(&a.3).then_with(|| a.2.cmp(&b.2)));
        entries.truncate(k);
        entries
    }

    /// Top `k` hottest overlapping `(buffer_start, buffer_len, count)` buffers.
    pub(crate) fn top_buffers(&self, k: usize) -> Vec<(u64, u64, u64)> {
        let mut entries: Vec<_> = self
            .by_buffer
            .iter()
            .map(|(&(bs, bl), &c)| (bs, bl, c))
            .collect();
        entries.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        entries.truncate(k);
        entries
    }

    pub(crate) fn distinct_pages(&self) -> usize {
        self.by_page.len()
    }

    pub(crate) fn distinct_buffers(&self) -> usize {
        self.by_buffer.len()
    }
}

static HOT_OVERLAPS: Mutex<Option<HotOverlapTracker>> = Mutex::new(None);

thread_local! {
    /// The shader (16-hex hash as a number) whose bindings the recording
    /// thread is declaring now, for [`note_whole_table_shader`].
    static CURRENT_SHADER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Names the shader whose table bindings follow on this thread.
pub(crate) fn set_current_shader(hash: &str) {
    CURRENT_SHADER.set(u64::from_str_radix(hash, 16).unwrap_or(0));
}

/// Whole-table UAV fallbacks by shader since the last frame line.
static WHOLE_BY_SHADER: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

/// A whole-table UAV fallback of the current shader ([`set_current_shader`]).
pub(crate) fn note_whole_table_shader() {
    let shader = CURRENT_SHADER.get();
    let mut guard = WHOLE_BY_SHADER.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if map.len() < 4096 || map.contains_key(&shader) {
        *map.entry(shader).or_insert(0) += 1;
    }
}

/// The `k` shaders with the most whole-table fallbacks, taken (reset).
fn take_whole_by_shader(k: usize) -> Vec<(u64, u64)> {
    let mut guard = WHOLE_BY_SHADER.lock().unwrap_or_else(|e| e.into_inner());
    let mut v: Vec<(u64, u64)> = guard.take().unwrap_or_default().into_iter().collect();
    drop(guard);
    v.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

/// `; whole-table-uav by shader per frame: <hash> <n>, ...` for the frame line.
pub(crate) fn format_whole_by_shader(frames: f64, top: &[(u64, u64)]) -> String {
    if top.is_empty() || frames <= 0.0 {
        return String::new();
    }
    let parts: Vec<String> = top
        .iter()
        .map(|&(h, n)| format!("{h:016x} {:.1}", n as f64 / frames))
        .collect();
    format!("; whole-table-uav by shader per frame: {}", parts.join(", "))
}

/// Records genuine CPU+GPU overlap on `page_addr` inside buffer `[buf_start, buf_start + buf_len)`.
pub(crate) fn record_hot_overlap(buf_start: u64, buf_len: u64, page_addr: usize) {
    let mut guard = HOT_OVERLAPS.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(HotOverlapTracker::default)
        .record(buf_start, buf_len, page_addr, 1);
}

/// Formats the 5 s settle-line diagnostic summary for `VICTORY_PAGE_WRITES_TRACK=1`.
pub(crate) fn format_frame_line(frames: f64, s: StatsSnapshot, hot: Option<&HotOverlapTracker>) -> String {
    let inv = if frames > 0.0 { 1.0 / frames } else { 0.0 };
    let mut line = format!(
        "page-level GPU-write tracking per frame (VICTORY_PAGE_WRITES_TRACK=1): \
         CPU writes checked {:.1}, overlapping GPU-written page {:.1}, \
         settles avoided {:.1}, settles kept {:.1} (narrow waits {:.1}, later flights left flying {:.1}), \
         read-only UAVs skipped {:.1}; \
         writes tracked: gpu-copy {:.1}, table-uav {:.1}, root-uav {:.1}, slot-memory {:.1}, tex-back {:.1}; \
         whole-buffer fallbacks per frame: root-uav {:.1}, slot-memory {:.1}, whole-table-uav {:.1}, shader-fallback {:.1}",
        s.cpu_checked as f64 * inv,
        s.overlapping_gpu_page as f64 * inv,
        s.settles_avoided as f64 * inv,
        s.settles_kept as f64 * inv,
        s.narrow_waits as f64 * inv,
        s.flights_left_flying as f64 * inv,
        s.readonly_uavs_skipped as f64 * inv,
        s.writes_by_source[WriteSource::GpuCopy as usize] as f64 * inv,
        s.writes_by_source[WriteSource::TableUav as usize] as f64 * inv,
        s.writes_by_source[WriteSource::RootUav as usize] as f64 * inv,
        s.writes_by_source[WriteSource::SlotMemory as usize] as f64 * inv,
        s.writes_by_source[WriteSource::TextureBack as usize] as f64 * inv,
        s.fallbacks[FallbackSource::RootUav as usize] as f64 * inv,
        s.fallbacks[FallbackSource::SlotMemory as usize] as f64 * inv,
        s.fallbacks[FallbackSource::WholeTableUav as usize] as f64 * inv,
        s.fallbacks[FallbackSource::ShaderFallback as usize] as f64 * inv,
    );
    if let Some(hot) = hot
        && hot.distinct_pages() > 0
    {
        let bufs: Vec<String> = hot
            .top_buffers(4)
            .into_iter()
            .map(|(bs, bl, c)| format!("{bs:#x}+{bl:#x}({c}x)"))
            .collect();
        let pages: Vec<String> = hot
            .top_pages(4)
            .into_iter()
            .map(|(bs, _, p, c)| format!("{p:#x}[buf {bs:#x}]({c}x)"))
            .collect();
        line.push_str(&format!(
            "; hot CPU+GPU overlaps since start: {} bufs / {} pages (top bufs: {}; top pages: {})",
            hot.distinct_buffers(),
            hot.distinct_pages(),
            bufs.join(", "),
            pages.join(", "),
        ));
    }
    line
}

/// Emits the 5 s settle-line diagnostic for `VICTORY_PAGE_WRITES_TRACK=1`.
pub(crate) fn log_frame_line(frames: f64) {
    if !enabled() {
        return;
    }
    let snap = take_stats();
    let guard = HOT_OVERLAPS.lock().unwrap_or_else(|e| e.into_inner());
    let mut line = format_frame_line(frames, snap, guard.as_ref());
    drop(guard);
    line.push_str(&format_whole_by_shader(frames, &take_whole_by_shader(6)));
    tracing::info!("{line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::native::{HwStage, StageIo, UsedResource};

    /// Helper: encode a single GFX10 instruction stream from raw 32-bit words.
    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    // GFX10 `s_endpgm`: SOPP op 1 -> 0xBF810000
    const S_ENDPGM: u32 = 0xBF81_0000;

    /// Encodes `s_load_dwordx4 s[sdst..sdst+3], s[sbase..sbase+1], offset` (GFX10 SMEM op 2).
    fn smem_load_dwordx4(sdst: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
        // SMEM: bits 31..26 = 0b111101 (0x3D), op[25:18] = 2, sdata[12:6], sbase[5:0] = sbase/2
        let w0 = (0x3Du32 << 26)
            | (2u32 << 18)
            | (u32::from(sdst) << 6)
            | u32::from(sbase_pair / 2);
        // w1: soffset[31:25] = 0x7D (NULL/zero), offset[20:0]
        let w1 = (0x7Du32 << 25) | (offset & 0x1F_FFFF);
        [w0, w1]
    }

    /// Encodes `buffer_load_dword v[vdata], v[vaddr], s[srsrc..srsrc+3], 0 offen` (MUBUF op 12).
    fn mubuf_load_dword(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        // MUBUF: bits 31..26 = 0b111000 (0x38), op[24:18] = 12, offen bit 12
        let w0 = (0x38u32 << 26) | (12u32 << 18) | (1u32 << 12);
        // w1: soffset[31:24] = 0x80 (inline 0), srsrc[20:16] = srsrc/4, vdata[15:8], vaddr[7:0]
        let w1 = (0x80u32 << 24)
            | (u32::from(srsrc / 4) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    /// Encodes `buffer_store_dword v[vdata], v[vaddr], s[srsrc..srsrc+3], 0 offen` (MUBUF op 28).
    fn mubuf_store_dword(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        // MUBUF: bits 31..26 = 0b111000 (0x38), op[24:18] = 28, offen bit 12
        let w0 = (0x38u32 << 26) | (28u32 << 18) | (1u32 << 12);
        let w1 = (0x80u32 << 24)
            | (u32::from(srsrc / 4) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    /// Encodes `s_load_dwordx4 s[sdst..sdst+3], s[sbase..sbase+1], s[soffset]` (GFX10 SMEM op 2).
    fn smem_load_dwordx4_dyn(sdst: u8, sbase_pair: u8, soffset_sgpr: u8) -> [u32; 2] {
        let w0 = (0x3Du32 << 26)
            | (2u32 << 18)
            | (u32::from(sdst) << 6)
            | u32::from(sbase_pair / 2);
        let w1 = u32::from(soffset_sgpr) << 25;
        [w0, w1]
    }

    /// Encodes `s_store_dword s[sdata], s[sbase..sbase+1], offset` (GFX10 SMEM op 16).
    fn smem_store_dword(sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
        let w0 = (0x3Du32 << 26)
            | (16u32 << 18)
            | (u32::from(sdata) << 6)
            | u32::from(sbase_pair / 2);
        let w1 = (0x7Du32 << 25) | (offset & 0x1F_FFFF);
        [w0, w1]
    }

    /// Encodes `s_mov_b32 s[dst], 0` (SOP1 op 3).
    fn s_mov_zero(dst: u8) -> u32 {
        // SOP1: bits 31..23 = 0b101111101 (0x17D), sdst[22:16], op[15:8] = 3, ssrc0[7:0] = 0x80 (0)
        (0x17Du32 << 23) | (u32::from(dst) << 16) | (3u32 << 8) | 0x80
    }

    /// Encodes `image_store v[0..3], v[4], s[8..15] dmask:0xf dim:SQ_RSRC_IMG_2D` (MIMG op 8).
    fn mimg_store_2d(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        // MIMG: bits 31..26 = 0b111100 (0x3C), op[24:18] = 8, dmask[11:8] = 0xf, dim[5:3] = 1 (2D)
        let w0 = (0x3Cu32 << 26) | (8u32 << 18) | (0xFu32 << 8) | (1u32 << 3);
        // w1: srsrc[20:16] = srsrc/4, vdata[15:8], vaddr[7:0]
        let w1 = (u32::from(srsrc / 4) << 16) | (u32::from(vdata) << 8) | u32::from(vaddr);
        [w0, w1]
    }

    #[test]
    fn env_switch_is_opt_in() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("true")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 ")));
    }

    #[test]
    fn page_set_inserts_coalesces_and_queries_at_4k_granularity() {
        let mut set = PageSet::new();
        assert!(set.is_empty());
        assert!(!set.overlaps_bytes(0, 0x10_0000));

        // 240-byte GPU copy inside 4 KiB page 0x1a3779 (`0x1a3779e10..0x1a3779f00`).
        set.insert_bytes(0x1a37_79e10, 0x1a37_79f00);
        assert_eq!(set.interval_count(), 1);
        assert_eq!(set.page_count(), 1);
        assert!(set.overlaps_bytes(0x1a37_79000, 0x1a37_79001));
        assert!(set.overlaps_bytes(0x1a37_79e10, 0x1a37_79f00));
        // Disjoint 4 KiB pages inside the SAME 64 KiB block do NOT overlap.
        assert!(!set.overlaps_bytes(0x1a37_78000, 0x1a37_79000));
        assert!(!set.overlaps_bytes(0x1a37_7a000, 0x1a37_7ffff));

        // Straddling two 4 KiB pages merges cleanly with the existing page.
        set.insert_bytes(0x1a37_79f00, 0x1a37_7a100);
        assert_eq!(set.interval_count(), 1);
        assert_eq!(set.page_count(), 2);
        assert!(set.overlaps_bytes(0x1a37_7a000, 0x1a37_7a004));
        assert!(!set.overlaps_bytes(0x1a37_7b000, 0x1a37_7c000));

        // Non-adjacent page stays separate, then bridging collapses all three into one.
        set.insert_bytes(0x1a37_7c000, 0x1a37_7c010);
        assert_eq!(set.interval_count(), 2);
        assert_eq!(set.page_count(), 3);
        set.insert_bytes(0x1a37_7b000, 0x1a37_7c000);
        assert_eq!(set.interval_count(), 1);
        assert_eq!(set.page_count(), 4);
    }

    #[test]
    fn page_set_intersect_bytes_clamps_to_query_bounds() {
        let mut set = PageSet::new();
        set.insert_bytes(0x10_1000, 0x10_2000);
        set.insert_bytes(0x10_5000, 0x10_7000);
        let hit = set.intersect_bytes(0x10_1200, 0x10_6400);
        assert_eq!(hit, vec![(0x10_1200, 0x10_2000), (0x10_5000, 0x10_6400)]);
        assert!(set.intersect_bytes(0x10_2000, 0x10_5000).is_empty());
    }

    #[test]
    fn disjoint_refresh_ranges_do_not_swallow_gap_write() {
        // Regression model for the bounding-box bug in `stale_under_flights`:
        // two disjoint refreshes flanking a 2 KiB GPU copy must NOT touch it.
        let mut refreshes = Vec::new();
        insert_byte_range(&mut refreshes, 0x1a37_00000, 0x1a37_04000);
        insert_byte_range(&mut refreshes, 0x1a37_f0000, 0x1a37_f4000);
        assert_eq!(
            refreshes,
            vec![(0x1a37_00000, 0x1a37_04000), (0x1a37_f0000, 0x1a37_f4000)]
        );

        let mut f1 = FlightWriteSet::new(10, 100);
        f1.record_write(0x1a37_79e10, 0x1a37_7a610);
        assert!(conflicting_flights(&[f1.clone()], &refreshes).is_none());

        // Refreshing the actual GPU-written page DOES report flight 10.
        insert_byte_range(&mut refreshes, 0x1a37_79000, 0x1a37_7a000);
        let (plan, left_flying) = conflicting_flights(&[f1], &refreshes).unwrap();
        assert_eq!(plan.target_flight_number, 10);
        assert_eq!(plan.target_fence, 100);
        assert_eq!(plan.conflicting_count, 1);
        assert_eq!(left_flying, 0);
    }

    #[test]
    fn conflicting_flights_waits_only_for_writing_flight_not_whole_line() {
        let mut f10 = FlightWriteSet::new(10, 100);
        f10.record_write(0x1184_0000, 0x1184_4000); // pages 0..4

        let mut f11 = FlightWriteSet::new(11, 101);
        f11.record_write(0x1190_0000, 0x1190_2000); // disjoint

        let mut f12 = FlightWriteSet::new(12, 102);
        f12.record_write(0x1184_2000, 0x1184_3000); // overlaps page 2

        let mut f13 = FlightWriteSet::new(13, 103);
        f13.record_write(0x1200_0000, 0x1201_0000); // disjoint newer flight

        let mut f14 = FlightWriteSet::new(14, 104);
        f14.record_write(0x1300_0000, 0x1301_0000); // disjoint newer flight

        let flights = [f10, f11, f12, f13, f14];

        // CPU writes page 0 -> only flight 10 conflicts; 11..14 stay flying (4 flights).
        let (p0, left0) = conflicting_flights(&flights, &[(0x1184_0000, 0x1184_0100)]).unwrap();
        assert_eq!(p0.target_flight_number, 10);
        assert_eq!(p0.target_fence, 100);
        assert_eq!(p0.conflicting_count, 1);
        assert_eq!(p0.total_flights, 5);
        assert_eq!(left0, 4);

        // CPU writes page 2 -> flights 10 and 12 conflict; target is 12; 13 & 14 stay flying.
        let (p2, left2) = conflicting_flights(&flights, &[(0x1184_2800, 0x1184_2900)]).unwrap();
        assert_eq!(p2.target_flight_number, 12);
        assert_eq!(p2.target_fence, 102);
        assert_eq!(p2.conflicting_count, 2);
        assert_eq!(left2, 2);

        // CPU writes disjoint page -> zero conflicts.
        assert!(conflicting_flights(&flights, &[(0x1185_0000, 0x1185_8000)]).is_none());
    }

    #[test]
    fn static_analyzer_separates_readonly_table_uav_from_written_table_uav() {
        // Compute shader with 1 table at root slot 0 (s0 holds table addr):
        // - table offset 0 (bytes 0..16, dwords 0..4): UAV #0, ONLY READ via buffer_load_dword
        // - table offset 8 dwords (bytes 32..48): UAV #1, WRITTEN via buffer_store_dword
        let mut words = Vec::new();
        words.push(s_mov_zero(1)); // s1 = 0 -> s[0:1] is 64-bit table base
        words.extend(smem_load_dwordx4(4, 0, 0)); // s[4:7] = table[0] (UAV #0)
        words.extend(smem_load_dwordx4(8, 0, 32)); // s[8:11] = table[8 dwords] (UAV #1)
        words.extend(mubuf_load_dword(1, 0, 4)); // read UAV #0
        words.extend(mubuf_store_dword(1, 0, 8)); // store UAV #1
        words.push(S_ENDPGM);

        let prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![victory_shader::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 1,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::None,
            code: words_to_bytes(&words),
        };

        let bindings = analyze_program_buffer_writes(&prog);
        assert_eq!(bindings.fallback, None);
        assert!(!bindings.table_uav_written(0, 0), "read-only UAV #0 must not be marked written");
        assert!(bindings.table_uav_written(0, 8), "written UAV #1 must be marked written");
        assert!(!bindings.memory_written());
    }

    #[test]
    fn static_analyzer_image_only_stores_mark_zero_buffer_uavs() {
        let mut words = Vec::new();
        words.push(s_mov_zero(1));
        words.extend(smem_load_dwordx4(4, 0, 0)); // buffer UAV #0 (read only)
        words.extend(mubuf_load_dword(1, 0, 4));
        words.extend(mimg_store_2d(0, 4, 8)); // image store only
        words.push(S_ENDPGM);

        let prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![victory_shader::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::None,
            code: words_to_bytes(&words),
        };

        let bindings = analyze_program_buffer_writes(&prog);
        assert_eq!(bindings.fallback, None);
        assert!(!bindings.any_buffer_write());
        assert!(!bindings.table_uav_written(0, 0));
    }

    #[test]
    fn static_analyzer_dynamic_table_store_marks_only_that_table_slot() {
        // Table slot 0 (s0) is untouched; table slot 1 (s2) is indexed
        // dynamically by root constant s4 shifted by descriptor stride (<< 5)
        // via SMEM `soffset` and stored to.
        let mut words = Vec::new();
        words.push(s_mov_zero(1)); // s[0:1] = table 0
        words.push(s_mov_zero(3)); // s[2:3] = table 1
        // SOP2 `s_lshl_b32 s12, s4, 5` (32-byte descriptor stride)
        words.push(0x8F0C_8504);
        words.extend(smem_load_dwordx4_dyn(8, 2, 12)); // load descriptor dynamically from table 1 + s12
        words.extend(mubuf_store_dword(0, 0, 8)); // store via table 1
        words.push(S_ENDPGM);

        let prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![
                victory_shader::RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                victory_shader::RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 2,
                    slot: 1,
                },
                victory_shader::RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 2,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 1,
                    stride: 0,
                    dwords: 4,
                    user_data: 2,
                    slot: 1,
                },
            ],
            io: StageIo::None,
            code: words_to_bytes(&words),
        };

        // S2 (no root-indexed narrowing): the whole table slot 1 is written.
        let bindings = analyze_program_buffer_writes_with(&prog, false);
        assert_eq!(bindings.fallback, None);
        assert!(!bindings.table_uav_written(0, 0), "untouched table slot 0 stays clean");
        assert!(bindings.table_uav_written(1, 0), "dynamically stored table slot 1 is marked");
        assert!(bindings.root_indexed_table_written(1));
        assert!(!bindings.root_indexed_table_written(0));
        assert!(bindings.root_indexed.is_empty());

        // S2b: the store's descriptor is `table 1 + (s4 << 5)`, which the draw
        // evaluates: only the selected descriptor is written.
        let b = analyze_program_buffer_writes_with(&prog, true);
        assert_eq!(b.fallback, None);
        assert!(b.dynamic_table_slots.is_empty());
        assert_eq!(
            b.root_indexed,
            vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 0,
                byte_offset: 0,
                shift: 5,
            }]
        );
        assert!(b.any_buffer_write());
        let at3 = b.bind(|slot, dword| if (slot, dword) == (2, 0) { 3 } else { 99 });
        assert_eq!(at3.indexed, vec![(1, Some(3))]);
        assert!(at3.table_written(1, TableAt::Selected(3)), "selected descriptor 3");
        assert!(!at3.table_written(1, TableAt::Selected(2)));
        assert!(!at3.table_written(1, TableAt::Entry(0)), "entry 0 is only read");
        assert!(at3.table_written(1, TableAt::Entry(24)), "entry at descriptor 3");
        assert!(!at3.table_written(0, TableAt::Entry(0)));
        let at0 = b.bind(|_, _| 0);
        assert!(at0.table_written(1, TableAt::Entry(0)));
        // Bound from the title's slots (not made fresh): the whole table counts.
        let whole = at3.with_whole_slots(|slot| slot == 1);
        assert_eq!(whole.indexed, vec![(1, None)]);
        assert!(whole.table_written(1, TableAt::Entry(0)));
        assert!(!at3.with_whole_slots(|slot| slot == 0).table_written(1, TableAt::Entry(0)));
    }

    #[test]
    fn bind_writes_unaligned_index_marks_whole_table_and_fallback_marks_all() {
        let b = BufferWriteBindings {
            root_indexed: vec![RootIndexedView {
                table_slot: 4,
                constant_slot: 0,
                constant_dword: 1,
                byte_offset: 16,
                shift: 0,
            }],
            ..BufferWriteBindings::default()
        };
        // 16 + 0 is not on a 32-byte descriptor: every UAV of table 4 counts.
        let w = b.bind(|_, _| 0);
        assert_eq!(w.indexed, vec![(4, None)]);
        assert!(w.table_written(4, TableAt::Entry(0)));
        assert!(w.table_written(4, TableAt::Selected(7)));
        assert!(!w.table_written(3, TableAt::Entry(0)));
        // 16 + 48 = 64: descriptor 2 exactly.
        let w = b.bind(|slot, dword| if (slot, dword) == (0, 1) { 48 } else { 0 });
        assert_eq!(w.indexed, vec![(4, Some(2))]);
        assert!(w.table_written(4, TableAt::Selected(2)));
        assert!(!w.table_written(4, TableAt::Selected(1)));
        // A conservative stage writes everything.
        let all = BufferWriteBindings::conservative(ShaderFallbackReason::ResourceHeapStore);
        let w = all.bind(|_, _| 0);
        assert!(w.table_written(9, TableAt::Entry(0)));
        assert!(w.table_written(9, TableAt::Selected(5)));
        // Exact entries stay exact through the selected path too.
        let exact = BufferWriteBindings {
            table_uavs: vec![(1, 16)],
            ..BufferWriteBindings::default()
        };
        let w = exact.bind(|_, _| 0);
        assert!(w.table_written(1, TableAt::Entry(16)));
        assert!(w.table_written(1, TableAt::Selected(2)));
        assert!(!w.table_written(1, TableAt::Selected(1)));
    }

    #[test]
    fn whole_by_shader_line() {
        assert_eq!(format_whole_by_shader(10.0, &[]), "");
        assert_eq!(
            format_whole_by_shader(10.0, &[(0x6297_43ca_4122_96d4, 250), (1, 5)]),
            "; whole-table-uav by shader per frame: 629743ca412296d4 25.0, 0000000000000001 0.5"
        );
    }

    #[test]
    fn default_on_parser() {
        assert!(parse_default_on(None));
        assert!(parse_default_on(Some("1")));
        assert!(!parse_default_on(Some("0")));
        assert!(!parse_default_on(Some(" off ")));
    }

    #[test]
    fn static_analyzer_tracks_root_uav_and_resource_heap_fallback() {
        // Root UAV at slot 1 (s[2:3]) written via s_store_dword; root UAV at slot 0 (s[0:1]) unread.
        let mut words = Vec::new();
        words.extend(smem_store_dword(4, 2, 0));
        words.push(S_ENDPGM);
        let root_prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 2,
            layout: vec![
                victory_shader::RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                victory_shader::RootParam {
                    root: RootType::Descriptor,
                    table_offset_dwords: 0,
                    sgprs: 2,
                    base_register: 1,
                    user_data: 2,
                    slot: 1,
                },
            ],
            used: vec![],
            io: StageIo::None,
            code: words_to_bytes(&words),
        };
        let root_b = analyze_program_buffer_writes(&root_prog);
        assert_eq!(root_b.fallback, None);
        assert!(!root_b.root_uav_written(0));
        assert!(root_b.root_uav_written(1));

        // ResourceHeap bindless store -> conservative ResourceHeapStore fallback.
        let mut heap_words = Vec::new();
        heap_words.push(s_mov_zero(1)); // s[0:1] = ResourceHeap
        heap_words.extend(smem_load_dwordx4(4, 0, 0));
        heap_words.extend(mubuf_store_dword(0, 0, 4));
        heap_words.push(S_ENDPGM);
        let heap_prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 2,
            layout: vec![victory_shader::RootParam {
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![],
            io: StageIo::None,
            code: words_to_bytes(&heap_words),
        };
        let heap_b = analyze_program_buffer_writes(&heap_prog);
        assert_eq!(heap_b.fallback, Some(ShaderFallbackReason::ResourceHeapStore));
        assert!(heap_b.table_uav_written(0, 0));
    }

    #[test]
    fn static_analyzer_falls_back_conservatively_on_unknown_and_indirect() {
        // Indirect jump `s_setpc_b64 s[8:9]` (SOP1 op 0x20 -> 0xBE80_2008)
        let s_setpc = 0xBE80_2008u32;
        let prog = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::None,
            code: words_to_bytes(&[s_setpc, S_ENDPGM]),
        };
        let bindings = analyze_program_buffer_writes(&prog);
        assert_eq!(bindings.fallback, Some(ShaderFallbackReason::UnknownOrIndirectOp));
        assert!(bindings.table_uav_written(0, 0));
        assert!(bindings.root_uav_written(0));
        assert!(bindings.memory_written());

        // Empty programs slice -> conservative fallback.
        let empty = analyze_programs_buffer_writes_with(&[], true);
        assert_eq!(empty.fallback, Some(ShaderFallbackReason::NoNativePrograms));
        assert!(empty.any_buffer_write());
    }

    #[test]
    fn fetch_call_is_excused_only_with_s2b() {
        // `s_swappc_b64 s[24:25], s[24:25]` (SOP1 op 0x21): the vertex fetch call.
        let swappc = 0xBE98_2118u32;
        let vs = |code: &[u32]| NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::None,
            code: words_to_bytes(code),
        };
        let fetch_only = vs(&[swappc, S_ENDPGM]);
        let s2 = analyze_program_buffer_writes_with(&fetch_only, false);
        assert_eq!(s2.fallback, Some(ShaderFallbackReason::UnknownOrIndirectOp));
        let s2b = analyze_program_buffer_writes_with(&fetch_only, true);
        assert_eq!(s2b, BufferWriteBindings::default(), "no stores: nothing written");
        assert!(!s2b.any_buffer_write());
        // A real indirect jump stays conservative with S2b too.
        let jump = vs(&[swappc, 0xBE80_2008, S_ENDPGM]);
        assert_eq!(
            analyze_program_buffer_writes_with(&jump, true).fallback,
            Some(ShaderFallbackReason::UnknownOrIndirectOp)
        );
        // The segment-hazard classification keeps the fetch call unknown.
        assert!(classify_gfx10_writes_with(&words_to_bytes(&[swappc, S_ENDPGM]), false)
            .contains(WriteFlags::UNKNOWN));
        assert!(!classify_gfx10_writes_with(&words_to_bytes(&[swappc, S_ENDPGM]), true)
            .contains(WriteFlags::UNKNOWN));
    }

    #[test]
    fn hot_overlap_tracker_and_frame_line_formatting() {
        let mut hot = HotOverlapTracker::default();
        hot.record(0x1184_0000, 0xae0_0000, 0x1184_1234, 3);
        hot.record(0x1184_0000, 0xae0_0000, 0x1184_1fff, 2); // same 4 KiB page!
        hot.record(0x1184_0000, 0xae0_0000, 0x1184_5000, 1);
        hot.record(0x2000_0000, 0x40_0000, 0x2000_0000, 10);

        assert_eq!(hot.distinct_buffers(), 2);
        assert_eq!(hot.distinct_pages(), 3);
        assert_eq!(
            hot.top_buffers(2),
            vec![(0x2000_0000, 0x40_0000, 10), (0x1184_0000, 0xae0_0000, 6)]
        );
        assert_eq!(
            hot.top_pages(2),
            vec![
                (0x2000_0000, 0x40_0000, 0x2000_0000, 10),
                (0x1184_0000, 0xae0_0000, 0x1184_1000, 5),
            ]
        );

        let snap = StatsSnapshot {
            cpu_checked: 100,
            overlapping_gpu_page: 12,
            settles_avoided: 88,
            settles_kept: 4,
            narrow_waits: 4,
            flights_left_flying: 9,
            readonly_uavs_skipped: 30,
            fallbacks: [1, 0, 5, 2],
            writes_by_source: [40, 20, 1, 0, 2, 0],
        };
        let text = format_frame_line(10.0, snap, Some(&hot));
        assert!(text.contains("CPU writes checked 10.0"));
        assert!(text.contains("overlapping GPU-written page 1.2"));
        assert!(text.contains("settles avoided 8.8"));
        assert!(text.contains("settles kept 0.4"));
        assert!(text.contains("writes tracked: gpu-copy 4.0, table-uav 2.0, root-uav 0.1, slot-memory 0.0, tex-back 0.2"));
        assert!(text.contains("root-uav 0.1, slot-memory 0.0, whole-table-uav 0.5, shader-fallback 0.2"));
        assert!(text.contains("0x20000000+0x400000(10x)"));
    }

    #[test]
    fn conflicting_flights_for_pages_handles_in_hand_plus_queued_order() {
        // Models `Line::in_hand_writes` (flight 20 being landed by victory-relay)
        // chained ahead of `Line::line` (flights 21 and 22 still queued).
        let mut in_hand = FlightWriteSet::new(20, 200);
        in_hand.record_write(0x1184_0000, 0x1184_1000);
        let mut q21 = FlightWriteSet::new(21, 201);
        q21.record_write(0x1184_8000, 0x1184_9000);
        let mut q22 = FlightWriteSet::new(22, 202);
        q22.record_write(0x1185_0000, 0x1185_2000);

        let in_hand_vec = [in_hand];
        let queued_vec = [q21, q22];

        let mut query = PageSet::new();
        query.insert_bytes(0x1184_0100, 0x1184_0200);
        let (plan, left) =
            conflicting_flights_for_pages(in_hand_vec.iter().chain(queued_vec.iter()), &query)
                .unwrap();
        assert_eq!(plan.target_flight_number, 20);
        assert_eq!(plan.target_fence, 200);
        assert_eq!(left, 2, "flights 21 and 22 remain flying");

        // Disjoint page inside the same 64 KiB block as flight 20 -> no conflict.
        let mut disjoint = PageSet::new();
        disjoint.insert_bytes(0x1184_2000, 0x1184_3000);
        assert!(
            conflicting_flights_for_pages(in_hand_vec.iter().chain(queued_vec.iter()), &disjoint)
                .is_none()
        );
    }
}

/// Offline census of the per-binding buffer-write analysis over a shader
/// corpus (`VES1` `early-shaders.bin` files from a `victory-cache-*` dir):
/// `VICTORY_S2B_CORPUS=<file>[:<file>...] cargo test -p victory-gpu --lib
/// page_writes::corpus -- --ignored --nocapture`. Read-only measurement.
#[cfg(test)]
mod corpus {
    use super::*;
    use std::collections::{BTreeMap, HashSet};
    use victory_shader::gfx10::Fields;
    use victory_shader::ir::{Program, Reg, Value};
    use victory_shader::{Container, FourCC};

    fn load_ves1(data: &[u8], seen: &mut HashSet<[u8; 32]>, out: &mut Vec<Vec<u8>>) {
        let mut pos = 4usize;
        while pos + 37 <= data.len() {
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            let bytes = data[pos..pos + len].to_vec();
            if seen.insert(*blake3::hash(&bytes).as_bytes()) {
                out.push(bytes);
            }
            pos += len;
        }
    }

    /// Values whose bits depend on the result of a vector memory or LDS
    /// load (or atomic with return): data-dependent addresses.
    pub(super) fn loaded_taint(p: &Program) -> Vec<bool> {
        let n = p
            .blocks
            .iter()
            .flat_map(|b| {
                b.phis
                    .iter()
                    .map(|ph| ph.value.0)
                    .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1.0)))
            })
            .chain(p.inputs.iter().map(|i| i.1.0))
            .max()
            .map_or(0, |m| m as usize + 1);
        let mut t = vec![false; n];
        let is = |t: &[bool], v: Value| t.get(v.0 as usize).copied().unwrap_or(false);
        loop {
            let mut changed = false;
            for b in &p.blocks {
                for ph in &b.phis {
                    if !is(&t, ph.value) && ph.args.iter().any(|&a| is(&t, a)) {
                        t[ph.value.0 as usize] = true;
                        changed = true;
                    }
                }
                for inst in &b.insts {
                    let enc = inst.machine.encoding;
                    let name = inst.name();
                    let vmem_load = matches!(
                        enc,
                        Encoding::Mubuf
                            | Encoding::Mtbuf
                            | Encoding::Mimg
                            | Encoding::Flat
                            | Encoding::Global
                            | Encoding::Ds
                    ) && !name.contains("store");
                    let src = vmem_load
                        || inst
                            .reads
                            .iter()
                            .any(|&(r, v)| r != Reg::S(victory_shader::ir::EXEC) && is(&t, v));
                    if src {
                        for &(_, w) in &inst.writes {
                            if !is(&t, w) {
                                t[w.0 as usize] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                return t;
            }
        }
    }

    /// Per buffer store site: whether its address registers hold a value
    /// that depends on loaded data.
    fn store_address_loaded(p: &Program, t: &[bool]) -> (u32, u32) {
        let is = |v: Value| t.get(v.0 as usize).copied().unwrap_or(false);
        let (mut uniform, mut loaded) = (0, 0);
        for b in &p.blocks {
            for inst in &b.insts {
                let name = inst.name();
                if !(name.contains("store") || name.contains("atomic")) || name.contains("scratch") {
                    continue;
                }
                let regs: Vec<Reg> = match &inst.fields {
                    Fields::Buffer { addr, offen, idxen, soffset, .. } => {
                        let mut r = Vec::new();
                        if let victory_shader::gfx10::Operand::Vector { reg, dwords } = addr
                            && (*offen || *idxen)
                        {
                            r.extend((0..*dwords).map(|d| Reg::V(reg + d)));
                        }
                        if let victory_shader::gfx10::Operand::Scalar { code, .. } = soffset {
                            r.push(Reg::S(*code));
                        }
                        r
                    }
                    Fields::Flat { addr, saddr, .. } => {
                        let mut r = Vec::new();
                        if let Some(victory_shader::gfx10::Operand::Vector { reg, dwords }) = addr {
                            r.extend((0..*dwords).map(|d| Reg::V(reg + d)));
                        }
                        if let Some(victory_shader::gfx10::Operand::Scalar { code, dwords }) = saddr {
                            r.extend((0..*dwords).map(|d| Reg::S(code + d)));
                        }
                        r
                    }
                    _ => continue,
                };
                if regs.iter().any(|&r| inst.read(r).is_some_and(is)) {
                    loaded += 1;
                } else {
                    uniform += 1;
                }
            }
        }
        (uniform, loaded)
    }

    #[test]
    #[ignore = "needs VICTORY_S2B_CORPUS"]
    fn census() {
        let Ok(paths) = std::env::var("VICTORY_S2B_CORPUS") else {
            return;
        };
        let mut seen = HashSet::new();
        let mut containers = Vec::new();
        for p in paths.split(':') {
            let data = std::fs::read(p).expect("corpus file");
            assert!(data.starts_with(b"VES1"), "{p}: not VES1");
            load_ves1(&data, &mut seen, &mut containers);
        }
        let mut classes: BTreeMap<String, u32> = BTreeMap::new();
        let (mut sites_uniform, mut sites_loaded) = (0u32, 0u32);
        let (mut dyn_shaders, mut dyn_root_indexed) = (0u32, 0u32);
        let mut rows: Vec<String> = Vec::new();
        for bytes in &containers {
            let Ok(c) = Container::parse(bytes) else {
                *classes.entry("unparsed".into()).or_default() += 1;
                continue;
            };
            let Some(part) = c.part(FourCC::DXIL) else {
                *classes.entry("no-dxil".into()).or_default() += 1;
                continue;
            };
            let Ok(programs) = victory_shader::native_programs(part.data) else {
                *classes.entry("no-native".into()).or_default() += 1;
                continue;
            };
            let hash16 = blake3::hash(bytes).to_hex()[..16].to_owned();
            if std::env::var("VICTORY_S2B_DUMP").is_ok_and(|d| d.split(',').any(|h| h == hash16)) {
                for p in &programs {
                    eprintln!("== {hash16} {:?} layout {:?}", p.stage, p.layout);
                    eprintln!("   used {:?}", p.used);
                    let Ok(ir) = victory_shader::spill::build(p) else {
                        eprintln!("   (no IR)");
                        continue;
                    };
                    let t = loaded_taint(&ir);
                    eprintln!("   inputs {:?}", ir.inputs);
                    for (bi, blk) in ir.blocks.iter().enumerate() {
                        eprintln!("  block {bi} preds {:?} phis {:?}", blk.preds, blk.phis);
                        for inst in &blk.insts {
                            let tw = inst.writes.iter().any(|w| t.get(w.1.0 as usize).copied().unwrap_or(false));
                            eprintln!(
                                "    {}{:<24} {:?} r{:?} w{:?}",
                                if tw { "*" } else { " " },
                                inst.name(),
                                inst.fields,
                                inst.reads,
                                inst.writes
                            );
                        }
                    }
                }
            }
            let b = analyze_programs_buffer_writes_with(&programs, true);
            let old = analyze_programs_buffer_writes_with(&programs, false);
            if !old.dynamic_table_slots.is_empty() {
                *classes.entry("(S2: had dynamic-table)".into()).or_default() += 1;
            }
            let class = match (&b.fallback, b.any_buffer_write()) {
                (Some(r), _) => format!("fallback {r:?}"),
                (None, false) => "no buffer store".into(),
                (None, true) => {
                    let mut k = Vec::new();
                    if !b.table_uavs.is_empty() {
                        k.push("exact-table");
                    }
                    if !b.dynamic_table_slots.is_empty() {
                        k.push("dynamic-table");
                    }
                    if !b.root_uavs.is_empty() {
                        k.push("root-uav");
                    }
                    if b.writes_memory {
                        k.push("memory");
                    }
                    if !b.root_indexed.is_empty() {
                        k.push("root-indexed");
                    }
                    k.join("+")
                }
            };
            *classes.entry(class).or_default() += 1;
            if !b.dynamic_table_slots.is_empty() {
                dyn_shaders += 1;
                if b.root_indexed_dynamic_only() {
                    dyn_root_indexed += 1;
                }
            }
            if b.any_buffer_write() {
                let (mut su, mut sl) = (0, 0);
                let mut stages = Vec::new();
                for p in &programs {
                    stages.push(format!("{:?}", p.stage));
                    let Ok(ir) = victory_shader::spill::build(p) else {
                        continue;
                    };
                    let t = loaded_taint(&ir);
                    let (u, l) = store_address_loaded(&ir, &t);
                    su += u;
                    sl += l;
                }
                sites_uniform += su;
                sites_loaded += sl;
                rows.push(format!(
                    "{}\t{}\t{}\t{:?}\t{:?}\t{}\t{}",
                    &blake3::hash(bytes).to_hex()[..16],
                    stages.join("+"),
                    b.fallback.map_or("-".to_owned(), |r| format!("{r:?}")),
                    b.table_uavs,
                    b.root_uavs,
                    su,
                    sl
                ));
            }
        }
        if let Ok(out) = std::env::var("VICTORY_S2B_CENSUS_OUT") {
            std::fs::write(out, rows.join("\n") + "\n").expect("census out");
        }
        eprintln!("containers: {}", containers.len());
        for (k, v) in &classes {
            eprintln!("  {v:6}  {k}");
        }
        eprintln!(
            "dynamic-table shaders: {dyn_shaders} ({dyn_root_indexed} only through root-indexed views)"
        );
        eprintln!(
            "buffer store sites in storing shaders: address from uniform/thread terms {sites_uniform}, from loaded data {sites_loaded}"
        );
    }
}
