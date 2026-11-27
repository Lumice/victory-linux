//! Pure bookkeeping, hazard classification, diagnostics, and correctness-check
//! logic for GPU-side buffer copies (`VICTORY_GPU_COPIES=1`), optional
//! comparison checks (`VICTORY_GPU_COPIES_CHECK=N`), and release-reachable
//! blocked-copy logging (`VICTORY_BLOCKED_COPY_LOG=1`).
//!
//! Kept OS-independent so all decision, ordering, and verification logic is
//! unit-tested directly on the Linux build host.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Maximum byte length for a CPU-sourced upload-scratch GPU copy (8 MiB,
/// matching `tuffn3ss` `host/place.rs`). Larger CPU-sourced copies are bulk
/// streaming copies and fall back to CPU `Step::Copy`.
pub(crate) const MAX_UPLOAD_COPY_BYTES: usize = 8 << 20;

/// Maximum byte length for a GPU-to-GPU copy (16 MiB). Bounds the temporary
/// `between` bounce buffer (for same-buffer copies) and the optional CPU mirror
/// when no in-flight GPU writes overlap.
pub(crate) const MAX_GPU_TO_GPU_COPY_BYTES: usize = 16 << 20;

/// Maximum byte length of a registered title destination buffer that we may
/// materialize via `shadow::find` on first GPU-to-GPU copy when `peek` found
/// no shadow yet (4 MiB, fitting inside a single folded window or small shared
/// buffer without risking large unused VRAM allocations).
pub(crate) const MAX_AUTO_MATERIALIZE_DST_BYTES: u64 = 4 << 20;

/// Maximum byte length of a single copy verified by `VICTORY_GPU_COPIES_CHECK`.
pub(crate) const MAX_CHECK_COPY_BYTES: usize = 4 << 20;

/// Parses `VICTORY_GPU_COPIES` (`"1"` enables; opt-in, default off).
pub(crate) fn parse_enabled(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether GPU-side buffer copies are enabled (`VICTORY_GPU_COPIES=1`).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("VICTORY_GPU_COPIES").ok().as_deref());
        if on {
            let check = check_every();
            tracing::info!(
                check_every = check,
                "GPU-side buffer copies enabled (VICTORY_GPU_COPIES=1, VICTORY_GPU_COPIES_CHECK={check})"
            );
        }
        on
    })
}

/// Parses `VICTORY_GPU_COPIES_CHECK=N` (`0` or unset = off; `N >= 1` checks
/// every Nth GPU copy).
pub(crate) fn parse_check_every(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

/// Every Nth GPU copy is verified against a CPU reference copy (`0` = off).
pub(crate) fn check_every() -> u64 {
    static EVERY: OnceLock<u64> = OnceLock::new();
    *EVERY.get_or_init(|| parse_check_every(std::env::var("VICTORY_GPU_COPIES_CHECK").ok().as_deref()))
}

/// Parses `VICTORY_BLOCKED_COPY_LOG` (`"1"` enables; opt-in, default off).
pub(crate) fn parse_blocked_copy_log(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether detailed release-build blocked-copy diagnostics are enabled
/// (`VICTORY_BLOCKED_COPY_LOG=1`).
pub(crate) fn blocked_copy_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_blocked_copy_log(std::env::var("VICTORY_BLOCKED_COPY_LOG").ok().as_deref());
        if on {
            tracing::info!("release blocked-copy diagnostics enabled (VICTORY_BLOCKED_COPY_LOG=1)");
        }
        on
    })
}

/// Parses `VICTORY_GPU_COPIES_LOG` (`"1"` enables; opt-in, default off).
pub(crate) fn parse_diag_log(val: Option<&str>) -> bool {
    matches!(val.map(str::trim), Some("1"))
}

/// Whether cheap release diagnostics for deferred-to-relay GPU copies and
/// unmirrored-blocked `Step::Fill`s are enabled (`VICTORY_GPU_COPIES_LOG=1`).
pub(crate) fn diag_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_diag_log(std::env::var("VICTORY_GPU_COPIES_LOG").ok().as_deref());
        if on {
            tracing::info!(
                "GPU copy deferred/fill diagnostics enabled (VICTORY_GPU_COPIES_LOG=1)"
            );
        }
        on
    })
}

/// Origin of a `Step::Fill` upload copy recorded on a command list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum FillSource {
    /// Unaligned root constant buffer view (`draw.rs::root_view`).
    RootCbv = 0,
    /// Descriptor-table constant buffer view (`draw.rs::State::tables`).
    TableCbv = 1,
    /// Buffer-to-texture `CopyTextureRegion` footprint (`list.rs::copy_texture_region`).
    TextureFootprint = 2,
}

impl FillSource {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::RootCbv => "root-cbv",
            Self::TableCbv => "table-cbv",
            Self::TextureFootprint => "tex-footprint",
        }
    }
}

/// Lightweight metadata describing an existing `Shadow` for copy planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShadowInfo {
    /// Identity of the underlying host D3D12 buffer (e.g. `buffer.as_raw() as usize`).
    pub(crate) resource_key: usize,
    /// Whether this `Shadow` is an in-place title-memory heap (`place.is_some()`).
    pub(crate) in_place: bool,
    /// Whether shaders or earlier GPU copies have ever been declared to write it.
    pub(crate) written: bool,
    /// Whether the shadow's primary buffer lives in device-local VRAM (`card.is_some()`).
    pub(crate) carded: bool,
    /// Whether the requested `[addr, addr + len)` fits inside the shadow span.
    pub(crate) fits: bool,
}

/// Why a buffer copy fell back to the CPU `Step::Copy` path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum FallbackReason {
    NoDstShadow = 0,
    InPlace = 1,
    TooLarge = 2,
    OutOfBounds = 3,
    NoHostOrAlloc = 4,
}

impl FallbackReason {
    pub(crate) const COUNT: usize = 5;
}

/// Planned execution strategy for a buffer copy `(dst, src, len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyPlan {
    Noop,
    /// Copy directly between two GPU-reachable `Shadow` buffers.
    GpuToGpu {
        /// True when `src` and `dst` resolve to the same host `ID3D12Resource`,
        /// requiring an intermediate `between` buffer to respect D3D12 state
        /// and overlapping-copy rules.
        same_buffer: bool,
    },
    /// Copy CPU title memory into per-list upload scratch at submit time, then
    /// GPU-copy from scratch into the destination `Shadow` buffer in list order.
    UploadToGpu,
    /// Fall back to CPU `Step::Copy`.
    Fallback(FallbackReason),
}

/// Pure strategy selection for a buffer copy.
///
/// We use GPU-to-GPU whenever `src` has an existing GPU-written `Shadow` (so
/// `src`'s host buffer holds GPU-produced bytes in queue/list order). When
/// `src` has no GPU-written `Shadow` (pure CPU/sysmem staging memory, or a
/// read-only shadow that could be stale under `VICTORY_VIEW_GUARD=0`), we read
/// `src` fresh from title memory into upload scratch and GPU-copy into `dst`
/// (up to `MAX_UPLOAD_COPY_BYTES`).
pub(crate) fn plan_copy(
    len: usize,
    dst: Option<ShadowInfo>,
    src: Option<ShadowInfo>,
) -> CopyPlan {
    if len == 0 {
        return CopyPlan::Noop;
    }
    let Some(to) = dst else {
        return CopyPlan::Fallback(FallbackReason::NoDstShadow);
    };
    if to.in_place {
        return CopyPlan::Fallback(FallbackReason::InPlace);
    }
    if !to.fits {
        return CopyPlan::Fallback(FallbackReason::OutOfBounds);
    }
    if let Some(from) = src
        && from.written
        && !from.in_place
    {
        if !from.fits {
            return CopyPlan::Fallback(FallbackReason::OutOfBounds);
        }
        if len > MAX_GPU_TO_GPU_COPY_BYTES {
            return CopyPlan::Fallback(FallbackReason::TooLarge);
        }
        return CopyPlan::GpuToGpu {
            same_buffer: from.resource_key == to.resource_key,
        };
    }
    if len > MAX_UPLOAD_COPY_BYTES {
        return CopyPlan::Fallback(FallbackReason::TooLarge);
    }
    CopyPlan::UploadToGpu
}

/// Whether `[from, to)` touches any range in `ranges` (sorted, merged).
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether a GPU-placed copy must wait for in-flight submissions whose declared
/// GPU writes are `written`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyWait {
    /// Neither `src` nor `dst` overlaps `written`. The copy can mirror into
    /// title memory and `Shadow::placed_copy` at submit time.
    No,
    /// `src` or `dst` overlaps `written`, and the GPU reads `src` on the GPU
    /// (or `src` is untouched and only `dst` overlaps `written`). The copy
    /// itself does NOT wait; it skips CPU mirroring at submit time, so only
    /// subsequent CPU readers or aliased-shadow refreshes of `dst` must wait.
    ForReaders,
    /// `src` is read on the CPU into upload scratch (`needs_cpu_src == true`)
    /// AND `src` overlaps `written`: must wait for the flights writing `src`.
    Yes,
}

/// Pure wait classification for a GPU copy step against `LINE.written`.
///
/// When `src_wc_uncompared` is true (a GPU-to-GPU copy whose source is a WC
/// card buffer whose shader writes are skipped from CPU copy-back under
/// `VICTORY_SKIP_WC_COMPARE=1`), title RAM at `src` may hold stale encoded
/// bytes while VRAM holds GPU-decoded streams. In that case we NEVER return
/// `CopyWait::No`, ensuring the copy skips CPU mirroring (`free = false`) and
/// leaves title RAM delivery to GPU landing.
pub(crate) fn classify_wait(
    written: &[(usize, usize)],
    dst: usize,
    src: usize,
    len: usize,
    needs_cpu_src: bool,
    src_wc_uncompared: bool,
) -> CopyWait {
    let src_end = src.saturating_add(len);
    let dst_end = dst.saturating_add(len);
    let src_hit = touches(written, src, src_end);
    if needs_cpu_src && src_hit {
        return CopyWait::Yes;
    }
    if src_hit || touches(written, dst, dst_end) || (!needs_cpu_src && src_wc_uncompared) {
        CopyWait::ForReaders
    } else {
        CopyWait::No
    }
}

/// An unmirrored GPU-copy destination: `(shadow_ptr, from, to)`.
///
/// The bytes in `[from, to)` live in `shadow_ptr`'s GPU buffer (and will reach
/// title memory on landing), NOT in title memory yet.
pub(crate) type UnmirroredDst = (usize, usize, usize);

/// A same-submission unmirrored GPU-copy destination:
/// `(shadow_ptr, from, to, resolvable_by_wait)`.
///
/// `resolvable_by_wait` is `true` when waiting for earlier in-flight submissions
/// will allow this copy to mirror at submit time (`free == true`). It is `false`
/// when the copy is unmirrored solely because `from_wc_uncompared` (or an
/// unresolvable upstream same-submission copy) prevents submit-time mirroring:
/// draining unrelated prior flights would accomplish nothing and must not stall
/// `relay_wait`.
pub(crate) type SameSubUnmirrored = (usize, usize, usize, bool);

/// Whether `[from, to)` overlaps any range in `unmirrored` (any shadow).
pub(crate) fn touches_unmirrored(unmirrored: &[UnmirroredDst], from: usize, to: usize) -> bool {
    find_unmirrored_overlap(unmirrored, from, to).is_some()
}

/// First entry in `unmirrored` whose exact byte range overlaps `[from, to)`.
pub(crate) fn find_unmirrored_overlap(
    unmirrored: &[UnmirroredDst],
    from: usize,
    to: usize,
) -> Option<UnmirroredDst> {
    if from >= to {
        return None;
    }
    unmirrored
        .iter()
        .copied()
        .find(|&(_, a, b)| a < to && from < b)
}

/// First wait-resolvable entry in `same_sub` whose exact byte range overlaps `[from, to)`.
pub(crate) fn find_resolvable_same_sub(
    same_sub: &[SameSubUnmirrored],
    from: usize,
    to: usize,
) -> Option<UnmirroredDst> {
    if from >= to {
        return None;
    }
    same_sub
        .iter()
        .copied()
        .find(|&(_, a, b, resolvable)| resolvable && a < to && from < b)
        .map(|(s, a, b, _)| (s, a, b))
}

/// Checks whether `[from, to)` overlaps any entry in `same_sub` (resolvable or
/// unresolvable), returning `(hit, any_unresolvable)`.
pub(crate) fn same_sub_overlap_info(
    same_sub: &[SameSubUnmirrored],
    from: usize,
    to: usize,
) -> (bool, bool) {
    if from >= to {
        return (false, false);
    }
    let mut hit = false;
    let mut unresolvable = false;
    for &(_, a, b, res) in same_sub {
        if a < to && from < b {
            hit = true;
            if !res {
                unresolvable = true;
            }
        }
    }
    (hit, unresolvable)
}

/// Whether a refresh of `shadow_ptr` over `[from, to)` overlaps a wait-resolvable
/// same-submission unmirrored GPU copy targeting a *different* `Shadow`.
pub(crate) fn touches_other_shadow_same_sub(
    same_sub: &[SameSubUnmirrored],
    shadow_ptr: usize,
    from: usize,
    to: usize,
) -> bool {
    from < to
        && same_sub
            .iter()
            .any(|&(dst_shadow, a, b, resolvable)| resolvable && dst_shadow != shadow_ptr && a < to && from < b)
}

/// Result of checking whether a CBV byte range `[from, to)` in `shadow_id`
/// overlaps any recently GPU-copied destination range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActiveDstMatch {
    /// No active GPU-copy destination overlaps `[from, to)`.
    None,
    /// One or more active GPU-copy destinations on `shadow_id` overlap
    /// `[from, to)`, and no overlapping destination belongs to another shadow.
    SameShadow,
    /// An active GPU-copy destination on a *different* shadow overlaps
    /// `[from, to)` (multi-shadow aliasing hazard: do not GPU-copy from `shadow_id`).
    AliasedOtherShadow,
}

/// Frames an active GPU-copy destination stays registered so parallel-recorded
/// command lists on the next frame still chain unaligned CBV reads on the GPU.
pub(crate) const ACTIVE_DST_TTL_FRAMES: u64 = 8;

/// Exact-byte-range tracker of active / recent GPU-copy destinations, keyed by
/// `(shadow_id, from, to)` with frame-based TTL pruning.
#[derive(Default)]
pub(crate) struct ActiveDstTracker {
    /// `(shadow_id, from, to, last_frame)`
    entries: Vec<(u64, usize, usize, u64)>,
}

impl ActiveDstTracker {
    const MAX_ENTRIES: usize = 512;

    /// Records that `shadow_id` received a GPU copy into exact bytes `[from, to)`
    /// at `frame`.
    pub(crate) fn record(&mut self, shadow_id: u64, from: usize, to: usize, frame: u64) {
        if from >= to {
            return;
        }
        if let Some(e) = self
            .entries
            .iter_mut()
            .find(|e| e.0 == shadow_id && e.1 == from && e.2 == to)
        {
            e.3 = e.3.max(frame);
            return;
        }
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries
                .retain(|e| e.3.saturating_add(ACTIVE_DST_TTL_FRAMES) >= frame);
            if self.entries.len() >= Self::MAX_ENTRIES {
                // Evict the oldest entry.
                if let Some((idx, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.3) {
                    self.entries.swap_remove(idx);
                }
            }
        }
        self.entries.push((shadow_id, from, to, frame));
    }

    /// Checks whether exact byte range `[from, to)` on `shadow_id` overlaps any
    /// non-expired GPU-copy destination.
    pub(crate) fn match_for_shadow(
        &self,
        shadow_id: u64,
        from: usize,
        to: usize,
        frame: u64,
    ) -> ActiveDstMatch {
        if from >= to {
            return ActiveDstMatch::None;
        }
        let mut same = false;
        for &(id, a, b, last_frame) in &self.entries {
            if last_frame.saturating_add(ACTIVE_DST_TTL_FRAMES) < frame {
                continue;
            }
            if a < to && from < b {
                if id == shadow_id {
                    same = true;
                } else {
                    return ActiveDstMatch::AliasedOtherShadow;
                }
            }
        }
        if same {
            ActiveDstMatch::SameShadow
        } else {
            ActiveDstMatch::None
        }
    }

    /// Checks a per-list slice of `(shadow_id, from, to)` entries (all active).
    pub(crate) fn match_slice(
        entries: &[(u64, usize, usize)],
        shadow_id: u64,
        from: usize,
        to: usize,
    ) -> ActiveDstMatch {
        if from >= to {
            return ActiveDstMatch::None;
        }
        let mut same = false;
        for &(id, a, b) in entries {
            if a < to && from < b {
                if id == shadow_id {
                    same = true;
                } else {
                    return ActiveDstMatch::AliasedOtherShadow;
                }
            }
        }
        if same {
            ActiveDstMatch::SameShadow
        } else {
            ActiveDstMatch::None
        }
    }

    /// Combines a per-list match with a global match; aliasing on either side wins.
    pub(crate) fn combine(a: ActiveDstMatch, b: ActiveDstMatch) -> ActiveDstMatch {
        match (a, b) {
            (ActiveDstMatch::AliasedOtherShadow, _) | (_, ActiveDstMatch::AliasedOtherShadow) => {
                ActiveDstMatch::AliasedOtherShadow
            }
            (ActiveDstMatch::SameShadow, _) | (_, ActiveDstMatch::SameShadow) => {
                ActiveDstMatch::SameShadow
            }
            (ActiveDstMatch::None, ActiveDstMatch::None) => ActiveDstMatch::None,
        }
    }
}

static ACTIVE_DST_COUNT: AtomicU64 = AtomicU64::new(0);
static ACTIVE_DSTS: Mutex<Option<ActiveDstTracker>> = Mutex::new(None);

/// Registers `[from, to)` on `shadow_id` as an active GPU-copy destination so
/// subsequent unaligned CBV binds chain on the GPU instead of emitting `Step::Fill`.
pub(crate) fn note_active_dst(shadow_id: u64, from: usize, to: usize, frame: u64) {
    if from >= to {
        return;
    }
    let mut guard = ACTIVE_DSTS.lock().unwrap_or_else(|e| e.into_inner());
    let tracker = guard.get_or_insert_with(ActiveDstTracker::default);
    tracker.record(shadow_id, from, to, frame);
    ACTIVE_DST_COUNT.store(tracker.entries.len() as u64, Relaxed);
}

/// Checks whether `[from, to)` on `shadow_id` overlaps any active global GPU-copy
/// destination (zero lock overhead when no GPU copy has been recorded yet).
pub(crate) fn check_active_dst(
    shadow_id: u64,
    from: usize,
    to: usize,
    frame: u64,
) -> ActiveDstMatch {
    if from >= to || ACTIVE_DST_COUNT.load(Relaxed) == 0 {
        return ActiveDstMatch::None;
    }
    let guard = ACTIVE_DSTS.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(tracker) => tracker.match_for_shadow(shadow_id, from, to, frame),
        None => ActiveDstMatch::None,
    }
}

/// Whether a refresh of `shadow_ptr` over `[from, to)` overlaps an unmirrored
/// GPU copy targeting a *different* `Shadow` (multi-shadow aliasing hazard).
pub(crate) fn touches_other_shadow(
    unmirrored: &[UnmirroredDst],
    shadow_ptr: usize,
    from: usize,
    to: usize,
) -> bool {
    from < to
        && unmirrored
            .iter()
            .any(|&(dst_shadow, a, b)| dst_shadow != shadow_ptr && a < to && from < b)
}

/// Abstract step view for unit-testing `blocked_by` ordering rules without
/// Windows D3D12 objects.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AbstractStep {
    CpuCopy { dst: usize, src: usize, len: usize },
    GpuCopy {
        dst_shadow: usize,
        dst: usize,
        src: usize,
        len: usize,
        needs_cpu_src: bool,
        src_wc_uncompared: bool,
    },
    Fill { src: usize, len: usize },
    Texture { at: usize, len: usize },
    Plane { at: usize, len: usize },
    Refresh { shadow: usize, at: usize, len: usize },
    Run,
}

/// Specific reason `evaluate_steps` blocked a submission (for unit tests and
/// diagnostics).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockOutcome {
    CpuCopy,
    GpuCopyCpuSrc,
    GpuCopySameSubReader,
    GpuCopySameSubAliasRefresh,
    GpuCopyInflightFill,
    GpuCopyInflightAliasRefresh,
    Fill,
    Texture,
    Run,
}

/// Pure mirror of `host.rs::blocked_by` over `AbstractStep`s, used directly in
/// host unit tests to verify every ordering and aliasing invariant.
#[cfg(test)]
pub(crate) fn evaluate_steps(
    written: &[(usize, usize)],
    inflight_unmirrored: &[UnmirroredDst],
    steps: &[AbstractStep],
    fill_ahead_allows: impl Fn(usize, usize) -> bool,
) -> Option<BlockOutcome> {
    if written.is_empty() && inflight_unmirrored.is_empty() {
        return None;
    }
    let mut same_sub: Vec<SameSubUnmirrored> = Vec::new();
    for &step in steps {
        match step {
            AbstractStep::CpuCopy { dst, src, len } => {
                let src_end = src.saturating_add(len);
                let dst_end = dst.saturating_add(len);
                if find_resolvable_same_sub(&same_sub, src, src_end).is_some()
                    || find_resolvable_same_sub(&same_sub, dst, dst_end).is_some()
                    || touches_unmirrored(inflight_unmirrored, src, src_end)
                    || touches_unmirrored(inflight_unmirrored, dst, dst_end)
                {
                    return Some(BlockOutcome::GpuCopySameSubReader);
                }
                if touches(written, src, src_end) || touches(written, dst, dst_end) {
                    if !touches(written, dst, dst_end) && fill_ahead_allows(src, len) {
                        continue;
                    }
                    return Some(BlockOutcome::CpuCopy);
                }
            }
            AbstractStep::GpuCopy {
                dst_shadow,
                dst,
                src,
                len,
                needs_cpu_src,
                src_wc_uncompared,
            } => {
                let src_end = src.saturating_add(len);
                let dst_end = dst.saturating_add(len);
                if needs_cpu_src
                    && (find_resolvable_same_sub(&same_sub, src, src_end).is_some()
                        || touches_unmirrored(inflight_unmirrored, src, src_end))
                {
                    return Some(BlockOutcome::GpuCopySameSubReader);
                }
                let (src_same_hit, src_same_unres) = same_sub_overlap_info(&same_sub, src, src_end);
                let (dst_same_hit, dst_same_unres) = same_sub_overlap_info(&same_sub, dst, dst_end);
                let wait = match classify_wait(
                    written,
                    dst,
                    src,
                    len,
                    needs_cpu_src,
                    src_wc_uncompared,
                ) {
                    CopyWait::Yes => CopyWait::Yes,
                    CopyWait::ForReaders => CopyWait::ForReaders,
                    CopyWait::No => {
                        if src_same_hit
                            || dst_same_hit
                            || touches_unmirrored(inflight_unmirrored, src, src_end)
                            || touches_unmirrored(inflight_unmirrored, dst, dst_end)
                        {
                            CopyWait::ForReaders
                        } else {
                            CopyWait::No
                        }
                    }
                };
                match wait {
                    CopyWait::Yes => return Some(BlockOutcome::GpuCopyCpuSrc),
                    CopyWait::ForReaders => {
                        let resolvable =
                            !src_wc_uncompared && !src_same_unres && !dst_same_unres;
                        same_sub.push((dst_shadow, dst, dst_end, resolvable));
                    }
                    CopyWait::No => {}
                }
            }
            AbstractStep::Fill { src, len } => {
                let src_end = src.saturating_add(len);
                if find_resolvable_same_sub(&same_sub, src, src_end).is_some() {
                    return Some(BlockOutcome::GpuCopySameSubReader);
                }
                if touches_unmirrored(inflight_unmirrored, src, src_end) {
                    return Some(BlockOutcome::GpuCopyInflightFill);
                }
                if touches(written, src, src_end) && !fill_ahead_allows(src, len) {
                    return Some(BlockOutcome::Fill);
                }
            }
            AbstractStep::Texture { at, len } | AbstractStep::Plane { at, len } => {
                let end = at.saturating_add(len);
                if find_resolvable_same_sub(&same_sub, at, end).is_some()
                    || touches_unmirrored(inflight_unmirrored, at, end)
                {
                    return Some(BlockOutcome::GpuCopySameSubReader);
                }
                if touches(written, at, end) {
                    return Some(BlockOutcome::Texture);
                }
            }
            AbstractStep::Refresh { shadow, at, len } => {
                let end = at.saturating_add(len);
                if touches_other_shadow_same_sub(&same_sub, shadow, at, end) {
                    return Some(BlockOutcome::GpuCopySameSubAliasRefresh);
                }
                if touches_other_shadow(inflight_unmirrored, shadow, at, end) {
                    return Some(BlockOutcome::GpuCopyInflightAliasRefresh);
                }
            }
            AbstractStep::Run => return Some(BlockOutcome::Run),
        }
    }
    None
}

/// First differing offset and total differing byte count between two equal-len
/// slices.
pub(crate) fn diff_bytes(a: &[u8], b: &[u8]) -> Option<(usize, u8, u8, usize)> {
    let n = a.len().min(b.len());
    let mut first = None;
    let mut count = 0usize;
    for i in 0..n {
        if a[i] != b[i] {
            if first.is_none() {
                first = Some((i, a[i], b[i]));
            }
            count += 1;
        }
    }
    if a.len() != b.len() {
        if first.is_none() {
            first = Some((n, a.get(n).copied().unwrap_or(0), b.get(n).copied().unwrap_or(0)));
        }
        count += a.len().abs_diff(b.len());
    }
    first.map(|(off, x, y)| (off, x, y, count))
}

/// Verdict of a `VICTORY_GPU_COPIES_CHECK=N` sampled verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckVerdict {
    /// `gpu_dst` matched both `gpu_src` (when present) and the CPU reference copy.
    ExactMatch,
    /// `gpu_dst` matched `gpu_src` (GPU copy itself succeeded), and differed from
    /// the pre-list CPU reference only because an in-flight or same-submission
    /// GPU write touched `src` (the GPU copy observed fresher GPU-written bytes).
    GpuFresher {
        first_offset: usize,
        diff_bytes: usize,
    },
    /// GPU-to-GPU readback mismatch (`verify_dst != verify_src`): indicates a
    /// barrier, offset, or same-buffer overlap bug.
    GpuCopyMismatch {
        first_offset: usize,
        got: u8,
        expected: u8,
        diff_bytes: usize,
    },
    /// Upload-scratch GPU copy mismatch (`verify_dst != cpu_src`): indicates an
    /// upload or barrier bug.
    UploadMismatch {
        first_offset: usize,
        got: u8,
        expected: u8,
        diff_bytes: usize,
    },
    /// GPU-to-GPU copy matched `verify_src`, but `verify_dst != cpu_src` even
    /// though no in-flight or same-submission GPU write touched `src` (e.g.
    /// `from.buffer` missed a CPU write to `src`).
    CpuStaleMismatch {
        first_offset: usize,
        got: u8,
        expected: u8,
        diff_bytes: usize,
    },
}

/// Pure verdict classification for `VICTORY_GPU_COPIES_CHECK`.
pub(crate) fn classify_check(
    gpu_dst: &[u8],
    gpu_src: Option<&[u8]>,
    cpu_src: &[u8],
    from_scratch: bool,
    src_gpu_written: bool,
) -> CheckVerdict {
    if let Some(gs) = gpu_src
        && let Some((first_offset, got, expected, diff_bytes)) = diff_bytes(gpu_dst, gs)
    {
        return CheckVerdict::GpuCopyMismatch {
            first_offset,
            got,
            expected,
            diff_bytes,
        };
    }
    let Some((first_offset, got, expected, diff_bytes)) = diff_bytes(gpu_dst, cpu_src) else {
        return CheckVerdict::ExactMatch;
    };
    if from_scratch {
        return CheckVerdict::UploadMismatch {
            first_offset,
            got,
            expected,
            diff_bytes,
        };
    }
    if src_gpu_written {
        return CheckVerdict::GpuFresher {
            first_offset,
            diff_bytes,
        };
    }
    CheckVerdict::CpuStaleMismatch {
        first_offset,
        got,
        expected,
        diff_bytes,
    }
}

/// Per-frame GPU-copy stats (swapped on each frame-rate log line):
/// - 0: GPU copies recorded
/// - 1: GPU copy bytes
/// - 2: GPU-to-GPU copies
/// - 3: upload-to-GPU copies
/// - 4: same-buffer (`between`) bounces
/// - 5: copies mirrored into title RAM at submit (`free == true`)
/// - 6: copies deferred to GPU landing (`free == false`)
/// - 7: texture copies out of GPU-written buffer (`gpu_copy_source`)
/// - 8: small destination shadows materialized on demand
/// - 9: submission waits triggered by unmirrored GPU-copy reader/alias hazards
pub(crate) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Pure barrier-batching state machine for GPU buffer copies (`HostList`).
///
/// Tracks which host buffers have already been synchronized from prior
/// shading/vertex/index/indirect stages in the currently open copy batch,
/// which exact `(buffer_key, offset, end)` byte ranges have been read or
/// written by copies in this batch, and which destination buffers need a
/// batched post-copy barrier before the next draw/dispatch/indirect/close.
///
/// Consecutive non-overlapping copies share a single pre-copy barrier per
/// buffer and a single batched post-copy barrier group when the batch closes,
/// instead of emitting two global `SYNC_ALL / COMMON` barriers per copy.
#[derive(Default, Debug)]
pub(crate) struct CopyBarrierBatch {
    /// Buffers already synced from `ALL_SHADING | COPY -> COPY` for reading.
    pre_synced_read: Vec<usize>,
    /// Buffers already synced from `ALL_SHADING | INDEX_INPUT | EXECUTE_INDIRECT | COPY -> COPY`
    /// for writing (implies also synced for reading).
    pre_synced_rw: Vec<usize>,
    /// Exact `(buffer_key, offset, end)` byte ranges written by copies in this batch.
    written_ranges: Vec<(usize, u64, u64)>,
    /// Exact `(buffer_key, offset, end)` byte ranges read by copies in this batch.
    read_ranges: Vec<(usize, u64, u64)>,
    /// Distinct destination buffers needing `COPY -> general readers` on flush.
    post_general: Vec<usize>,
    /// Distinct CBV scratch buffers needing `COPY -> ALL_SHADING(CONSTANT_BUFFER)` on flush.
    post_cbv: Vec<usize>,
}

/// Kind of scoped buffer barrier to emit before a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreBarrierKind {
    /// Prior shader/copy writes to `src` must complete before `COPY_SOURCE` reads.
    /// (`SyncBefore = ALL_SHADING | COPY`, `SyncAfter = COPY`,
    /// `AccessBefore = UAV | COPY_DEST`, `AccessAfter = COPY_SOURCE`)
    FromShadingRead,
    /// Prior shader/vertex/index/indirect/copy reads & writes to `dst` must
    /// complete before `COPY_DEST` overwrites it.
    /// (`SyncBefore = ALL_SHADING | INDEX_INPUT | EXECUTE_INDIRECT | COPY`,
    /// `SyncAfter = COPY`, `AccessBefore = UAV | COPY_DEST`, `AccessAfter = COPY_DEST`)
    FromReadersWrite,
    /// An earlier copy in the same batch overlapped this buffer (RAW/WAR/WAW
    /// within the copy stage): cheap `COPY -> COPY` barrier only.
    CopyToCopy,
}

/// Pre-copy barriers required before recording one `CopyBufferRegion`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PreCopyPlan {
    pub(crate) src_barrier: Option<PreBarrierKind>,
    pub(crate) dst_barrier: Option<PreBarrierKind>,
}

impl PreCopyPlan {
    pub(crate) fn is_empty(self) -> bool {
        self.src_barrier.is_none() && self.dst_barrier.is_none()
    }
}

/// Post-copy buffers that need a batched barrier when the copy batch closes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PostCopyPlan {
    pub(crate) general: Vec<usize>,
    pub(crate) cbv_only: Vec<usize>,
}

impl PostCopyPlan {
    pub(crate) fn is_empty(&self) -> bool {
        self.general.is_empty() && self.cbv_only.is_empty()
    }
}

impl CopyBarrierBatch {
    pub(crate) fn is_open(&self) -> bool {
        !self.pre_synced_read.is_empty()
            || !self.pre_synced_rw.is_empty()
            || !self.post_general.is_empty()
            || !self.post_cbv.is_empty()
            || !self.written_ranges.is_empty()
            || !self.read_ranges.is_empty()
    }

    fn overlaps(ranges: &[(usize, u64, u64)], key: usize, off: u64, end: u64) -> bool {
        off < end && ranges.iter().any(|&(k, a, b)| k == key && a < end && off < b)
    }

    fn clear_ranges(&mut self, key: usize) {
        self.written_ranges.retain(|&(k, _, _)| k != key);
        self.read_ranges.retain(|&(k, _, _)| k != key);
    }

    /// Plans and updates batch state for one `CopyBufferRegion` from `src`
    /// (`None` when reading from CPU-filled upload scratch or a freshly-bounced
    /// `between` buffer) into `dst` (`None` when writing into a fresh `between`
    /// buffer or bump-allocated `cbv_scratch` that has no prior readers/writers
    /// in this recording).
    ///
    /// Note: callers MUST NOT pass `src` and `dst` with the same `buffer_key`
    /// simultaneously (same-buffer copies use a two-step `between` bounce).
    pub(crate) fn prepare_copy(
        &mut self,
        src: Option<(usize, u64, u64)>,
        dst: Option<(usize, u64, u64)>,
        post_general_dst: Option<usize>,
        post_cbv_dst: Option<usize>,
    ) -> PreCopyPlan {
        let mut plan = PreCopyPlan::default();
        if let Some((src_key, src_off, src_end)) = src {
            let synced =
                self.pre_synced_rw.contains(&src_key) || self.pre_synced_read.contains(&src_key);
            if !synced {
                plan.src_barrier = Some(PreBarrierKind::FromShadingRead);
                self.pre_synced_read.push(src_key);
                self.clear_ranges(src_key);
            } else if Self::overlaps(&self.written_ranges, src_key, src_off, src_end) {
                plan.src_barrier = Some(PreBarrierKind::CopyToCopy);
                self.clear_ranges(src_key);
            }
        }
        if let Some((dst_key, dst_off, dst_end)) = dst {
            let synced_rw = self.pre_synced_rw.contains(&dst_key);
            if !synced_rw {
                plan.dst_barrier = Some(PreBarrierKind::FromReadersWrite);
                self.pre_synced_rw.push(dst_key);
                self.clear_ranges(dst_key);
            } else if Self::overlaps(&self.written_ranges, dst_key, dst_off, dst_end)
                || Self::overlaps(&self.read_ranges, dst_key, dst_off, dst_end)
            {
                plan.dst_barrier = Some(PreBarrierKind::CopyToCopy);
                self.clear_ranges(dst_key);
            }
        }
        if let Some((src_key, src_off, src_end)) = src
            && src_off < src_end
        {
            self.read_ranges.push((src_key, src_off, src_end));
        }
        if let Some((dst_key, dst_off, dst_end)) = dst
            && dst_off < dst_end
        {
            self.written_ranges.push((dst_key, dst_off, dst_end));
        }
        if let Some(k) = post_general_dst
            && !self.post_general.contains(&k)
        {
            self.post_general.push(k);
        }
        if let Some(k) = post_cbv_dst
            && !self.post_general.contains(&k)
            && !self.post_cbv.contains(&k)
        {
            self.post_cbv.push(k);
        }
        plan
    }

    /// Closes the current copy batch (before a draw, dispatch, indirect clamp,
    /// title barrier, texture copy, or list close) and returns the buffers that
    /// require a post-copy barrier.
    pub(crate) fn flush(&mut self) -> PostCopyPlan {
        self.pre_synced_read.clear();
        self.pre_synced_rw.clear();
        self.written_ranges.clear();
        self.read_ranges.clear();
        let general = std::mem::take(&mut self.post_general);
        let mut cbv_only = std::mem::take(&mut self.post_cbv);
        cbv_only.retain(|k| !general.contains(k));
        PostCopyPlan { general, cbv_only }
    }
}

/// Per-frame GPU copy barrier telemetry (swapped on each frame-rate line):
/// - 0: pre-copy `Barrier` calls emitted
/// - 1: pre-copy individual buffer barriers (shading->copy)
/// - 2: intra-batch `COPY->COPY` buffer barriers
/// - 3: copies batched with zero pre-copy barriers
/// - 4: post-copy `Barrier` calls emitted
/// - 5: post-copy individual buffer barriers (general + cbv)
pub(crate) static BARRIER_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Per-frame GPU-chained unaligned CBV copy stats (swapped on each frame-rate line):
/// - 0: GPU-chained CBV copies total
/// - 1: GPU-chained CBV bytes
/// - 2: from `FillSource::RootCbv`
/// - 3: from `FillSource::TableCbv`
pub(crate) static CBV_GPU_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Per-frame CPU fallback counts by [`FallbackReason`].
pub(crate) static FALLBACKS: [AtomicU64; FallbackReason::COUNT] =
    [const { AtomicU64::new(0) }; FallbackReason::COUNT];

/// Cumulative `VICTORY_GPU_COPIES_CHECK` counters:
/// - 0: total checked
/// - 1: exact matches
/// - 2: GPU-fresher (in-flight / same-submission GPU write to `src`)
/// - 3: GPU-copy mismatches (`verify_dst != verify_src`)
/// - 4: upload mismatches (`verify_dst != cpu_src` on scratch path)
/// - 5: CPU-stale mismatches (`verify_dst != cpu_src` with no GPU write to `src`)
pub(crate) static CHECK_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Cumulative `VICTORY_GPU_COPIES_CHECK` counters for GPU-chained CBV copies:
/// `[checked, exact, mismatches]`
pub(crate) static CBV_CHECK_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Sequence counter for selecting every Nth GPU copy when checking.
pub(crate) static CHECK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Sequence counter for selecting every Nth GPU-chained CBV copy when checking.
pub(crate) static CBV_CHECK_SEQ: AtomicU64 = AtomicU64::new(0);

/// Pure sampling predicate for `VICTORY_GPU_COPIES_CHECK=N`.
pub(crate) fn should_sample(every: u64, seq: u64, len: usize, max_len: usize) -> bool {
    every > 0 && len > 0 && len <= max_len && seq % every == 0
}

/// Returns true if the next GPU copy of `len` bytes should be verified.
/// Zero atomic overhead when `VICTORY_GPU_COPIES_CHECK=0`.
pub(crate) fn should_check(len: usize) -> bool {
    let every = check_every();
    if every == 0 || len == 0 || len > MAX_CHECK_COPY_BYTES {
        return false;
    }
    let seq = CHECK_SEQ.fetch_add(1, Relaxed);
    should_sample(every, seq, len, MAX_CHECK_COPY_BYTES)
}

/// Returns true if the next GPU-chained CBV copy of `len` bytes should be verified.
/// Zero atomic overhead when `VICTORY_GPU_COPIES_CHECK=0`.
pub(crate) fn should_check_cbv(len: usize) -> bool {
    let every = check_every();
    if every == 0 || len == 0 || len > 65_536 {
        return false;
    }
    let seq = CBV_CHECK_SEQ.fetch_add(1, Relaxed);
    should_sample(every, seq, len, 65_536)
}

pub(crate) fn note_fallback(reason: FallbackReason) {
    FALLBACKS[reason as usize].fetch_add(1, Relaxed);
}

/// Logs the per-frame GPU copy and check summary on the frame-rate line.
pub(crate) fn log_frame_line(frames: f64) {
    if !enabled() {
        return;
    }
    let s: [f64; 10] = std::array::from_fn(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    let cbv: [f64; 4] = std::array::from_fn(|i| CBV_GPU_STATS[i].swap(0, Relaxed) as f64 / frames);
    let b: [f64; 6] = std::array::from_fn(|i| BARRIER_STATS[i].swap(0, Relaxed) as f64 / frames);
    let f: [f64; FallbackReason::COUNT] =
        std::array::from_fn(|i| FALLBACKS[i].swap(0, Relaxed) as f64 / frames);
    let fb_total: f64 = f.iter().sum();
    tracing::info!(
        "GPU buffer copies per frame (VICTORY_GPU_COPIES=1): {:.1} ({:.1} KB; {:.1} gpu->gpu, {:.1} upload->gpu, \
         {:.1} same-buf, {:.1} mirrored, {:.1} deferred-to-relay, {:.1} tex-src, {:.1} auto-dst, {:.1} reader-waits; \
         cbv-gpu {:.1} [{:.1} KB: root {:.1}, table {:.1}]; \
         barriers pre {:.1} ({:.1} buf, {:.1} c2c, {:.1} batched-free) post {:.1} ({:.1} buf)); \
         CPU fallbacks {:.1} (no-dst-shadow {:.1}, in-place {:.1}, too-large {:.1}, oob {:.1}, alloc {:.1})",
        s[0],
        s[1] / 1024.0,
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        s[8],
        s[9],
        cbv[0],
        cbv[1] / 1024.0,
        cbv[2],
        cbv[3],
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        fb_total,
        f[FallbackReason::NoDstShadow as usize],
        f[FallbackReason::InPlace as usize],
        f[FallbackReason::TooLarge as usize],
        f[FallbackReason::OutOfBounds as usize],
        f[FallbackReason::NoHostOrAlloc as usize],
    );
    let every = check_every();
    if every > 0 {
        let c: [u64; 6] = std::array::from_fn(|i| CHECK_STATS[i].load(Relaxed));
        let cb: [u64; 3] = std::array::from_fn(|i| CBV_CHECK_STATS[i].load(Relaxed));
        tracing::info!(
            "GPU copy check since start (VICTORY_GPU_COPIES_CHECK={every}): {} checked, {} exact, {} gpu-fresher, \
             {} mismatches (gpu-copy {}, upload {}, cpu-stale {}); cbv-gpu: {} checked, {} exact, {} mismatches",
            c[0],
            c[1],
            c[2],
            c[3] + c[4] + c[5],
            c[3],
            c[4],
            c[5],
            cb[0],
            cb[1],
            cb[2],
        );
    }
    log_diag_lines();
}

/// Bitmask explaining why a GPU copy skipped CPU mirroring (`deferred-to-relay`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeferredReasons(pub(crate) u8);

impl DeferredReasons {
    pub(crate) const WC_UNCOMPARED: u8 = 1 << 0;
    pub(crate) const SRC_AIR: u8 = 1 << 1;
    pub(crate) const DST_AIR: u8 = 1 << 2;
    pub(crate) const SRC_UNMIRRORED: u8 = 1 << 3;
    pub(crate) const DST_UNMIRRORED: u8 = 1 << 4;
    pub(crate) const SRC_SAME_SUB: u8 = 1 << 5;
    pub(crate) const DST_UNMAPPED: u8 = 1 << 6;

    pub(crate) fn format(self) -> String {
        const NAMES: [(u8, &str); 7] = [
            (DeferredReasons::WC_UNCOMPARED, "wc-uncompared"),
            (DeferredReasons::SRC_AIR, "src-air"),
            (DeferredReasons::DST_AIR, "dst-air"),
            (DeferredReasons::SRC_UNMIRRORED, "src-unmirrored"),
            (DeferredReasons::DST_UNMIRRORED, "dst-unmirrored"),
            (DeferredReasons::SRC_SAME_SUB, "src-same-sub"),
            (DeferredReasons::DST_UNMAPPED, "dst-unmapped"),
        ];
        let mut out = String::new();
        for (bit, name) in NAMES {
            if self.0 & bit != 0 {
                if !out.is_empty() {
                    out.push('+');
                }
                out.push_str(name);
            }
        }
        if out.is_empty() {
            out.push_str("none");
        }
        out
    }
}

/// Pure deduplicated tracker for deferred-to-relay GPU copies (`VICTORY_GPU_COPIES_LOG=1`).
#[derive(Default)]
pub(crate) struct DeferredCopyTracker {
    /// `(src, dst, len, reasons_union, count)`
    seen: Vec<(usize, usize, usize, u8, u64)>,
}

impl DeferredCopyTracker {
    /// Records one deferred `(src, dst, len, reasons)`. Returns `Some(distinct_index)`
    /// (1-based, `<= 16`) when this distinct key should be logged immediately.
    pub(crate) fn record(
        &mut self,
        src: usize,
        dst: usize,
        len: usize,
        reasons: DeferredReasons,
    ) -> Option<usize> {
        if let Some(entry) = self.seen.iter_mut().find(|e| (e.0, e.1, e.2) == (src, dst, len)) {
            entry.3 |= reasons.0;
            entry.4 += 1;
            return None;
        }
        if self.seen.len() < 256 {
            self.seen.push((src, dst, len, reasons.0, 1));
            let n = self.seen.len();
            if n <= 16 {
                return Some(n);
            }
        }
        None
    }

    pub(crate) fn distinct_len(&self) -> usize {
        self.seen.len()
    }

    pub(crate) fn format_top(&self, limit: usize) -> String {
        let mut most = self.seen.clone();
        most.sort_unstable_by_key(|s| std::cmp::Reverse(s.4));
        most.iter()
            .take(limit)
            .map(|s| {
                format!(
                    "{:#x}->{:#x}+{:#x}(mod256={:#x},{}) {}x",
                    s.0,
                    s.1,
                    s.2,
                    s.1 & 0xff,
                    DeferredReasons(s.3).format(),
                    s.4
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Pure deduplicated tracker for `Step::Fill` hits on `touches_unmirrored`
/// (`VICTORY_GPU_COPIES_LOG=1`).
#[derive(Default)]
pub(crate) struct FillBlockTracker {
    /// `(fill_src, fill_len, source, copy_from, copy_to, from_same_sub, count)`
    seen: Vec<(usize, usize, FillSource, usize, usize, bool, u64)>,
}

impl FillBlockTracker {
    /// Records one blocked `Step::Fill`. Returns `Some(distinct_index)` (1-based,
    /// `<= 16`) when this distinct entry should be logged immediately.
    pub(crate) fn record(
        &mut self,
        fill_src: usize,
        fill_len: usize,
        source: FillSource,
        copy_from: usize,
        copy_to: usize,
        from_same_sub: bool,
    ) -> Option<usize> {
        let key = (fill_src, fill_len, source, copy_from, copy_to, from_same_sub);
        if let Some(entry) = self
            .seen
            .iter_mut()
            .find(|e| (e.0, e.1, e.2, e.3, e.4, e.5) == key)
        {
            entry.6 += 1;
            return None;
        }
        if self.seen.len() < 256 {
            self.seen.push((fill_src, fill_len, source, copy_from, copy_to, from_same_sub, 1));
            let n = self.seen.len();
            if n <= 16 {
                return Some(n);
            }
        }
        None
    }

    pub(crate) fn distinct_len(&self) -> usize {
        self.seen.len()
    }

    pub(crate) fn format_top(&self, limit: usize) -> String {
        let mut most = self.seen.clone();
        most.sort_unstable_by_key(|s| std::cmp::Reverse(s.6));
        most.iter()
            .take(limit)
            .map(|s| {
                let where_from = if s.5 { "same-sub" } else { "inflight" };
                format!(
                    "{}[{:#x}+{:#x} mod256={:#x}] vs {where_from}[{:#x}..{:#x}] {}x",
                    s.2.as_str(),
                    s.0,
                    s.1,
                    s.0 & 0xff,
                    s.3,
                    s.4,
                    s.6
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Cumulative counters for deferred-to-relay GPU copies (`VICTORY_GPU_COPIES_LOG=1`):
/// `[total, wc_uncompared, src_air, dst_air, src_unmirrored, dst_unmirrored, src_same_sub, dst_unmapped]`
static DEFERRED_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static DEFERRED_SEEN: Mutex<Option<DeferredCopyTracker>> = Mutex::new(None);

/// Cumulative counters for `Step::Fill` blocks on `touches_unmirrored`
/// (`VICTORY_GPU_COPIES_LOG=1`):
/// `[total, same_sub, inflight, root_cbv, table_cbv, tex_footprint]`
static FILL_BLOCK_COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static FILL_BLOCK_SEEN: Mutex<Option<FillBlockTracker>> = Mutex::new(None);

/// Records a deferred-to-relay GPU copy when `VICTORY_GPU_COPIES_LOG=1`.
/// Returns `Some(distinct_index)` when this distinct copy should be logged now.
pub(crate) fn note_deferred_copy(
    src: usize,
    dst: usize,
    len: usize,
    reasons: DeferredReasons,
) -> Option<usize> {
    if !diag_log() {
        return None;
    }
    DEFERRED_COUNTS[0].fetch_add(1, Relaxed);
    for bit in 0..7u8 {
        if reasons.0 & (1 << bit) != 0 {
            DEFERRED_COUNTS[1 + usize::from(bit)].fetch_add(1, Relaxed);
        }
    }
    let mut guard = DEFERRED_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(DeferredCopyTracker::default)
        .record(src, dst, len, reasons)
}

/// Records a `Step::Fill` blocked by `touches_unmirrored` when `VICTORY_GPU_COPIES_LOG=1`.
/// Returns `Some(distinct_index)` when this distinct block should be logged now.
pub(crate) fn note_fill_block(
    fill_src: usize,
    fill_len: usize,
    source: FillSource,
    copy_from: usize,
    copy_to: usize,
    from_same_sub: bool,
) -> Option<usize> {
    if !diag_log() {
        return None;
    }
    FILL_BLOCK_COUNTS[0].fetch_add(1, Relaxed);
    FILL_BLOCK_COUNTS[if from_same_sub { 1 } else { 2 }].fetch_add(1, Relaxed);
    FILL_BLOCK_COUNTS[3 + usize::from(source as u8)].fetch_add(1, Relaxed);
    let mut guard = FILL_BLOCK_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(FillBlockTracker::default)
        .record(fill_src, fill_len, source, copy_from, copy_to, from_same_sub)
}

/// Emits concise cumulative diagnostic summaries on the frame-rate line when
/// `VICTORY_GPU_COPIES_LOG=1`.
fn log_diag_lines() {
    if !diag_log() {
        return;
    }
    let d: [u64; 8] = std::array::from_fn(|i| DEFERRED_COUNTS[i].load(Relaxed));
    let (d_distinct, d_top) = {
        let guard = DEFERRED_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(t) => (t.distinct_len(), t.format_top(6)),
            None => (0, String::new()),
        }
    };
    tracing::info!(
        "deferred GPU copies since start (VICTORY_GPU_COPIES_LOG=1): {} total \
         (wc-uncompared {}, src-air {}, dst-air {}, src-unmirrored {}, dst-unmirrored {}, src-same-sub {}, dst-unmapped {}); \
         {d_distinct} distinct, top: {d_top}",
        d[0],
        d[1],
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
    );
    let fb: [u64; 6] = std::array::from_fn(|i| FILL_BLOCK_COUNTS[i].load(Relaxed));
    let (fb_distinct, fb_top) = {
        let guard = FILL_BLOCK_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            Some(t) => (t.distinct_len(), t.format_top(6)),
            None => (0, String::new()),
        }
    };
    tracing::info!(
        "unmirrored-blocked Step::Fill since start (VICTORY_GPU_COPIES_LOG=1): {} total \
         (same-sub {}, inflight {}; root-cbv {}, table-cbv {}, tex-footprint {}); \
         {fb_distinct} distinct, top: {fb_top}",
        fb[0],
        fb[1],
        fb[2],
        fb[3],
        fb[4],
        fb[5],
    );
}

/// Pure deduplicated tracker for `Step::Copy` blocks (Step 1 release
/// diagnostics via `VICTORY_BLOCKED_COPY_LOG=1`, plus cheap counters always).
#[derive(Default)]
pub(crate) struct BlockedCopyTracker {
    /// `(src_page, dst_page, len, count, by_src, by_dst)`
    seen: Vec<(usize, usize, usize, u64, bool, bool)>,
}

impl BlockedCopyTracker {
    /// Records one blocked `(src, dst, len)`. Returns `Some(distinct_index)`
    /// (1-based, `<= 16`) when this distinct key should be logged immediately.
    pub(crate) fn record(
        &mut self,
        src: usize,
        dst: usize,
        len: usize,
        by_src: bool,
        by_dst: bool,
    ) -> Option<usize> {
        let key = (src & !0xfff, dst & !0xfff, len);
        if let Some(entry) = self.seen.iter_mut().find(|e| (e.0, e.1, e.2) == key) {
            entry.3 += 1;
            return None;
        }
        if self.seen.len() < 256 {
            self.seen.push((key.0, key.1, key.2, 1, by_src, by_dst));
            let n = self.seen.len();
            if n <= 16 {
                return Some(n);
            }
        }
        None
    }

    pub(crate) fn distinct_len(&self) -> usize {
        self.seen.len()
    }

    /// Formats up to `limit` most frequent blocking `(src_page -> dst_page + len)` entries.
    pub(crate) fn format_top(&self, limit: usize) -> String {
        let mut most = self.seen.clone();
        most.sort_unstable_by_key(|s| std::cmp::Reverse(s.3));
        most.iter()
            .take(limit)
            .map(|s| {
                let side = match (s.4, s.5) {
                    (true, true) => "src+dst",
                    (true, false) => "src",
                    (false, true) => "dst",
                    (false, false) => "other",
                };
                format!("{:#x}->{:#x}+{:#x}({side}) {}x", s.0, s.1, s.2, s.3)
            })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Cheap cumulative counters for CPU `Step::Copy` blocks (always compiled,
/// zero overhead on non-blocking copies):
/// - 0: total blocked copies
/// - 1: blocked by `src` only (i.e. `!by_dst` and `fill_ahead` refused `src`)
/// - 2: blocked by `dst` only
/// - 3: blocked by both `src` and `dst`
/// - 4: `src` had a carded shadow
/// - 5: `dst` had a carded shadow
/// - 6: checked after wait (`VICTORY_BLOCKED_COPY_LOG=1`)
/// - 7: source bytes changed after wait
/// - 8: destination bytes changed after wait
pub(crate) static BLOCKED_COPY_COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

static BLOCKED_SEEN: Mutex<Option<BlockedCopyTracker>> = Mutex::new(None);

/// Records cheap blocked-copy classification counters and (when
/// `VICTORY_BLOCKED_COPY_LOG=1`) tracks distinct blocking `(src, dst, len)`
/// copies. Returns `true` when this distinct copy should be logged now.
pub(crate) fn note_blocked_copy(
    src: usize,
    dst: usize,
    len: usize,
    by_src: bool,
    by_dst: bool,
    src_carded: bool,
    dst_carded: bool,
) -> bool {
    BLOCKED_COPY_COUNTS[0].fetch_add(1, Relaxed);
    match (by_src, by_dst) {
        (true, false) => {
            BLOCKED_COPY_COUNTS[1].fetch_add(1, Relaxed);
        }
        (false, true) => {
            BLOCKED_COPY_COUNTS[2].fetch_add(1, Relaxed);
        }
        (true, true) => {
            BLOCKED_COPY_COUNTS[3].fetch_add(1, Relaxed);
        }
        (false, false) => {}
    }
    if src_carded {
        BLOCKED_COPY_COUNTS[4].fetch_add(1, Relaxed);
    }
    if dst_carded {
        BLOCKED_COPY_COUNTS[5].fetch_add(1, Relaxed);
    }
    if !blocked_copy_log() {
        return false;
    }
    let mut guard = BLOCKED_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(BlockedCopyTracker::default)
        .record(src, dst, len, by_src, by_dst)
        .is_some()
}

/// Logs the release blocked-copy summary on the frame-rate line when either
/// `VICTORY_BLOCKED_COPY_LOG=1` or any CPU `Step::Copy` blocked.
pub(crate) fn log_blocked_copy_line() {
    let total = BLOCKED_COPY_COUNTS[0].load(Relaxed);
    let log_detail = blocked_copy_log();
    if total == 0 && !log_detail {
        return;
    }
    let src_only = BLOCKED_COPY_COUNTS[1].load(Relaxed);
    let dst_only = BLOCKED_COPY_COUNTS[2].load(Relaxed);
    let both = BLOCKED_COPY_COUNTS[3].load(Relaxed);
    let src_carded = BLOCKED_COPY_COUNTS[4].load(Relaxed);
    let dst_carded = BLOCKED_COPY_COUNTS[5].load(Relaxed);
    if log_detail {
        let checked = BLOCKED_COPY_COUNTS[6].load(Relaxed);
        let src_changed = BLOCKED_COPY_COUNTS[7].load(Relaxed);
        let dst_changed = BLOCKED_COPY_COUNTS[8].load(Relaxed);
        let (distinct, top) = {
            let guard = BLOCKED_SEEN.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                Some(t) => (t.distinct_len(), t.format_top(6)),
                None => (0, String::new()),
            }
        };
        tracing::info!(
            "blocked CPU buffer copies since start (VICTORY_BLOCKED_COPY_LOG=1): {total} total \
             (src-only {src_only}, dst-only {dst_only}, both {both}; carded src {src_carded}, dst {dst_carded}); \
             {checked} checked after wait (src changed {src_changed}, dst changed {dst_changed}); \
             {distinct} distinct, top: {top}"
        );
    } else if enabled() {
        tracing::info!(
            "blocked CPU buffer copies since start: {total} total (src-only {src_only}, dst-only {dst_only}, \
             both {both}; carded src {src_carded}, dst {dst_carded})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shadow(resource_key: usize, written: bool, carded: bool) -> ShadowInfo {
        ShadowInfo {
            resource_key,
            in_place: false,
            written,
            carded,
            fits: true,
        }
    }

    #[test]
    fn env_parsing_defaults_and_values() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some("true")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 ")));

        assert_eq!(parse_check_every(None), 0);
        assert_eq!(parse_check_every(Some("0")), 0);
        assert_eq!(parse_check_every(Some("abc")), 0);
        assert_eq!(parse_check_every(Some("64")), 64);
        assert_eq!(parse_check_every(Some(" 128 ")), 128);

        assert!(!parse_blocked_copy_log(None));
        assert!(!parse_blocked_copy_log(Some("0")));
        assert!(parse_blocked_copy_log(Some("1")));

        assert!(!parse_diag_log(None));
        assert!(!parse_diag_log(Some("0")));
        assert!(parse_diag_log(Some("1")));
        assert!(parse_diag_log(Some(" 1 ")));
    }

    #[test]
    fn plan_copy_selects_gpu_upload_and_fallbacks() {
        let heap = shadow(0x100, true, true);
        let small_dst = shadow(0x200, false, false);
        let ro_src = shadow(0x300, false, true);
        let in_place = ShadowInfo { in_place: true, ..heap };
        let oob = ShadowInfo { fits: false, ..heap };

        assert_eq!(plan_copy(0, Some(heap), Some(heap)), CopyPlan::Noop);
        assert_eq!(
            plan_copy(4096, None, Some(heap)),
            CopyPlan::Fallback(FallbackReason::NoDstShadow)
        );
        assert_eq!(
            plan_copy(4096, Some(in_place), Some(heap)),
            CopyPlan::Fallback(FallbackReason::InPlace)
        );
        assert_eq!(
            plan_copy(4096, Some(oob), Some(heap)),
            CopyPlan::Fallback(FallbackReason::OutOfBounds)
        );
        // GPU-to-GPU across distinct buffers.
        assert_eq!(
            plan_copy(20_480, Some(small_dst), Some(heap)),
            CopyPlan::GpuToGpu { same_buffer: false }
        );
        // GPU-to-GPU within the same buffer requires `between` bounce.
        assert_eq!(
            plan_copy(20_480, Some(heap), Some(heap)),
            CopyPlan::GpuToGpu { same_buffer: true }
        );
        // GPU-to-GPU above MAX_GPU_TO_GPU_COPY_BYTES falls back.
        assert_eq!(
            plan_copy(MAX_GPU_TO_GPU_COPY_BYTES + 1, Some(small_dst), Some(heap)),
            CopyPlan::Fallback(FallbackReason::TooLarge)
        );
        // CPU-only source (no shadow or unwritten shadow) uses UploadToGpu up to 8 MiB.
        assert_eq!(plan_copy(4096, Some(heap), None), CopyPlan::UploadToGpu);
        assert_eq!(plan_copy(4096, Some(heap), Some(ro_src)), CopyPlan::UploadToGpu);
        assert_eq!(
            plan_copy(MAX_UPLOAD_COPY_BYTES + 1, Some(heap), None),
            CopyPlan::Fallback(FallbackReason::TooLarge)
        );
    }

    #[test]
    fn classify_wait_distinguishes_gpu_src_and_cpu_src() {
        let written = vec![(0x1000_0000, 0x1ae0_0000)]; // 174 MiB shared heap

        // GPU-to-GPU copy inside the 174 MiB heap: never blocks on its own!
        assert_eq!(
            classify_wait(&written, 0x1010_0000, 0x1020_0000, 20_480, false, false),
            CopyWait::ForReaders
        );
        // Upload-to-GPU copy FROM outside the heap INTO the 174 MiB heap: does NOT block!
        assert_eq!(
            classify_wait(&written, 0x1010_0000, 0x2000_0000, 4096, true, false),
            CopyWait::ForReaders
        );
        // Upload-to-GPU copy whose CPU-read `src` IS in `written`: MUST wait.
        assert_eq!(
            classify_wait(&written, 0x2000_0000, 0x1020_0000, 4096, true, false),
            CopyWait::Yes
        );
        // Completely disjoint copy: free to mirror at submit time.
        assert_eq!(
            classify_wait(&written, 0x3000_0000, 0x2000_0000, 4096, true, false),
            CopyWait::No
        );
        // Disjoint GPU-to-GPU copy whose source is an uncompared WC card buffer
        // (`VICTORY_SKIP_WC_COMPARE=1`): must NOT mirror stale title RAM (`ForReaders`).
        assert_eq!(
            classify_wait(&written, 0x3000_0000, 0x2000_0000, 4096, false, true),
            CopyWait::ForReaders
        );
    }

    #[test]
    fn evaluate_steps_enforces_ordering_and_aliasing_without_spurious_blocks() {
        let heap_written = vec![(0x1000_0000, 0x1ae0_0000)];
        let allow_all = |_, _| true;

        // 1. GPU-to-GPU copy inside the 174 MiB heap + refresh of SAME shadow: NO WAIT!
        let steps = [
            AbstractStep::Refresh { shadow: 1, at: 0x1010_0000, len: 4096 },
            AbstractStep::GpuCopy {
                dst_shadow: 1,
                dst: 0x1010_0000,
                src: 0x1020_0000,
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
            AbstractStep::Refresh { shadow: 1, at: 0x1010_0000, len: 4096 },
        ];
        assert_eq!(evaluate_steps(&heap_written, &[], &steps, allow_all), None);

        // 2. Fill BEFORE the GPU copy reads pre-copy bytes: NO WAIT!
        let steps_before = [
            AbstractStep::Fill { src: 0x1010_0000, len: 256 },
            AbstractStep::GpuCopy {
                dst_shadow: 1,
                dst: 0x1010_0000,
                src: 0x1020_0000,
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
        ];
        assert_eq!(evaluate_steps(&heap_written, &[], &steps_before, allow_all), None);

        // 3. Fill AFTER an unmirrored GPU copy reading its destination: MUST WAIT!
        let steps_after = [
            AbstractStep::GpuCopy {
                dst_shadow: 1,
                dst: 0x1010_0000,
                src: 0x1020_0000,
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
            AbstractStep::Fill { src: 0x1010_0100, len: 256 },
        ];
        assert_eq!(
            evaluate_steps(&heap_written, &[], &steps_after, allow_all),
            Some(BlockOutcome::GpuCopySameSubReader)
        );

        // 4. Refresh of a DIFFERENT aliased shadow after unmirrored GPU copy: MUST WAIT!
        let steps_alias = [
            AbstractStep::GpuCopy {
                dst_shadow: 1,
                dst: 0x1010_0000,
                src: 0x1020_0000,
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
            AbstractStep::Refresh { shadow: 2, at: 0x1010_0000, len: 256 },
        ];
        assert_eq!(
            evaluate_steps(&heap_written, &[], &steps_alias, allow_all),
            Some(BlockOutcome::GpuCopySameSubAliasRefresh)
        );

        // 5. In-flight unmirrored GPU copy blocks a subsequent submission's Fill,
        //    CpuCopy, Texture, Plane, and aliased-shadow Refresh, but does NOT block
        //    unrelated Fills elsewhere in the 174 MiB heap or same-shadow Refresh!
        let inflight = vec![(1usize, 0x1010_0000usize, 0x1010_1000usize)];
        assert_eq!(
            evaluate_steps(&heap_written, &inflight, &[AbstractStep::Fill { src: 0x1010_0200, len: 64 }], allow_all),
            Some(BlockOutcome::GpuCopyInflightFill)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &inflight, &[AbstractStep::Fill { src: 0x1050_0000, len: 64 }], allow_all),
            None
        );
        assert_eq!(
            evaluate_steps(&[], &inflight, &[AbstractStep::CpuCopy { dst: 0x3000_0000, src: 0x1010_0200, len: 64 }], allow_all),
            Some(BlockOutcome::GpuCopySameSubReader)
        );
        assert_eq!(
            evaluate_steps(&[], &inflight, &[AbstractStep::Texture { at: 0x1010_0200, len: 64 }], allow_all),
            Some(BlockOutcome::GpuCopySameSubReader)
        );
        assert_eq!(
            evaluate_steps(&[], &inflight, &[AbstractStep::Plane { at: 0x1010_0200, len: 64 }], allow_all),
            Some(BlockOutcome::GpuCopySameSubReader)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &inflight, &[AbstractStep::Refresh { shadow: 2, at: 0x1010_0000, len: 64 }], allow_all),
            Some(BlockOutcome::GpuCopyInflightAliasRefresh)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &inflight, &[AbstractStep::Refresh { shadow: 1, at: 0x1010_0000, len: 64 }], allow_all),
            None
        );

        // 6. CpuCopy, Texture, Plane, Run, and CpuCopy reading an unmirrored GpuCopy dst.
        assert_eq!(
            evaluate_steps(
                &heap_written,
                &[],
                &[AbstractStep::CpuCopy { dst: 0x1010_0000, src: 0x2000_0000, len: 64 }],
                allow_all,
            ),
            Some(BlockOutcome::CpuCopy)
        );
        assert_eq!(
            evaluate_steps(
                &heap_written,
                &[],
                &[
                    AbstractStep::GpuCopy {
                        dst_shadow: 1,
                        dst: 0x1010_0000,
                        src: 0x1020_0000,
                        len: 4096,
                        needs_cpu_src: false,
                        src_wc_uncompared: false,
                    },
                    AbstractStep::CpuCopy { dst: 0x3000_0000, src: 0x1010_0000, len: 64 },
                ],
                allow_all,
            ),
            Some(BlockOutcome::GpuCopySameSubReader)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &[], &[AbstractStep::Texture { at: 0x1010_0000, len: 64 }], allow_all),
            Some(BlockOutcome::Texture)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &[], &[AbstractStep::Plane { at: 0x1010_0000, len: 64 }], allow_all),
            Some(BlockOutcome::Texture)
        );
        assert_eq!(
            evaluate_steps(&heap_written, &[], &[AbstractStep::Run], allow_all),
            Some(BlockOutcome::Run)
        );

        // 7. Chained GPU copies: heap -> B (outside heap) -> C (outside heap), followed by Fill(C) MUST WAIT!
        let steps_chained = [
            AbstractStep::GpuCopy {
                dst_shadow: 2,
                dst: 0x3000_0000,
                src: 0x1020_0000, // in heap_written -> B is unmirrored
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
            AbstractStep::GpuCopy {
                dst_shadow: 3,
                dst: 0x4000_0000,
                src: 0x3000_0000, // reads unmirrored B -> C must also be unmirrored
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: false,
            },
            AbstractStep::Fill { src: 0x4000_0100, len: 64 },
        ];
        assert_eq!(
            evaluate_steps(&heap_written, &[], &steps_chained, allow_all),
            Some(BlockOutcome::GpuCopySameSubReader)
        );
        // Same chain without the trailing Fill does NOT wait.
        assert_eq!(
            evaluate_steps(&heap_written, &[], &steps_chained[..2], allow_all),
            None
        );

        // 8. Disjoint GPU copy from an uncompared WC card buffer cannot become
        //    mirrored by draining unrelated flights in `written`, so a same-sub
        //    reader must NOT spuriously drain all flights. An *in-flight* WC
        //    GPU copy (already submitted in an earlier flight) DOES block until
        //    that specific flight lands.
        let steps_wc = [
            AbstractStep::GpuCopy {
                dst_shadow: 4,
                dst: 0x5000_0000,
                src: 0x6000_0000,
                len: 4096,
                needs_cpu_src: false,
                src_wc_uncompared: true,
            },
            AbstractStep::Fill { src: 0x5000_0100, len: 64 },
        ];
        assert_eq!(evaluate_steps(&heap_written, &[], &steps_wc, allow_all), None);
        assert_eq!(evaluate_steps(&[], &[], &steps_wc, allow_all), None);
        assert_eq!(
            evaluate_steps(
                &heap_written,
                &[(4, 0x5000_0000, 0x5000_1000)],
                &[AbstractStep::Fill { src: 0x5000_0100, len: 64 }],
                allow_all,
            ),
            Some(BlockOutcome::GpuCopyInflightFill)
        );

        // 9. Empty written + empty inflight ALWAYS returns None (termination guarantee for relay_wait).
        assert_eq!(evaluate_steps(&[], &[], &steps_after, |_, _| false), None);
    }

    #[test]
    fn exact_range_overlap_and_active_dst_tracker_invariants() {
        // Exact byte-range boundary checks: adjacent ranges do NOT overlap,
        // 1-byte intersection at either edge DOES overlap.
        let unmirrored = vec![(10usize, 0x14ed_edee0usize, 0x14ed_ee6e0usize)];
        assert!(!touches_unmirrored(&unmirrored, 0x14ed_ed000, 0x14ed_edee0));
        assert!(!touches_unmirrored(&unmirrored, 0x14ed_ee6e0, 0x14ed_ef000));
        assert!(!touches_unmirrored(&unmirrored, 0x14ed_edee0, 0x14ed_edee0));
        assert!(touches_unmirrored(&unmirrored, 0x14ed_ededf, 0x14ed_edee1));
        assert!(touches_unmirrored(&unmirrored, 0x14ed_ee6df, 0x14ed_ee6e1));
        assert!(touches_unmirrored(&unmirrored, 0x14ed_ec000, 0x14ed_fc000)); // 64 KiB root-CBV sweep

        // ActiveDstTracker: same shadow hit, adjacent non-overlap miss,
        // multi-shadow alias refusal, and TTL expiration.
        let mut active = ActiveDstTracker::default();
        active.record(100, 0x14ed_edee0, 0x14ed_ee6e0, 10);
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_ed000, 0x14ed_edee0, 10),
            ActiveDstMatch::None
        );
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_ee6e0, 0x14ed_ef000, 10),
            ActiveDstMatch::None
        );
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_edee0, 0x14ed_ee6e0, 10),
            ActiveDstMatch::SameShadow
        );
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_ecfa0, 0x14ed_ecfa0 + 65536, 12),
            ActiveDstMatch::SameShadow
        );
        // Different shadow covering the same address -> AliasedOtherShadow (must not GPU-copy wrong shadow).
        assert_eq!(
            active.match_for_shadow(200, 0x14ed_edee0, 0x14ed_ee6e0, 12),
            ActiveDstMatch::AliasedOtherShadow
        );
        // After ACTIVE_DST_TTL_FRAMES expires, entry no longer matches.
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_edee0, 0x14ed_ee6e0, 10 + ACTIVE_DST_TTL_FRAMES + 1),
            ActiveDstMatch::None
        );
        // Refreshing the entry keeps it live.
        active.record(100, 0x14ed_edee0, 0x14ed_ee6e0, 25);
        assert_eq!(
            active.match_for_shadow(100, 0x14ed_edee0, 0x14ed_ee6e0, 26),
            ActiveDstMatch::SameShadow
        );

        // Per-flight unblocking simulation (relay_exact): flight 1 wrote 0x5000..0x5800,
        // flight 2 wrote 0x9000..0x9800. A fill reading 0x5000..0x5800 blocks while
        // flight 1 is in flight and unblocks immediately when flight 1 lands, even
        // though flight 2 is still in flight.
        let both_flights = vec![(1, 0x5000, 0x5800), (2, 0x9000, 0x9800)];
        let only_flight2 = vec![(2, 0x9000, 0x9800)];
        let fill = [AbstractStep::Fill { src: 0x5000, len: 0x800 }];
        assert_eq!(
            evaluate_steps(&[], &both_flights, &fill, |_, _| true),
            Some(BlockOutcome::GpuCopyInflightFill)
        );
        assert_eq!(evaluate_steps(&[], &only_flight2, &fill, |_, _| true), None);
    }

    #[test]
    fn classify_check_distinguishes_exact_fresher_and_real_mismatches() {
        let a = [1u8, 2, 3, 4];
        let b = [1u8, 2, 9, 4];

        assert_eq!(classify_check(&a, Some(&a), &a, false, false), CheckVerdict::ExactMatch);
        assert_eq!(classify_check(&a, None, &a, true, false), CheckVerdict::ExactMatch);
        // GPU copy itself produced wrong bytes vs verify_src.
        assert_eq!(
            classify_check(&b, Some(&a), &a, false, true),
            CheckVerdict::GpuCopyMismatch {
                first_offset: 2,
                got: 9,
                expected: 3,
                diff_bytes: 1,
            }
        );
        // Upload scratch mismatch.
        assert_eq!(
            classify_check(&b, None, &a, true, false),
            CheckVerdict::UploadMismatch {
                first_offset: 2,
                got: 9,
                expected: 3,
                diff_bytes: 1,
            }
        );
        // GPU-to-GPU saw fresher GPU-written bytes while in-flight/same-sub wrote src.
        assert_eq!(
            classify_check(&b, Some(&b), &a, false, true),
            CheckVerdict::GpuFresher {
                first_offset: 2,
                diff_bytes: 1,
            }
        );
        // GPU-to-GPU differed from CPU without any GPU write to src -> stale src shadow!
        assert_eq!(
            classify_check(&b, Some(&b), &a, false, false),
            CheckVerdict::CpuStaleMismatch {
                first_offset: 2,
                got: 9,
                expected: 3,
                diff_bytes: 1,
            }
        );
    }

    #[test]
    fn blocked_copy_tracker_deduplicates_and_ranks_top() {
        let mut tracker = BlockedCopyTracker::default();
        assert_eq!(tracker.record(0x1000_0040, 0x2000_0080, 2048, true, false), Some(1));
        assert_eq!(tracker.record(0x1000_0f00, 0x2000_0010, 2048, true, false), None);
        assert_eq!(tracker.record(0x3000_0000, 0x4000_0000, 20480, false, true), Some(2));
        assert_eq!(tracker.record(0x3000_0000, 0x4000_0000, 20480, false, true), None);
        assert_eq!(tracker.record(0x3000_0000, 0x4000_0000, 20480, false, true), None);
        assert_eq!(tracker.distinct_len(), 2);
        let top = tracker.format_top(2);
        assert!(top.starts_with("0x30000000->0x40000000+0x5000(dst) 3x, 0x10000000->0x20000000+0x800(src) 2x"), "{top}");
    }

    #[test]
    fn diag_trackers_deduplicate_and_report_exact_overlaps() {
        let unmirrored = vec![(1usize, 0x14ed_edee0usize, 0x14ed_ee6e0usize)];
        assert_eq!(find_unmirrored_overlap(&unmirrored, 0x14ed_ed000, 0x14ed_edee0), None);
        assert_eq!(find_unmirrored_overlap(&unmirrored, 0x14ed_ee6e0, 0x14ed_ef000), None);
        assert_eq!(
            find_unmirrored_overlap(&unmirrored, 0x14ed_edee0, 0x14ed_ee6e0),
            Some((1, 0x14ed_edee0, 0x14ed_ee6e0))
        );
        assert_eq!(
            find_unmirrored_overlap(&unmirrored, 0x14ed_ec000, 0x14ed_fc000),
            Some((1, 0x14ed_edee0, 0x14ed_ee6e0))
        );

        let mut d = DeferredCopyTracker::default();
        let r1 = DeferredReasons(DeferredReasons::WC_UNCOMPARED | DeferredReasons::SRC_AIR);
        assert_eq!(d.record(0x1d37_dd5a0, 0x14ed_edee0, 2048, r1), Some(1));
        assert_eq!(d.record(0x1d37_dd5a0, 0x14ed_edee0, 2048, r1), None);
        assert_eq!(d.distinct_len(), 1);
        let d_top = d.format_top(2);
        assert!(d_top.contains("0x1d37dd5a0->0x14ededee0+0x800(mod256=0xe0,wc-uncompared+src-air) 2x"), "{d_top}");

        let mut fb = FillBlockTracker::default();
        assert_eq!(
            fb.record(0x14ed_edee0, 2048, FillSource::TableCbv, 0x14ed_edee0, 0x14ed_ee6e0, false),
            Some(1)
        );
        assert_eq!(
            fb.record(0x14ed_edee0, 2048, FillSource::TableCbv, 0x14ed_edee0, 0x14ed_ee6e0, false),
            None
        );
        assert_eq!(fb.distinct_len(), 1);
        let fb_top = fb.format_top(2);
        assert!(fb_top.contains("table-cbv[0x14ededee0+0x800 mod256=0xe0] vs inflight[0x14ededee0..0x14edee6e0] 2x"), "{fb_top}");
    }

    #[test]
    fn copy_barrier_batch_coalesces_disjoint_and_orders_hazards() {
        let mut batch = CopyBarrierBatch::default();
        assert!(!batch.is_open());

        // 1. First copy A[0..2048] -> B[0..2048]: needs FromShadingRead(A) + FromReadersWrite(B).
        let p1 = batch.prepare_copy(Some((1, 0, 2048)), Some((2, 0, 2048)), Some(2), None);
        assert_eq!(p1.src_barrier, Some(PreBarrierKind::FromShadingRead));
        assert_eq!(p1.dst_barrier, Some(PreBarrierKind::FromReadersWrite));
        assert!(batch.is_open());

        // 2. Second disjoint copy A[2048..4096] -> B[2048..4096]: ZERO barriers!
        let p2 = batch.prepare_copy(Some((1, 2048, 4096)), Some((2, 2048, 4096)), Some(2), None);
        assert!(p2.is_empty());

        // 3. Chained CBV copy reading B[0..2048] -> cbv_scratch (3):
        //    B was written at [0..2048] -> needs cheap CopyToCopy on B, no barrier on cbv_scratch!
        let p3 = batch.prepare_copy(Some((2, 0, 2048)), None, None, Some(3));
        assert_eq!(p3.src_barrier, Some(PreBarrierKind::CopyToCopy));
        assert_eq!(p3.dst_barrier, None);

        // 4. Subsequent copy writing B[0..2048] after step 3 read it -> CopyToCopy WAR on B!
        let p4 = batch.prepare_copy(Some((1, 0, 2048)), Some((2, 0, 2048)), Some(2), None);
        assert_eq!(p4.src_barrier, None);
        assert_eq!(p4.dst_barrier, Some(PreBarrierKind::CopyToCopy));

        // 5. UploadToGpu into fresh buffer C (4): only FromReadersWrite on C.
        let p5 = batch.prepare_copy(None, Some((4, 0, 512)), Some(4), None);
        assert_eq!(p5.src_barrier, None);
        assert_eq!(p5.dst_barrier, Some(PreBarrierKind::FromReadersWrite));

        // 6. Flush emits one batched post-copy plan: general=[2, 4], cbv_only=[3], and resets batch.
        let post = batch.flush();
        assert_eq!(post.general, vec![2, 4]);
        assert_eq!(post.cbv_only, vec![3]);
        assert!(!batch.is_open());

        // 7. After flush (a draw/dispatch intervened), copying A -> B requires fresh shading barriers.
        let p6 = batch.prepare_copy(Some((1, 0, 2048)), Some((2, 0, 2048)), Some(2), None);
        assert_eq!(p6.src_barrier, Some(PreBarrierKind::FromShadingRead));
        assert_eq!(p6.dst_barrier, Some(PreBarrierKind::FromReadersWrite));
    }

    #[test]
    fn check_sampling_is_separable_and_periodic() {
        // Perf mode (VICTORY_GPU_COPIES_CHECK=0) never samples any copy.
        for seq in 0..128 {
            assert!(!should_sample(0, seq, 2048, MAX_CHECK_COPY_BYTES));
            assert!(!should_sample(0, seq, 2048, 65_536));
        }
        // Correctness mode (VICTORY_GPU_COPIES_CHECK=64) samples strictly 1-in-64 within bounds.
        let sampled: Vec<u64> = (0..192)
            .filter(|&seq| should_sample(64, seq, 2048, MAX_CHECK_COPY_BYTES))
            .collect();
        assert_eq!(sampled, vec![0, 64, 128]);
        assert!(!should_sample(1, 0, 0, MAX_CHECK_COPY_BYTES));
        assert!(!should_sample(1, 0, MAX_CHECK_COPY_BYTES + 1, MAX_CHECK_COPY_BYTES));
        assert!(should_sample(1, 0, 65_536, 65_536));
        assert!(!should_sample(1, 0, 65_537, 65_536));
    }
}
