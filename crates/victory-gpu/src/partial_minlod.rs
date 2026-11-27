//! Residency-aware mip clamping for partly-mapped textures
//! (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`; default off).
//!
//! When a streamed or sparse texture is detiled through `copy_mapped_residency`,
//! unmapped 64 KiB / 4 KiB pages are zero-filled. On textures whose finest mips
//! have unmapped pages (such as a 64 KiB half-mapped checkerboard on mip 0),
//! publishing an unclamped SRV exposes solid-black zeroed tiles.
//!
//! This module maps exact missing byte intervals onto RDNA2 mip ranges (linear,
//! thin tiled, thick 3D, and `VICTORY_TEXTURE_DROP_MIPS`-cropped layouts),
//! selects the finest contiguous range of fully resident host mips, tracks
//! fence-gated widening transitions so in-flight GPU work never reads an
//! un-uploaded widened mip, and logs a bounded sample of affected textures.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_formats::texture::Layout;

/// Parses `VICTORY_TEXTURE_PARTIAL_MINLOD`: `"1"` -> `true`, else `false`.
pub(crate) fn parse_partial_minlod(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

/// Whether residency-aware mip clamping for partly-mapped textures is active
/// (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`; default off).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_partial_minlod(
            std::env::var("VICTORY_TEXTURE_PARTIAL_MINLOD").ok().as_deref(),
        );
        if on {
            tracing::info!(
                "residency-aware mip clamp for partly-mapped textures enabled \
                 (VICTORY_TEXTURE_PARTIAL_MINLOD=1)"
            );
        }
        on
    })
}

/// Host mip range to expose when a texture's finest (or tail) mips have
/// unmapped pages.
///
/// `valid_count == 0` means no partial clamp (expose the view's full mip range).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MipClamp {
    pub(crate) first_valid: u32,
    pub(crate) valid_count: u32,
}

impl MipClamp {
    /// No clamp: all host mips are exposed as requested by the title view.
    pub(crate) const NONE: Self = Self {
        first_valid: 0,
        valid_count: 0,
    };

    /// Whether this represents an active partial mip clamp.
    pub(crate) const fn is_clamped(self) -> bool {
        self.valid_count > 0
    }

    /// Compact atomic encoding for per-slot `Made` tracking (`0` = `NONE`).
    pub(crate) const fn pack(self) -> u32 {
        if self.valid_count == 0 {
            0
        } else {
            (1u32 << 16) | ((self.first_valid & 0xff) << 8) | (self.valid_count & 0xff)
        }
    }

    /// Decodes a value produced by [`Self::pack`].
    #[cfg(test)]
    pub(crate) const fn unpack(packed: u32) -> Self {
        if packed == 0 {
            Self::NONE
        } else {
            Self {
                first_valid: (packed >> 8) & 0xff,
                valid_count: packed & 0xff,
            }
        }
    }

    /// Whether every host mip exposed by `self` is already exposed by `broader`.
    ///
    /// Narrowing (`new.is_subset_of(active)`) never exposes an un-uploaded mip
    /// and may take effect immediately; widening (`!new.is_subset_of(active)`)
    /// must wait for the upload submission's GPU fence before becoming visible.
    pub(crate) const fn is_subset_of(self, broader: Self) -> bool {
        if !broader.is_clamped() {
            return true;
        }
        if !self.is_clamped() {
            return false;
        }
        let self_end = self.first_valid.saturating_add(self.valid_count);
        let broader_end = broader.first_valid.saturating_add(broader.valid_count);
        self.first_valid >= broader.first_valid && self_end <= broader_end
    }
}

/// Outcome of updating a texture's [`ClampState`] at submission time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClampUpdate {
    /// Target clamp did not change; no view remake needed.
    Unchanged,
    /// Clamp narrowed (subset of currently visible mips); active immediately.
    Narrowed,
    /// Clamp widened or shifted to newly uploaded mips; gated by `ready_fence`.
    Widened,
}

/// Per-`HostTexture` fence-gated mip clamp state.
///
/// Narrowing updates `active` immediately because all retained mips are already
/// resident. Widening stores `pending = Some((new_clamp, ready_fence))` so
/// concurrent SRV creations keep the narrower `active` clamp until the GPU
/// direct-queue fence reaches `ready_fence`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClampState {
    pub(crate) active: MipClamp,
    pub(crate) pending: Option<(MipClamp, u64)>,
}

impl ClampState {
    /// Returns the clamp safe to use in an SRV given `completed_fence`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn effective(&self, completed_fence: u64) -> MipClamp {
        if let Some((pending, fence)) = self.pending
            && completed_fence >= fence
        {
            return pending;
        }
        self.active
    }

    /// Promotes any retired pending clamp into `active` and returns the
    /// resulting active clamp.
    pub(crate) fn promote(&mut self, completed_fence: u64) -> MipClamp {
        if let Some((pending, fence)) = self.pending
            && completed_fence >= fence
        {
            self.active = pending;
            self.pending = None;
        }
        self.active
    }

    /// Whether this texture currently has either an active clamp or a pending
    /// fence-gated transition.
    pub(crate) fn is_active(&self) -> bool {
        self.active.is_clamped() || self.pending.is_some()
    }

    /// Records a newly computed clamp from a staging refresh submitted behind
    /// `ready_fence`.
    pub(crate) fn update(
        &mut self,
        new_clamp: MipClamp,
        ready_fence: u64,
        completed_fence: u64,
    ) -> ClampUpdate {
        self.promote(completed_fence);
        let current_target = self.pending.map_or(self.active, |(p, _)| p);
        if new_clamp == current_target {
            return ClampUpdate::Unchanged;
        }
        if new_clamp.is_subset_of(self.active) {
            self.active = new_clamp;
            self.pending = None;
            return ClampUpdate::Narrowed;
        }
        if completed_fence >= ready_fence {
            self.active = new_clamp;
            self.pending = None;
        } else {
            self.pending = Some((new_clamp, ready_fence));
        }
        ClampUpdate::Widened
    }
}

/// Static description metadata carried on `Staging` for residency diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResidencyMeta {
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) title_mips: u32,
    pub(crate) dropped: u32,
    pub(crate) swizzle: u32,
}

/// Summary of mip residency for one staging refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ClampAnalysis {
    pub(crate) clamp: MipClamp,
    pub(crate) host_mips: u32,
    pub(crate) valid_mips: u32,
    pub(crate) half_mapped_mips: u32,
    pub(crate) wholly_missing_mips: u32,
    pub(crate) no_valid_mip: bool,
    pub(crate) missing_bytes: u64,
    pub(crate) missing_64k_tiles: u32,
}

/// Signature of a refresh's missing intervals (never 0): two refreshes of the
/// same staging with equal signatures have the same residency, so the clamp
/// analysis of the first stands for the second.
pub(crate) fn missing_signature(missing: &[(u64, u64)]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ missing.len() as u64;
    for &(start, end) in missing {
        for v in [start, end] {
            h ^= v;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= h >> 29;
        }
    }
    h | 1
}

/// Refreshes whose missing intervals matched the previous refresh of the same
/// staging buffer: the previous clamp analysis was reused (no re-analysis, no
/// residency sample, not counted as a clamped refresh).
pub(crate) static RESIDENCY_REUSED: AtomicU64 = AtomicU64::new(0);

/// Byte ranges `(start, end)` within slice 0 of `layout` for each host mip
/// `0..host_mips` (where host mip `h` reads layout mip `first_mip + h`).
///
/// Works for linear, thin-tiled, thick 3D, and `staging_layout`-cropped
/// layouts (in all of them, standard mips are laid out coarsest-to-finest
/// starting after any packed tail block `[0, alignment)`).
pub(crate) fn mip_slice_ranges(layout: &Layout, first_mip: u32, host_mips: u32) -> Vec<(u64, u64)> {
    let total_mips = layout.mips.len();
    let tail = (layout.first_tail_mip as usize).min(total_mips);
    let tail_end = layout.alignment.min(layout.slice_size);
    let mut ranges = Vec::with_capacity(host_mips as usize);
    for h in 0..host_mips {
        let lm = (first_mip + h) as usize;
        if lm >= total_mips {
            ranges.push((0, 0));
        } else if lm < tail {
            let start = layout.mips[lm].offset;
            let end = if lm == 0 {
                layout.slice_size
            } else {
                layout.mips[lm - 1].offset
            };
            ranges.push((start, end.max(start)));
        } else {
            ranges.push((0, tail_end));
        }
    }
    ranges
}

/// Sums the byte overlap between `[a, b)` and a sorted slice of missing
/// intervals `(start, end)`.
fn overlap_bytes(sorted_missing: &[(u64, u64)], a: u64, b: u64) -> u64 {
    if b <= a || sorted_missing.is_empty() {
        return 0;
    }
    let idx = sorted_missing.partition_point(|&(_, end)| end <= a);
    let mut sum = 0u64;
    for &(ms, me) in &sorted_missing[idx..] {
        if ms >= b {
            break;
        }
        let lo = a.max(ms);
        let hi = b.min(me);
        if hi > lo {
            sum += hi - lo;
        }
    }
    sum
}

/// Normalizes potentially unsorted/overlapping missing intervals into sorted
/// disjoint intervals.
fn normalize_missing(missing: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = missing
        .iter()
        .copied()
        .filter(|&(s, e)| e > s)
        .collect();
    if out.len() <= 1 {
        return out;
    }
    let already_sorted = out.windows(2).all(|w| w[0].1 < w[1].0);
    if already_sorted {
        return out;
    }
    out.sort_unstable_by_key(|&(s, _)| s);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(out.len());
    for (s, e) in out {
        if let Some(last) = merged.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }
    merged
}

/// Analyzes per-mip residency across all `slices` slices and picks the finest
/// contiguous range of fully mapped host mips.
pub(crate) fn analyze_residency(
    mip_ranges: &[(u64, u64)],
    slices: u32,
    slice_size: u64,
    missing: &[(u64, u64)],
) -> ClampAnalysis {
    let host_mips = mip_ranges.len() as u32;
    if host_mips == 0 {
        return ClampAnalysis::default();
    }
    let all_mask = if host_mips >= 32 {
        u32::MAX
    } else {
        (1u32 << host_mips) - 1
    };
    let merged = normalize_missing(missing);
    if merged.is_empty() {
        return ClampAnalysis {
            clamp: MipClamp::NONE,
            host_mips,
            valid_mips: all_mask,
            ..Default::default()
        };
    }

    let missing_bytes: u64 = merged.iter().map(|&(s, e)| e - s).sum();
    let mut tiles_64k = 0u64;
    let mut last_tile = None;
    for &(s, e) in &merged {
        let first_t = s >> 16;
        let last_t = (e - 1) >> 16;
        let start_t = match last_tile {
            Some(prev) if first_t <= prev => prev + 1,
            _ => first_t,
        };
        if start_t <= last_t {
            tiles_64k += last_t - start_t + 1;
            last_tile = Some(last_t);
        }
    }

    let slice_count = slices.max(1);
    let mut valid_mips = 0u32;
    let mut half_mapped_mips = 0u32;
    let mut wholly_missing_mips = 0u32;

    for (h, &(r0, r1)) in mip_ranges.iter().enumerate() {
        if h >= 32 {
            break;
        }
        let bit = 1u32 << h;
        if r1 <= r0 {
            valid_mips |= bit;
            continue;
        }
        let per_slice = r1 - r0;
        let total = per_slice.saturating_mul(u64::from(slice_count));
        let mut miss = 0u64;
        for s in 0..slice_count {
            let base = u64::from(s).saturating_mul(slice_size);
            miss += overlap_bytes(&merged, base + r0, base + r1);
        }
        if miss == 0 {
            valid_mips |= bit;
        } else if miss >= total {
            wholly_missing_mips |= bit;
        } else {
            half_mapped_mips |= bit;
        }
    }

    let any_missing = half_mapped_mips != 0 || wholly_missing_mips != 0;
    if !any_missing {
        return ClampAnalysis {
            clamp: MipClamp::NONE,
            host_mips,
            valid_mips,
            half_mapped_mips,
            wholly_missing_mips,
            no_valid_mip: false,
            missing_bytes,
            missing_64k_tiles: tiles_64k.min(u64::from(u32::MAX)) as u32,
        };
    }

    if valid_mips == 0 {
        return ClampAnalysis {
            clamp: MipClamp::NONE,
            host_mips,
            valid_mips: 0,
            half_mapped_mips,
            wholly_missing_mips,
            no_valid_mip: true,
            missing_bytes,
            missing_64k_tiles: tiles_64k.min(u64::from(u32::MAX)) as u32,
        };
    }

    let checked_mips = host_mips.min(32);
    let mut first = 0u32;
    while first < checked_mips && (valid_mips & (1u32 << first)) == 0 {
        first += 1;
    }
    let mut end = first;
    while end < checked_mips && (valid_mips & (1u32 << end)) != 0 {
        end += 1;
    }
    let clamp = if first == 0 && end == checked_mips {
        MipClamp::NONE
    } else {
        MipClamp {
            first_valid: first,
            valid_count: end - first,
        }
    };

    ClampAnalysis {
        clamp,
        host_mips,
        valid_mips,
        half_mapped_mips,
        wholly_missing_mips,
        no_valid_mip: false,
        missing_bytes,
        missing_64k_tiles: tiles_64k.min(u64::from(u32::MAX)) as u32,
    }
}

/// Applies `clamp` to SRV mip range fields (`MostDetailedMip`, `MipLevels`,
/// `ResourceMinLODClamp`) on a host texture with `host_mips` mip levels.
///
/// Intersects the title view's requested mip range with `[first_valid,
/// first_valid + valid_count)` when they overlap; if the title requested only
/// unmapped mips (disjoint), falls back to the clamped valid range so the
/// shader reads the finest resident mip instead of zero-filled unmapped tiles.
///
/// `ResourceMinLODClamp` is absolute in the resource's mip chain (vkd3d-proton
/// passes it through as `VkImageViewMinLodCreateInfoEXT::minLod`, which is
/// absolute), so shifting `MostDetailedMip` leaves it as is: a clamp below the
/// new first mip is a no-op, one above it still applies. It is capped at the
/// view's last mip (Vulkan requires `minLod` within the view's levels), and
/// dropped in the disjoint fallback, where the title's clamp names mips the
/// fallback range does not hold.
pub(crate) fn apply_clamp_fields(
    most_detailed_mip: &mut u32,
    mip_levels: &mut u32,
    min_lod_clamp: &mut f32,
    clamp: MipClamp,
    host_mips: u32,
) -> bool {
    if !clamp.is_clamped() || host_mips == 0 {
        return false;
    }
    let max_mip = host_mips - 1;
    let c_first = clamp.first_valid.min(max_mip);
    let c_end = c_first
        .saturating_add(clamp.valid_count)
        .min(host_mips)
        .max(c_first + 1);

    let old_first = (*most_detailed_mip).min(max_mip);
    let old_end = if *mip_levels == u32::MAX || *mip_levels == 0 {
        host_mips
    } else {
        old_first.saturating_add(*mip_levels).min(host_mips)
    };

    let i_first = old_first.max(c_first);
    let i_end = old_end.min(c_end);
    if i_first < i_end {
        *most_detailed_mip = i_first;
        *mip_levels = i_end - i_first;
        let last = (i_end - 1) as f32;
        if *min_lod_clamp > last {
            *min_lod_clamp = last;
        }
    } else {
        *most_detailed_mip = c_first;
        *mip_levels = (c_end - c_first).max(1);
        *min_lod_clamp = 0.0;
    }
    true
}

/// Builds a full-resource default SRV desc matching `own` when the title passed
/// `None` (`pDesc == NULL`) so mip clamping can be applied to every dimension.
#[cfg(windows)]
pub(crate) fn default_srv_desc(
    own: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC> {
    use windows::Win32::Graphics::Direct3D12::*;
    if own.SampleDesc.Count > 1 {
        return None;
    }
    let mips = u32::from(own.MipLevels).max(1);
    let layers = u32::from(own.DepthOrArraySize).max(1);
    let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: own.Format,
        ViewDimension: D3D12_SRV_DIMENSION_UNKNOWN,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: Default::default(),
    };
    match own.Dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if layers > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                FirstArraySlice: 0,
                ArraySize: layers,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
            desc.Anonymous.Texture1D = D3D12_TEX1D_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if layers > 1 => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                FirstArraySlice: 0,
                ArraySize: layers,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            };
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                MostDetailedMip: 0,
                MipLevels: mips,
                ResourceMinLODClamp: 0.0,
            };
        }
        _ => return None,
    }
    Some(desc)
}

/// Applies `clamp` to any mip-bearing D3D12 SRV description.
#[cfg(windows)]
pub(crate) fn apply_srv_clamp(
    desc: &mut windows::Win32::Graphics::Direct3D12::D3D12_SHADER_RESOURCE_VIEW_DESC,
    clamp: MipClamp,
    host_mips: u32,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    if !clamp.is_clamped() || host_mips == 0 {
        return false;
    }
    // SAFETY: each match arm accesses only the union field named by `ViewDimension`.
    unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let v = &mut desc.Anonymous.Texture1D;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let v = &mut desc.Anonymous.Texture1DArray;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let v = &mut desc.Anonymous.Texture2D;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let v = &mut desc.Anonymous.Texture2DArray;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let v = &mut desc.Anonymous.Texture3D;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let v = &mut desc.Anonymous.TextureCube;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let v = &mut desc.Anonymous.TextureCubeArray;
                apply_clamp_fields(
                    &mut v.MostDetailedMip,
                    &mut v.MipLevels,
                    &mut v.ResourceMinLODClamp,
                    clamp,
                    host_mips,
                )
            }
            _ => false,
        }
    }
}

/// Telemetry counters for `VICTORY_TEXTURE_PARTIAL_MINLOD=1`:
/// - `[0]`: partial refreshes producing an active mip clamp
/// - `[1]`: partial refreshes with at least one half-mapped mip (checkerboard)
/// - `[2]`: partial refreshes with missing host pages and zero fully valid mips
/// - `[3]`: clamp narrowings committed on `HostTexture`
/// - `[4]`: clamp widenings committed on `HostTexture`
/// - `[5]`: fenced residency slot publishes scheduled via `DEFERRED_SLOTS`
/// - `[6]`: SRV descriptors created with an active mip clamp
/// - `[7]`: live SRV slots remade on clamp change (widened or re-clamped)
/// - `[8]`: live `HostTexture`s currently carrying an active/pending clamp
/// - `[9]`: residency republishes skipped because the slot already had a
///   pending publish of another key or a pending unmake
pub(crate) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Whether any live host texture holds an active or fence-pending clamp
/// (cheap hot-path guard before per-slot clamp lookups).
pub(crate) fn any_active() -> bool {
    STATS[8].load(Ordering::Relaxed) > 0
}

/// Records a live SRV remake triggered by a clamp change.
pub(crate) fn note_view_remade(applied: MipClamp) {
    STATS[7].fetch_add(1, Ordering::Relaxed);
    if applied.is_clamped() {
        STATS[6].fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct SampleLog {
    half_mapped: HashSet<(u64, u32, u32)>,
    wholly_missing: HashSet<(u64, u32, u32)>,
    no_valid: HashSet<(u64, u32)>,
    widened: HashSet<(u64, u32)>,
}

static SAMPLES: Mutex<Option<SampleLog>> = Mutex::new(None);

/// Logs a bounded deduplicated sample of partly-mapped textures so trial logs
/// confirm format, dimensions, missing mips/pages, and half-mapped checkerboards.
pub(crate) fn log_residency_sample(
    address: u64,
    layout_bytes: u64,
    meta: ResidencyMeta,
    analysis: ClampAnalysis,
    missing: &[(u64, u64)],
) {
    if analysis.clamp.is_clamped() {
        STATS[0].fetch_add(1, Ordering::Relaxed);
    }
    if analysis.half_mapped_mips != 0 {
        STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    if analysis.no_valid_mip {
        STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    if !analysis.clamp.is_clamped() && !analysis.no_valid_mip {
        return;
    }

    let should_log = {
        let mut guard = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
        let log = guard.get_or_insert_with(SampleLog::default);
        if analysis.no_valid_mip {
            log.no_valid.len() < 16 && log.no_valid.insert((address, analysis.wholly_missing_mips))
        } else if analysis.half_mapped_mips != 0 {
            log.half_mapped.len() < 32
                && log
                    .half_mapped
                    .insert((address, analysis.clamp.pack(), analysis.half_mapped_mips))
        } else {
            log.wholly_missing.len() < 32
                && log
                    .wholly_missing
                    .insert((address, analysis.clamp.pack(), analysis.wholly_missing_mips))
        }
    };
    if !should_log {
        return;
    }

    let missing_preview: Vec<String> = missing
        .iter()
        .take(4)
        .map(|&(s, e)| format!("{s:#x}..{e:#x}"))
        .collect();
    let kind = if analysis.no_valid_mip {
        "no_valid_mip"
    } else if analysis.half_mapped_mips != 0 {
        "half_mapped_checkerboard"
    } else {
        "fine_mip_unmapped"
    };
    tracing::info!(
        kind,
        address = format_args!("{address:#x}"),
        format = meta.format,
        width = meta.width,
        height = meta.height,
        depth = meta.depth,
        title_mips = meta.title_mips,
        dropped = meta.dropped,
        host_mips = analysis.host_mips,
        swizzle = meta.swizzle,
        layout_bytes,
        missing_bytes = analysis.missing_bytes,
        missing_64k_tiles = analysis.missing_64k_tiles,
        valid_mips = format_args!("{:#x}", analysis.valid_mips),
        half_mapped_mips = format_args!("{:#x}", analysis.half_mapped_mips),
        wholly_missing_mips = format_args!("{:#x}", analysis.wholly_missing_mips),
        clamp_first = analysis.clamp.first_valid,
        clamp_count = analysis.clamp.valid_count,
        missing_intervals = missing.len(),
        missing_sample = ?missing_preview,
        "partial texture residency sample (VICTORY_TEXTURE_PARTIAL_MINLOD=1)"
    );
}

/// Logs a bounded sample when a previously clamped texture widens back toward
/// full residency.
pub(crate) fn log_widened_sample(address: u64, new_clamp: MipClamp, ready_fence: u64) {
    let should_log = {
        let mut guard = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
        let log = guard.get_or_insert_with(SampleLog::default);
        log.widened.len() < 16 && log.widened.insert((address, new_clamp.pack()))
    };
    if should_log {
        tracing::info!(
            address = format_args!("{address:#x}"),
            clamp_first = new_clamp.first_valid,
            clamp_count = new_clamp.valid_count,
            full = !new_clamp.is_clamped(),
            ready_fence,
            "partial texture mip clamp widened after missing pages arrived (VICTORY_TEXTURE_PARTIAL_MINLOD=1)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_signature_changes_only_with_residency() {
        let a = [(0u64, 65536u64), (131072, 196608)];
        assert_eq!(missing_signature(&a), missing_signature(&a.clone()));
        assert_ne!(missing_signature(&a), 0);
        assert_ne!(missing_signature(&[]), 0);
        assert_ne!(missing_signature(&a), missing_signature(&[]));
        // A page arrives: the interval list shrinks.
        assert_ne!(missing_signature(&a), missing_signature(&a[..1]));
        // Same count of missing bytes, other pages.
        assert_ne!(missing_signature(&a), missing_signature(&[(65536, 131072), (131072, 196608)]));
        // Swapped endpoints are not the same residency.
        assert_ne!(missing_signature(&[(1, 2)]), missing_signature(&[(2, 1)]));
    }
    use victory_formats::texture::{Desc, Dimension, Swizzle};

    fn make_2d_layout(width: u32, height: u32, mips: u32, depth: u32, swizzle: Swizzle) -> Layout {
        Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth,
            mips,
            element_bytes: 16, // BC7 / RGBA32
            block: 4,
            samples: 1,
            swizzle,
        })
        .unwrap()
    }

    #[test]
    fn switch_defaults_off_and_pack_roundtrips() {
        assert!(!parse_partial_minlod(None));
        assert!(!parse_partial_minlod(Some("0")));
        assert!(!parse_partial_minlod(Some("true")));
        assert!(parse_partial_minlod(Some("1")));
        assert!(parse_partial_minlod(Some(" 1 ")));

        assert_eq!(MipClamp::NONE.pack(), 0);
        assert_eq!(MipClamp::unpack(0), MipClamp::NONE);
        let c = MipClamp {
            first_valid: 3,
            valid_count: 7,
        };
        assert_eq!(MipClamp::unpack(c.pack()), c);
        assert!(c.is_clamped());
    }

    #[test]
    fn all_mapped_returns_no_clamp() {
        let layout = make_2d_layout(1024, 1024, 11, 1, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        let a = analyze_residency(&ranges, layout.slices, layout.slice_size, &[]);
        assert_eq!(a.clamp, MipClamp::NONE);
        assert!(!a.no_valid_mip);
        assert_eq!(a.half_mapped_mips, 0);
        assert_eq!(a.wholly_missing_mips, 0);
    }

    #[test]
    fn half_mapped_mip0_64k_checkerboard_clamps_to_mip1() {
        // Simulates the hanging bunk towel: 1024x1024 BC7 SW_64KB_S where
        // alternating 64 KiB tiles inside mip 0 are unmapped, while mips 1..10
        // (and packed tail) are fully mapped.
        let layout = make_2d_layout(1024, 1024, 11, 1, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        let (m0_start, m0_end) = ranges[0];
        assert!(m0_end - m0_start >= 128 << 10);

        let mut missing = Vec::new();
        let mut off = m0_start;
        while off + (64 << 10) <= m0_end {
            missing.push((off, off + (64 << 10)));
            off += 128 << 10;
        }
        let a = analyze_residency(&ranges, layout.slices, layout.slice_size, &missing);
        assert_eq!(a.half_mapped_mips, 1 << 0);
        assert_eq!(a.wholly_missing_mips, 0);
        assert!(!a.no_valid_mip);
        assert_eq!(
            a.clamp,
            MipClamp {
                first_valid: 1,
                valid_count: 10,
            }
        );
    }

    #[test]
    fn finest_two_mips_unmapped_clamps_to_mip2_and_widens_when_filled() {
        let layout = make_2d_layout(1024, 1024, 11, 1, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        let m1_start = ranges[1].0;
        let m0_end = ranges[0].1;

        let a = analyze_residency(
            &ranges,
            layout.slices,
            layout.slice_size,
            &[(m1_start, m0_end)],
        );
        assert_eq!(a.wholly_missing_mips, (1 << 0) | (1 << 1));
        assert_eq!(
            a.clamp,
            MipClamp {
                first_valid: 2,
                valid_count: 9,
            }
        );

        // Once mip 1 arrives (only mip 0 missing), clamp widens to 1..11.
        let a2 = analyze_residency(
            &ranges,
            layout.slices,
            layout.slice_size,
            &[(ranges[0].0, ranges[0].1)],
        );
        assert_eq!(
            a2.clamp,
            MipClamp {
                first_valid: 1,
                valid_count: 10,
            }
        );
    }

    #[test]
    fn missing_page0_tail_only_excludes_tail_and_keeps_valid_fine_mips() {
        let layout = make_2d_layout(512, 512, 10, 1, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        let tail = layout.first_tail_mip;
        assert!(tail > 0 && tail < layout.desc.mips);

        // Unmap the first 64 KiB page (packed tail block at offset 0).
        let a = analyze_residency(
            &ranges,
            layout.slices,
            layout.slice_size,
            &[(0, layout.alignment)],
        );
        assert!(!a.no_valid_mip);
        assert_eq!(
            a.clamp,
            MipClamp {
                first_valid: 0,
                valid_count: tail,
            }
        );
    }

    #[test]
    fn no_valid_mip_reports_unclamped_fallback() {
        let layout = make_2d_layout(512, 512, 10, 1, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        let a = analyze_residency(
            &ranges,
            layout.slices,
            layout.slice_size,
            &[(0, layout.size)],
        );
        assert!(a.no_valid_mip);
        assert_eq!(a.clamp, MipClamp::NONE);
        assert_eq!(a.valid_mips, 0);
    }

    #[test]
    fn multi_slice_array_missing_in_one_slice_clamps_that_mip() {
        let layout = make_2d_layout(512, 512, 10, 4, Swizzle::SW_64KB_S);
        let ranges = mip_slice_ranges(&layout, 0, layout.desc.mips);
        // Only slice 2's mip 0 has a missing 64 KiB page.
        let slice2_m0 = 2 * layout.slice_size + ranges[0].0;
        let a = analyze_residency(
            &ranges,
            layout.slices,
            layout.slice_size,
            &[(slice2_m0, slice2_m0 + (64 << 10))],
        );
        assert_eq!(a.half_mapped_mips, 1 << 0);
        assert_eq!(
            a.clamp,
            MipClamp {
                first_valid: 1,
                valid_count: 9,
            }
        );
    }

    #[test]
    fn dropped_mips_array_ignores_missing_pages_in_dropped_mips() {
        // Array texture with drop = 2: first_mip = 2, host_mips = 8.
        let layout = make_2d_layout(1024, 1024, 10, 2, Swizzle::SW_64KB_S);
        let host_ranges = mip_slice_ranges(&layout, 2, 8);
        let full_ranges = mip_slice_ranges(&layout, 0, 10);
        // Missing bytes lie strictly inside dropped mips 0 and 1 of slice 0.
        let missing = [(full_ranges[1].0, full_ranges[0].1)];
        let a = analyze_residency(&host_ranges, layout.slices, layout.slice_size, &missing);
        assert_eq!(a.clamp, MipClamp::NONE);
        assert!(!a.no_valid_mip);
        assert_eq!(a.half_mapped_mips, 0);
        assert_eq!(a.wholly_missing_mips, 0);
    }

    #[test]
    fn cropped_drop_mips_layout_clamps_host_mip0_checkerboard() {
        // `VICTORY_TEXTURE_DROP_MIPS=2` on a single-slice 2D texture: staging
        // reads a cropped layout (`texture::staging_layout`): the two finest
        // mips drained, size cut to where they began, `first_mip` 0.
        let mut layout = make_2d_layout(2048, 2048, 12, 1, Swizzle::SW_64KB_S);
        let drop = 2usize;
        let bytes = layout.mips[drop - 1].offset;
        layout.mips.drain(..drop);
        layout.first_tail_mip = layout.first_tail_mip.saturating_sub(drop as u32);
        layout.desc.mips -= drop as u32;
        layout.size = bytes;
        layout.slice_size = bytes;
        let host_mips = layout.desc.mips;
        let ranges = mip_slice_ranges(&layout, 0, host_mips);
        // Host mip 0 (title mip 2) ends where the dropped mips began.
        assert_eq!(ranges[0].1, bytes);
        assert!(ranges.iter().all(|&(a, b)| b <= bytes && a <= b));
        // Every other 64 KiB page of host mip 0 unmapped.
        let (m0, m0_end) = ranges[0];
        let mut missing = Vec::new();
        let mut off = m0;
        while off + (64 << 10) <= m0_end {
            missing.push((off, off + (64 << 10)));
            off += 128 << 10;
        }
        assert!(!missing.is_empty());
        let a = analyze_residency(&ranges, layout.slices, layout.slice_size, &missing);
        assert_eq!(a.half_mapped_mips, 1);
        assert_eq!(
            a.clamp,
            MipClamp {
                first_valid: 1,
                valid_count: host_mips - 1,
            }
        );
        // The pages arrive: back to no clamp.
        let full = analyze_residency(&ranges, layout.slices, layout.slice_size, &[]);
        assert_eq!(full.clamp, MipClamp::NONE);
    }

    #[test]
    fn clamp_state_narrows_immediately_and_gates_widening_by_fence() {
        let mut st = ClampState::default();
        let c2 = MipClamp {
            first_valid: 2,
            valid_count: 8,
        };
        let c1 = MipClamp {
            first_valid: 1,
            valid_count: 9,
        };

        // Narrowing NONE -> c2 applies immediately even while fence 10 is in flight.
        assert_eq!(st.update(c2, 10, 5), ClampUpdate::Narrowed);
        assert_eq!(st.effective(5), c2);
        assert!(st.is_active());

        // Same clamp again is a no-op.
        assert_eq!(st.update(c2, 11, 5), ClampUpdate::Unchanged);

        // Widening c2 -> c1 at fence 12 stays at c2 until fence 12 completes.
        assert_eq!(st.update(c1, 12, 10), ClampUpdate::Widened);
        assert_eq!(st.effective(11), c2);
        assert_eq!(st.effective(12), c1);

        // Widening further c1 -> NONE at fence 15 after fence 12 completed:
        // stays at c1 until fence 15 completes, then clears active flag on promote.
        assert_eq!(st.update(MipClamp::NONE, 15, 12), ClampUpdate::Widened);
        assert_eq!(st.effective(14), c1);
        assert_eq!(st.effective(15), MipClamp::NONE);
        assert_eq!(st.promote(15), MipClamp::NONE);
        assert!(!st.is_active());
    }

    #[test]
    fn apply_clamp_fields_intersects_and_preserves_min_lod() {
        let clamp = MipClamp {
            first_valid: 2,
            valid_count: 6,
        };

        // Full view [0, MAX) with MinLODClamp 3.5 (absolute) -> [2, 6), still 3.5.
        let (mut first, mut levels, mut lod) = (0, u32::MAX, 3.5);
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, clamp, 8));
        assert_eq!((first, levels), (2, 6));
        assert!((lod - 3.5).abs() < 1e-6);

        // MinLODClamp past the clamped view's last mip is capped to it (7).
        let (mut first, mut levels, mut lod) = (0, u32::MAX, 9.0);
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, clamp, 8));
        assert_eq!((first, levels), (2, 6));
        assert!((lod - 7.0).abs() < 1e-6);
        // ... and to the tail-trimmed view's last mip.
        let (mut first, mut levels, mut lod) = (0, u32::MAX, 5.5);
        let trim = MipClamp { first_valid: 0, valid_count: 3 };
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, trim, 8));
        assert_eq!((first, levels), (0, 3));
        assert!((lod - 2.0).abs() < 1e-6);

        // View already starting coarser [3, 4) -> stays [3, 4) (contained in [2..8)).
        let (mut first, mut levels, mut lod) = (3, 4, 0.5);
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, clamp, 8));
        assert_eq!((first, levels), (3, 4));
        assert!((lod - 0.5).abs() < 1e-6);

        // Disjoint view requesting only unmapped mip 0 [0, 1) -> falls back to [2, 6).
        let (mut first, mut levels, mut lod) = (0, 1, 0.25);
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, clamp, 8));
        assert_eq!((first, levels), (2, 6));
        assert_eq!(lod, 0.0);

        // Missing tail clamp [0, 3) trims a full view [0, MAX) to [0, 3).
        let tail_clamp = MipClamp {
            first_valid: 0,
            valid_count: 3,
        };
        let (mut first, mut levels, mut lod) = (0, u32::MAX, 0.0);
        assert!(apply_clamp_fields(&mut first, &mut levels, &mut lod, tail_clamp, 8));
        assert_eq!((first, levels), (0, 3));
    }
}
