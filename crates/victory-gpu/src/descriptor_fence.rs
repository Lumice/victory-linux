//! Pure, OS-independent ordering, classification, and bookkeeping logic for
//! shader-visible descriptor visibility (`VICTORY_KEEP_SHOWN`) and
//! fence-ordered deferred descriptor publication/retirement
//! (`VICTORY_SHOW_NEW_LATER`).
//!
//! Switches (both default off so trials can A/B independently):
//! - `VICTORY_KEEP_SHOWN=0|1|2` (default `0`):
//!   - `0`: legacy behavior (only `same_placed_texture` keeps the old view; all
//!     other deferred slot writes immediately write null).
//!   - `1`: keep the previous valid descriptor while the new texture uploads
//!     when it is compatible (`Kin::Same | Kin::Moved | Kin::Sized`), or install
//!     a 1x1 neutral stand-in when the slot was empty/incompatible or placement
//!     failed.
//!   - `2`: also keep any previous texture of the same view dimension
//!     (`Kin::Other`).
//! - `VICTORY_SHOW_NEW_LATER=0|1` (default `0`):
//!   - `0`: legacy immediate publication/nullification into live heap slots.
//!   - `1`: defer `heap_worker` publishes, draw-recorded title-slot mirrors,
//!     newly created title-filled texture mirrors, and `unmake_stale` /
//!     `texture_slot_gone` nullifications behind exact direct-queue GPU fence
//!     values so in-flight GPU work never observes un-uploaded VRAM or
//!     live-nulled descriptors.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What a new texture view written to a slot has in common with the view the
/// slot currently shows (`VICTORY_KEEP_SHOWN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kin {
    /// A view of the same placed texture (same address and resource description).
    Same,
    /// A texture of the same description placed at another address.
    Moved,
    /// Same format and aspect ratio at a different resolution/mip count (streamed).
    Sized,
    /// Another texture of the same view dimension.
    Other,
    /// Incompatible view (different dimension, or buffer vs texture).
    None,
}

impl Kin {
    /// Whether the slot should continue showing the old descriptor for the
    /// configured `VICTORY_KEEP_SHOWN` level (`0`, `1`, or `2`).
    pub(crate) const fn kept(self, keep: u8) -> bool {
        match self {
            Kin::Same => true,
            Kin::Moved | Kin::Sized => keep >= 1,
            Kin::Other => keep >= 2,
            Kin::None => false,
        }
    }
}

/// Parses `VICTORY_KEEP_SHOWN`: unset / `"0"` / invalid -> `0` (off),
/// `"1"` -> `1` (`Moved | Sized`), `"2"` or higher -> `2` (also `Other`).
pub(crate) fn parse_keep_shown(val: Option<&str>) -> u8 {
    val.and_then(|v| v.trim().parse::<u8>().ok())
        .map_or(0, |n| n.min(2))
}

/// Configured `VICTORY_KEEP_SHOWN` level (default `0` = off).
pub(crate) fn keep_shown() -> u8 {
    static KEEP: OnceLock<u8> = OnceLock::new();
    *KEEP.get_or_init(|| parse_keep_shown(std::env::var("VICTORY_KEEP_SHOWN").ok().as_deref()))
}

/// Parses `VICTORY_SHOW_NEW_LATER`: `"1"` -> `true`, anything else / unset -> `false`.
pub(crate) fn parse_show_new_later(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

/// Configured `VICTORY_SHOW_NEW_LATER` state (`VICTORY_SHOW_NEW_LATER=1`; default off).
pub(crate) fn show_new_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_show_new_later(std::env::var("VICTORY_SHOW_NEW_LATER").ok().as_deref()))
}

/// Default `VICTORY_PLACE_RETRY_FRAMES`: `0`, throttling off (opt-in, like
/// every blackfix switch). `60` is the value the blackfix2 profile uses.
pub(crate) const DEFAULT_PLACE_RETRY_FRAMES: u64 = 0;

/// Maximum configurable `VICTORY_PLACE_RETRY_FRAMES`.
pub(crate) const MAX_PLACE_RETRY_FRAMES: u64 = 3600;

/// Parses `VICTORY_PLACE_RETRY_FRAMES` (only read when `VICTORY_KEEP_SHOWN > 0`):
/// - unset / empty / invalid -> [`DEFAULT_PLACE_RETRY_FRAMES`] (0: off)
/// - `"0"` -> `0` (off; legacy per-use retry)
/// - positive integer -> clamped to `1..=3600` frames
pub(crate) fn parse_place_retry_frames(val: Option<&str>) -> u64 {
    let Some(raw) = val.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_PLACE_RETRY_FRAMES;
    };
    match raw.parse::<u64>() {
        Ok(0) => 0,
        Ok(n) => n.min(MAX_PLACE_RETRY_FRAMES),
        Err(_) => DEFAULT_PLACE_RETRY_FRAMES,
    }
}

/// Configured `VICTORY_PLACE_RETRY_FRAMES` interval (`0` = disabled).
pub(crate) fn place_retry_frames() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        parse_place_retry_frames(std::env::var("VICTORY_PLACE_RETRY_FRAMES").ok().as_deref())
    })
}

/// Monotonic counter bumped whenever VRAM headroom can improve (idle texture
/// eviction in `resource::let_go_idle`, `HostTexture::drop`, or tile-pool heap
/// release in `tiles::give_back`).
static ROOM_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Signals that VRAM headroom may have improved so VRAM-starved placement
/// failures retry on their next use without waiting for `VICTORY_PLACE_RETRY_FRAMES`.
pub(crate) fn bump_room_epoch() {
    ROOM_EPOCH.fetch_add(1, Ordering::Release);
}

/// Current VRAM headroom epoch.
pub(crate) fn room_epoch() -> u64 {
    ROOM_EPOCH.load(Ordering::Acquire)
}

/// Bookkeeping for a descriptor slot whose last placement failed under
/// `VICTORY_KEEP_SHOWN > 0`, preventing per-frame neutral stand-in rewrites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FailedPlacement {
    pub(crate) key: u64,
    pub(crate) retry_frame: u64,
    pub(crate) room_epoch: u64,
    /// True if `resource::room_lately()` was already true when placement failed
    /// (failure was structural, e.g. address 0 or `!fits`, so freeing VRAM will
    /// not resolve it immediately).
    pub(crate) room_was_ok: bool,
    /// True once a stand-in (or kept previous view) is already in the slot for
    /// this key so repeated failures do not rewrite the descriptor again.
    pub(crate) standin_written: bool,
}

/// Whether `mirror_inner` should retry placing a slot that previously failed
/// with `failed`.
pub(crate) fn should_retry_placement(
    failed: FailedPlacement,
    key: u64,
    frame: u64,
    current_room_epoch: u64,
    room_ok_now: bool,
    retry_frames: u64,
) -> bool {
    if retry_frames == 0 || failed.key != key {
        return true;
    }
    if !failed.room_was_ok && current_room_epoch != failed.room_epoch && room_ok_now {
        return true;
    }
    frame >= failed.retry_frame
}

/// Classifies the relationship between two placed non-buffer SRV texture views.
///
/// `old_res`/`new_res` are 14-word console `ResourceDesc` arrays;
/// `old_desc`/`new_desc` are 16-word placed view descriptors (`[0]` format,
/// `[1]` dimension, `[10..12]` address).
pub(crate) fn classify_placed_kin(
    old_res: &[u32; 14],
    old_desc: &[u32; 16],
    new_res: &[u32; 14],
    new_desc: &[u32; 16],
) -> Kin {
    const BUFFER: u32 = 1;
    if old_res[0] == BUFFER || new_res[0] == BUFFER || old_desc[1] != new_desc[1] {
        return Kin::None;
    }
    if old_res == new_res && old_desc[10..12] == new_desc[10..12] {
        return Kin::Same;
    }
    // Width (64 bits), height, depth/levels, format, sample, layout: words 2..13.
    if old_res[0] == new_res[0] && old_res[2..13] == new_res[2..13] {
        return Kin::Moved;
    }
    let w0 = u64::from(old_res[4]);
    let w1 = u64::from(new_res[4]);
    let h0 = u64::from(old_res[6]);
    let h1 = u64::from(new_res[6]);
    if old_desc[0] == new_desc[0]
        && old_res[0] == new_res[0]
        && w0 > 0
        && h0 > 0
        && w0.saturating_mul(h1) == w1.saturating_mul(h0)
    {
        Kin::Sized
    } else {
        Kin::Other
    }
}

/// Classifies the relationship between two non-placed (or mixed) texture views
/// given their D3D12 SRV dimensions (`0` = not a texture SRV).
pub(crate) const fn classify_dimension_kin(old_dim: u32, new_dim: u32) -> Kin {
    if old_dim == 0 || new_dim == 0 {
        Kin::None
    } else if old_dim == new_dim {
        Kin::Other
    } else {
        Kin::None
    }
}

/// Whether `format` is an integer (`*_UINT` or `*_SINT`) DXGI format.
///
/// Integer texture views must not receive a float/UNORM `0x80` neutral
/// stand-in because shaders sample them as integer texels (e.g. visibility/ID
/// buffers) where `0` (null) is safer than `0x80`.
pub(crate) const fn is_integer_dxgi_format(format: u32) -> bool {
    matches!(
        format,
        3 | 4     // R32G32B32A32_UINT / SINT
        | 7 | 8   // R32G32B32_UINT / SINT
        | 12 | 14 // R16G16B16A16_UINT / SINT
        | 17 | 18 // R32G32_UINT / SINT
        | 25      // R10G10B10A2_UINT
        | 30 | 32 // R8G8B8A8_UINT / SINT
        | 36 | 38 // R16G16_UINT / SINT
        | 42 | 43 // R32_UINT / SINT
        | 50 | 52 // R8G8_UINT / SINT
        | 57 | 59 // R16_UINT / SINT
        | 62 | 64 // R8_UINT / SINT
    )
}

/// Origin of a fence-deferred descriptor publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PublishSource {
    /// Background `heap_worker` upload list submitted at `ready_fence`.
    HeapWorker,
    /// Title command list upload (fresh table mirror or inline texture pass).
    DrawList,
    /// Newly created title-filled host texture held back until prior work retires.
    NewTexture,
    /// Residency-aware mip clamp update (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`).
    Residency,
}

/// Operation deferred on a single shader-visible descriptor slot until a GPU
/// direct-queue fence reaches `ready_fence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingSlotKind {
    Publish {
        handle: u64,
        key: u64,
        source: PublishSource,
    },
    Unmake {
        expected_key: u64,
        /// Re-verify placed memory is still unmapped before unmaking
        /// (`texture_slot_gone`), preventing an unmake if pages remapped
        /// before the fence retired.
        check_unmapped: bool,
    },
}

/// One pending fence-gated descriptor operation for slot `(heap_id, index)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PendingSlotOp<H> {
    pub(crate) heap_id: u64,
    pub(crate) heap: H,
    pub(crate) index: u32,
    pub(crate) ready_fence: u64,
    pub(crate) kind: PendingSlotKind,
}

/// Outcome of scheduling a deferred slot operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScheduleOutcome {
    /// Inserted into a previously idle slot.
    Queued,
    /// Merged into an existing pending op of the same kind/key (fence raised to max).
    Coalesced,
    /// Replaced an older pending `Publish` with a newer key.
    SupersededPublish,
    /// Replaced a pending `Unmake` with a newer `Publish`.
    CancelledUnmake,
    /// Cancelled a pending `Publish` whose own key just became stale/unmapped.
    CancelledPublish,
    /// Ignored an `Unmake` for an older key because a newer `Publish` is already pending.
    IgnoredStaleUnmake,
}

/// Per-slot fence-ordered queue for deferred descriptor publishes and unmakes.
///
/// Guarantees at most one pending operation per `(heap_id, index)` and an O(1)
/// fast path (`completed_fence < min_fence`) when no entry is ready to drain.
#[derive(Debug)]
pub(crate) struct DeferredQueue<H> {
    slots: HashMap<(u64, u32), PendingSlotOp<H>>,
    min_fence: u64,
}

impl<H> Default for DeferredQueue<H> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
            min_fence: u64::MAX,
        }
    }
}

impl<H> DeferredQueue<H> {
    #[allow(dead_code)] // no caller yet
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[allow(dead_code)] // no caller yet
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    #[allow(dead_code)] // no caller yet
    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub(crate) fn min_fence(&self) -> u64 {
        self.min_fence
    }

    /// Whether [`Self::schedule_publish`] of `key` at `(heap_id, index)` would
    /// only queue into an idle slot or coalesce with a pending publish of the
    /// same key: never supersede a pending publish of another key nor cancel a
    /// pending unmake (residency republishes, `VICTORY_TEXTURE_PARTIAL_MINLOD=1`).
    pub(crate) fn publish_would_coalesce_or_queue(&self, heap_id: u64, index: u32, key: u64) -> bool {
        match self.slots.get(&(heap_id, index)).map(|op| op.kind) {
            None => true,
            Some(PendingSlotKind::Publish { key: old_key, .. }) => old_key == key,
            Some(PendingSlotKind::Unmake { .. }) => false,
        }
    }

    /// Schedules a deferred `Publish` for `(heap_id, index)` once the GPU fence
    /// reaches `ready_fence`.
    #[allow(clippy::too_many_arguments)] // the publish's own fields
    pub(crate) fn schedule_publish(
        &mut self,
        heap_id: u64,
        heap: H,
        index: u32,
        handle: u64,
        key: u64,
        ready_fence: u64,
        source: PublishSource,
    ) -> ScheduleOutcome {
        let slot_key = (heap_id, index);
        if let Some(existing) = self.slots.get_mut(&slot_key) {
            match existing.kind {
                PendingSlotKind::Publish {
                    key: old_key,
                    source: old_source,
                    ..
                } if old_key == key => {
                    let old_fence = existing.ready_fence;
                    existing.ready_fence = old_fence.max(ready_fence);
                    existing.handle_or_update_source(handle, source, old_source);
                    // Retain the stronger heap handle if a HeapWorker batch supplied one.
                    if source == PublishSource::HeapWorker {
                        existing.heap = heap;
                    }
                    if existing.ready_fence != old_fence && old_fence == self.min_fence {
                        self.recompute_min_fence();
                    }
                    return ScheduleOutcome::Coalesced;
                }
                PendingSlotKind::Publish { .. } => {
                    let old_fence = existing.ready_fence;
                    *existing = PendingSlotOp {
                        heap_id,
                        heap,
                        index,
                        ready_fence,
                        kind: PendingSlotKind::Publish {
                            handle,
                            key,
                            source,
                        },
                    };
                    if ready_fence < self.min_fence {
                        self.min_fence = ready_fence;
                    } else if old_fence == self.min_fence && ready_fence > old_fence {
                        self.recompute_min_fence();
                    }
                    return ScheduleOutcome::SupersededPublish;
                }
                PendingSlotKind::Unmake { .. } => {
                    let old_fence = existing.ready_fence;
                    *existing = PendingSlotOp {
                        heap_id,
                        heap,
                        index,
                        ready_fence,
                        kind: PendingSlotKind::Publish {
                            handle,
                            key,
                            source,
                        },
                    };
                    if ready_fence < self.min_fence {
                        self.min_fence = ready_fence;
                    } else if old_fence == self.min_fence && ready_fence > old_fence {
                        self.recompute_min_fence();
                    }
                    return ScheduleOutcome::CancelledUnmake;
                }
            }
        }
        self.slots.insert(
            slot_key,
            PendingSlotOp {
                heap_id,
                heap,
                index,
                ready_fence,
                kind: PendingSlotKind::Publish {
                    handle,
                    key,
                    source,
                },
            },
        );
        self.min_fence = self.min_fence.min(ready_fence);
        ScheduleOutcome::Queued
    }

    /// Schedules a deferred `Unmake` for `(heap_id, index)` once the GPU fence
    /// reaches `ready_fence`.
    pub(crate) fn schedule_unmake(
        &mut self,
        heap_id: u64,
        heap: H,
        index: u32,
        expected_key: u64,
        check_unmapped: bool,
        ready_fence: u64,
    ) -> ScheduleOutcome {
        let slot_key = (heap_id, index);
        if let Some(existing) = self.slots.get_mut(&slot_key) {
            match existing.kind {
                PendingSlotKind::Publish { key, .. } if key != expected_key => {
                    // A newer key is already queued for this slot; do not let a
                    // stale unmake for an earlier key clobber it.
                    return ScheduleOutcome::IgnoredStaleUnmake;
                }
                PendingSlotKind::Publish { .. } => {
                    let old_fence = existing.ready_fence;
                    *existing = PendingSlotOp {
                        heap_id,
                        heap,
                        index,
                        ready_fence: old_fence.max(ready_fence),
                        kind: PendingSlotKind::Unmake {
                            expected_key,
                            check_unmapped,
                        },
                    };
                    if old_fence == self.min_fence && existing.ready_fence > old_fence {
                        self.recompute_min_fence();
                    }
                    return ScheduleOutcome::CancelledPublish;
                }
                PendingSlotKind::Unmake {
                    expected_key: old_key,
                    check_unmapped: old_check,
                } => {
                    let old_fence = existing.ready_fence;
                    let merged_check = if old_key == expected_key {
                        old_check && check_unmapped
                    } else {
                        check_unmapped
                    };
                    existing.ready_fence = old_fence.max(ready_fence);
                    existing.kind = PendingSlotKind::Unmake {
                        expected_key,
                        check_unmapped: merged_check,
                    };
                    if old_fence == self.min_fence && existing.ready_fence > old_fence {
                        self.recompute_min_fence();
                    }
                    return ScheduleOutcome::Coalesced;
                }
            }
        }
        self.slots.insert(
            slot_key,
            PendingSlotOp {
                heap_id,
                heap,
                index,
                ready_fence,
                kind: PendingSlotKind::Unmake {
                    expected_key,
                    check_unmapped,
                },
            },
        );
        self.min_fence = self.min_fence.min(ready_fence);
        ScheduleOutcome::Queued
    }

    /// Cancels any pending operation on `(heap_id, index)` (for example, after
    /// a synchronous bake publish has already written the final descriptor).
    pub(crate) fn cancel_slot(&mut self, heap_id: u64, index: u32) -> Option<PendingSlotOp<H>> {
        let removed = self.slots.remove(&(heap_id, index))?;
        if removed.ready_fence == self.min_fence {
            self.recompute_min_fence();
        }
        Some(removed)
    }

    /// Cancels every pending operation belonging to `heap_id` when that heap
    /// is dropped.
    pub(crate) fn cancel_heap(&mut self, heap_id: u64) -> usize {
        let before = self.slots.len();
        self.slots.retain(|&(hid, _), _| hid != heap_id);
        let removed = before - self.slots.len();
        if removed > 0 {
            self.recompute_min_fence();
        }
        removed
    }

    /// Drains all operations with `ready_fence <= completed_fence`.
    pub(crate) fn drain_ready(&mut self, completed_fence: u64) -> Vec<PendingSlotOp<H>> {
        if completed_fence < self.min_fence || self.slots.is_empty() {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut next_min = u64::MAX;
        let keys: Vec<(u64, u32)> = self
            .slots
            .iter()
            .filter_map(|(&k, op)| {
                if op.ready_fence <= completed_fence {
                    Some(k)
                } else {
                    next_min = next_min.min(op.ready_fence);
                    None
                }
            })
            .collect();
        for k in keys {
            if let Some(op) = self.slots.remove(&k) {
                ready.push(op);
            }
        }
        self.min_fence = next_min;
        ready
    }

    fn recompute_min_fence(&mut self) {
        self.min_fence = self
            .slots
            .values()
            .map(|op| op.ready_fence)
            .min()
            .unwrap_or(u64::MAX);
    }
}

impl<H> PendingSlotOp<H> {
    fn handle_or_update_source(
        &mut self,
        handle: u64,
        source: PublishSource,
        old_source: PublishSource,
    ) {
        if let PendingSlotKind::Publish {
            handle: h,
            source: s,
            ..
        } = &mut self.kind
        {
            *h = handle;
            // Preserve HeapWorker attribution so heap_worker::STATS stays accurate.
            if source == PublishSource::HeapWorker || old_source == PublishSource::HeapWorker {
                *s = PublishSource::HeapWorker;
            } else {
                *s = source;
            }
        }
    }
}

/// Slots that showed a texture and were rewritten with another, since the
/// start: `[moved, sized, other, none, kept]` (`VICTORY_KEEP_SHOWN`).
pub(crate) static REWRITTEN: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Slots given the 1x1 neutral gray texture instead of null (`VICTORY_KEEP_SHOWN`).
pub(crate) static NEUTRAL_WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Placement failures where a null slot was avoided (`VICTORY_KEEP_SHOWN`):
/// `[kept_old, used_neutral]`.
pub(crate) static PLACEMENT_AVOIDED_NULL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Placement-failure retry throttling counters (`VICTORY_PLACE_RETRY_FRAMES`):
/// `[skipped_fast, retried, failed_again_reused_standin]`.
pub(crate) static PLACEMENT_RETRY_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Fence-deferred descriptor visibility counters (`VICTORY_SHOW_NEW_LATER=1`):
/// - `[0]`: heap_worker publishes deferred behind upload fence
/// - `[1]`: draw-list publishes deferred behind list fence
/// - `[2]`: newly created texture mirrors deferred behind creation fence
/// - `[3]`: deferred publishes applied after fence retired
/// - `[4]`: deferred publishes skipped (superseded, rewritten, or gone)
/// - `[5]`: unmakes deferred (`unmake_stale` + `texture_slot_gone`)
/// - `[6]`: deferred unmakes applied after fence retired
/// - `[7]`: deferred unmakes cancelled/skipped (replaced or remapped)
/// - `[8]`: residency mip-clamp publishes deferred behind upload fence
pub(crate) static SHOW_LATER: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Records one `VICTORY_KEEP_SHOWN` rewrite decision.
pub(crate) fn note_rewritten(kin: Kin, kept: bool) {
    let class = match kin {
        Kin::Moved | Kin::Same => 0,
        Kin::Sized => 1,
        Kin::Other => 2,
        Kin::None => 3,
    };
    REWRITTEN[class].fetch_add(1, Ordering::Relaxed);
    REWRITTEN[4].fetch_add(u64::from(kept), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_off_and_parse_cleanly() {
        assert_eq!(parse_keep_shown(None), 0);
        assert_eq!(parse_keep_shown(Some("")), 0);
        assert_eq!(parse_keep_shown(Some("0")), 0);
        assert_eq!(parse_keep_shown(Some("1")), 1);
        assert_eq!(parse_keep_shown(Some("2")), 2);
        assert_eq!(parse_keep_shown(Some("9")), 2);
        assert_eq!(parse_keep_shown(Some("bad")), 0);

        assert!(!parse_show_new_later(None));
        assert!(!parse_show_new_later(Some("0")));
        assert!(!parse_show_new_later(Some("true")));
        assert!(parse_show_new_later(Some("1")));
        assert!(parse_show_new_later(Some(" 1 ")));
    }

    #[test]
    fn kin_classification_and_keep_levels() {
        let tex = [3, 0, 0, 0, 512, 0, 256, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let desc = |fmt: u32, dim: u32, addr: u32| {
            let mut d = [0u32; 16];
            (d[0], d[1], d[10], d[11]) = (fmt, dim, addr, 0xb);
            d
        };
        let old_d = desc(98, 4, 0x1000_0000);
        let mut twice = tex;
        (twice[4], twice[6], twice[7]) = (1024, 512, 0x9_0001);
        let mut square = tex;
        square[6] = 512;
        let mut buf = tex;
        buf[0] = 1;

        assert_eq!(classify_placed_kin(&tex, &old_d, &tex, &desc(98, 4, 0x1000_0000)), Kin::Same);
        assert_eq!(classify_placed_kin(&tex, &old_d, &tex, &desc(98, 4, 0x2000_0000)), Kin::Moved);
        assert_eq!(classify_placed_kin(&tex, &old_d, &twice, &desc(98, 4, 0x2000_0000)), Kin::Sized);
        assert_eq!(classify_placed_kin(&tex, &old_d, &square, &desc(98, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(classify_placed_kin(&tex, &old_d, &twice, &desc(83, 4, 0x2000_0000)), Kin::Other);
        assert_eq!(classify_placed_kin(&tex, &old_d, &tex, &desc(98, 9, 0x2000_0000)), Kin::None);
        assert_eq!(classify_placed_kin(&tex, &old_d, &buf, &desc(98, 1, 0x2000_0000)), Kin::None);

        assert_eq!(classify_dimension_kin(4, 4), Kin::Other);
        assert_eq!(classify_dimension_kin(4, 5), Kin::None);
        assert_eq!(classify_dimension_kin(0, 4), Kin::None);

        for (kin, expected) in [
            (Kin::Same, [true, true, true]),
            (Kin::Moved, [false, true, true]),
            (Kin::Sized, [false, true, true]),
            (Kin::Other, [false, false, true]),
            (Kin::None, [false, false, false]),
        ] {
            assert_eq!([0, 1, 2].map(|lvl| kin.kept(lvl)), expected, "{kin:?}");
        }
    }

    #[test]
    fn integer_dxgi_formats_are_distinguished_from_color_formats() {
        assert!(is_integer_dxgi_format(42)); // R32_UINT
        assert!(is_integer_dxgi_format(30)); // R8G8B8A8_UINT
        assert!(!is_integer_dxgi_format(28)); // R8G8B8A8_UNORM
        assert!(!is_integer_dxgi_format(98)); // BC7_UNORM
        assert!(!is_integer_dxgi_format(71)); // BC1_UNORM
    }

    #[test]
    fn deferred_queue_respects_fence_order_and_min_fence_fast_path() {
        let mut q: DeferredQueue<u64> = DeferredQueue::new();
        assert!(q.is_empty());
        assert_eq!(q.min_fence(), u64::MAX);

        assert_eq!(
            q.schedule_publish(1, 1, 10, 0x100, 111, 20, PublishSource::HeapWorker),
            ScheduleOutcome::Queued
        );
        assert_eq!(
            q.schedule_publish(1, 1, 11, 0x120, 222, 10, PublishSource::DrawList),
            ScheduleOutcome::Queued
        );
        assert_eq!(
            q.schedule_unmake(1, 1, 12, 333, false, 15),
            ScheduleOutcome::Queued
        );
        assert_eq!(q.min_fence(), 10);
        assert_eq!(q.len(), 3);

        // Nothing drains before fence 10 completes.
        assert!(q.drain_ready(9).is_empty());
        assert_eq!(q.len(), 3);

        // At fence 10 only slot 11 drains; min_fence advances to 15.
        let r10 = q.drain_ready(10);
        assert_eq!(r10.len(), 1);
        assert_eq!(r10[0].index, 11);
        assert_eq!(q.min_fence(), 15);

        // At fence 15 slot 12 unmake drains; min_fence advances to 20.
        let r15 = q.drain_ready(15);
        assert_eq!(r15.len(), 1);
        assert_eq!(r15[0].index, 12);
        assert!(matches!(r15[0].kind, PendingSlotKind::Unmake { expected_key: 333, .. }));
        assert_eq!(q.min_fence(), 20);

        // At fence 25 slot 10 drains; queue empty -> min_fence resets to u64::MAX.
        let r25 = q.drain_ready(25);
        assert_eq!(r25.len(), 1);
        assert_eq!(r25[0].index, 10);
        assert!(q.is_empty());
        assert_eq!(q.min_fence(), u64::MAX);
    }

    #[test]
    fn deferred_queue_coalesces_supersedes_and_orders_publish_vs_unmake() {
        let mut q: DeferredQueue<u64> = DeferredQueue::new();

        // NewTexture held back at fence 5, then HeapWorker uploads same key at fence 8:
        // must wait until upload fence 8 completes and preserve HeapWorker attribution.
        assert_eq!(
            q.schedule_publish(1, 10, 42, 0x420, 1001, 5, PublishSource::NewTexture),
            ScheduleOutcome::Queued
        );
        assert_eq!(
            q.schedule_publish(1, 99, 42, 0x420, 1001, 8, PublishSource::HeapWorker),
            ScheduleOutcome::Coalesced
        );
        assert_eq!(q.min_fence(), 8);
        assert!(q.drain_ready(7).is_empty());

        // An unmake for an older key (999) must NOT clobber pending publish for key 1001.
        assert_eq!(
            q.schedule_unmake(1, 10, 42, 999, false, 9),
            ScheduleOutcome::IgnoredStaleUnmake
        );
        assert_eq!(q.len(), 1);

        // A newer key (1002) supersedes key 1001.
        assert_eq!(
            q.schedule_publish(1, 10, 42, 0x420, 1002, 12, PublishSource::DrawList),
            ScheduleOutcome::SupersededPublish
        );
        assert_eq!(q.min_fence(), 12);

        // An unmake for the SAME pending key (1002) cancels the publish and waits for max fence.
        assert_eq!(
            q.schedule_unmake(1, 10, 42, 1002, true, 11),
            ScheduleOutcome::CancelledPublish
        );
        let drained = q.drain_ready(12);
        assert_eq!(drained.len(), 1);
        assert_eq!(
            drained[0].kind,
            PendingSlotKind::Unmake {
                expected_key: 1002,
                check_unmapped: true,
            }
        );

        // Pending unmake cancelled by a fresh publish.
        assert_eq!(
            q.schedule_unmake(1, 10, 50, 2000, false, 20),
            ScheduleOutcome::Queued
        );
        assert_eq!(
            q.schedule_publish(1, 10, 50, 0x500, 2001, 22, PublishSource::HeapWorker),
            ScheduleOutcome::CancelledUnmake
        );
        assert_eq!(q.min_fence(), 22);
        let r = q.drain_ready(22);
        assert_eq!(r.len(), 1);
        assert!(matches!(
            r[0].kind,
            PendingSlotKind::Publish {
                key: 2001,
                source: PublishSource::HeapWorker,
                ..
            }
        ));
    }

    #[test]
    fn deferred_queue_cancels_slot_and_heap_cleanly() {
        let mut q: DeferredQueue<u64> = DeferredQueue::new();
        q.schedule_publish(1, 1, 1, 0x10, 10, 5, PublishSource::HeapWorker);
        q.schedule_publish(1, 1, 2, 0x20, 20, 9, PublishSource::HeapWorker);
        q.schedule_publish(2, 2, 1, 0x30, 30, 7, PublishSource::DrawList);
        assert_eq!(q.min_fence(), 5);

        assert!(q.cancel_slot(1, 1).is_some());
        assert_eq!(q.min_fence(), 7);
        assert_eq!(q.cancel_heap(2), 1);
        assert_eq!(q.min_fence(), 9);
        assert_eq!(q.cancel_heap(1), 1);
        assert!(q.is_empty());
        assert_eq!(q.min_fence(), u64::MAX);
    }

    #[test]
    fn residency_republish_never_supersedes_or_cancels() {
        let mut q: DeferredQueue<()> = DeferredQueue::new();
        // Idle slot: queues.
        assert!(q.publish_would_coalesce_or_queue(1, 7, 0x10));
        q.schedule_publish(1, (), 7, 0x1000, 0x20, 50, PublishSource::HeapWorker);
        // Same key pending: coalesces (fence raised to max).
        assert!(q.publish_would_coalesce_or_queue(1, 7, 0x20));
        // Older key while a newer key's publish is pending: must not supersede it.
        assert!(!q.publish_would_coalesce_or_queue(1, 7, 0x10));
        // Pending unmake: must not cancel it.
        q.schedule_unmake(1, (), 9, 0x30, false, 60);
        assert!(!q.publish_would_coalesce_or_queue(1, 9, 0x30));
        // Other heap, same index: independent.
        assert!(q.publish_would_coalesce_or_queue(2, 7, 0x10));
    }

    #[test]
    fn place_retry_frames_parsing_and_throttling_policy() {
        assert_eq!(DEFAULT_PLACE_RETRY_FRAMES, 0, "opt-in: off unless set");
        assert_eq!(parse_place_retry_frames(None), 0);
        assert_eq!(parse_place_retry_frames(Some("")), 0);
        assert_eq!(parse_place_retry_frames(Some("bad")), 0);
        assert_eq!(parse_place_retry_frames(Some("60")), 60);
        assert_eq!(parse_place_retry_frames(Some("0")), 0);
        assert_eq!(parse_place_retry_frames(Some("120")), 120);
        assert_eq!(parse_place_retry_frames(Some("99999")), MAX_PLACE_RETRY_FRAMES);

        // Structural failure (room was already ok, e.g. start=0x0):
        // does not retry on room epoch bumps; waits until retry_frame or key change.
        let structural = FailedPlacement {
            key: 42,
            retry_frame: 160,
            room_epoch: 5,
            room_was_ok: true,
            standin_written: true,
        };
        assert!(!should_retry_placement(structural, 42, 100, 5, true, 60));
        assert!(!should_retry_placement(structural, 42, 159, 9, true, 60));
        assert!(should_retry_placement(structural, 42, 160, 5, true, 60));
        // Key change always retries immediately.
        assert!(should_retry_placement(structural, 43, 101, 5, true, 60));
        // retry_frames == 0 disables throttling.
        assert!(should_retry_placement(structural, 42, 101, 5, true, 0));

        // VRAM-pressure failure (`room_was_ok == false`):
        // stays skipped while room_epoch unchanged or room still tight;
        // retries immediately once room_epoch advances AND room_ok_now is true.
        let oom = FailedPlacement {
            key: 77,
            retry_frame: 160,
            room_epoch: 5,
            room_was_ok: false,
            standin_written: true,
        };
        assert!(!should_retry_placement(oom, 77, 105, 5, false, 60));
        assert!(!should_retry_placement(oom, 77, 105, 6, false, 60));
        assert!(!should_retry_placement(oom, 77, 105, 5, true, 60));
        assert!(should_retry_placement(oom, 77, 105, 6, true, 60));
        assert!(should_retry_placement(oom, 77, 160, 5, false, 60));
    }
}
