//! Pure, OS-independent policy and telemetry for never-filled partly-mapped
//! texture fallback under `VICTORY_TEXTURE_NO_WAIT=1` (ported from fxceless
//! `83a5593b` / PR #1392) and faster retry of partly-mapped textures.
//!
//! Switches (both default off so trials can A/B independently):
//! - `VICTORY_TEXTURE_NO_WAIT_MAPPED=0|1` (default `0`):
//!   When `VICTORY_TEXTURE_NO_WAIT=1` misses the remap lock and whole-range
//!   `read_into()` fails on a never-filled staging buffer (`last.hash.is_none()`),
//!   fall back to `copy_mapped` so mapped pages are detiled instead of leaving
//!   staging all zeros. Also avoids locking `last.hash` to an all-zero hash
//!   before real non-zero bytes arrive.
//! - `VICTORY_TEXTURE_PARTIAL_RETRY=<frames>` (default `0` = legacy 30/120f):
//!   Tightens the retry interval for actively-sampled partly-mapped textures
//!   from 30 frames down to `<frames>` (and down to `min(<frames>, 2)` while
//!   never detiled or missing page 0), caps `heap_textures` backoff for
//!   page-0-missing placed textures at `<frames>`, and lowers `!whole` texture
//!   object retry from 120 frames to `<frames>`, doubling per try back up to
//!   120. Placed partial slots are uploaded again only when their mapped
//!   64 KiB block set changes ([`ResidencySig`]).

use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

/// Legacy retry interval (frames) for `!committed` actively-sampled textures.
pub(crate) const LEGACY_PARTIAL_RETRY_FRAMES: u64 = 30;
/// Legacy retry interval (frames) for `!whole` texture objects in `heap_textures`.
pub(crate) const LEGACY_OBJECT_PARTIAL_RETRY_FRAMES: u64 = 120;
/// Maximum fast-capped `TextureQueue` looks when page 0 is already committed
/// before relaxing back to the full `most` backoff cap.
pub(crate) const QUEUE_FAST_LOOKS_PAGE0: u8 = 8;
/// Maximum fast-capped `TextureQueue` looks when page 0 is still missing
/// before relaxing back to the full `most` backoff cap.
pub(crate) const QUEUE_FAST_LOOKS_NO_PAGE0: u8 = 12;
/// Maximum same-mapped content-change reuploads per `TextureQueue` partial slot
/// (resets if `mapped` grows or the slot is rewritten/remapped).
pub(crate) const QUEUE_MAX_SAME_MAPPED_REUPLOADS: u8 = 4;

/// Parses `VICTORY_TEXTURE_NO_WAIT_MAPPED`: `"1"` -> `true`, else `false`.
pub(crate) fn parse_no_wait_mapped(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

/// Whether `refresh_unlocked` falls back to `copy_mapped` when a never-filled
/// staging buffer fails whole-range `read_into()` (default off).
pub(crate) fn no_wait_mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_no_wait_mapped(std::env::var("VICTORY_TEXTURE_NO_WAIT_MAPPED").ok().as_deref())
    })
}

/// Parses `VICTORY_TEXTURE_PARTIAL_RETRY`: unset / `"0"` / invalid -> `0`
/// (legacy behavior); positive integer -> clamped to `1..=30` frames.
pub(crate) fn parse_partial_retry(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .map_or(0, |n| n.min(LEGACY_PARTIAL_RETRY_FRAMES))
}

/// Configured `VICTORY_TEXTURE_PARTIAL_RETRY` cadence (`0` = legacy off).
pub(crate) fn partial_retry() -> u64 {
    static FRAMES: OnceLock<u64> = OnceLock::new();
    *FRAMES.get_or_init(|| {
        parse_partial_retry(std::env::var("VICTORY_TEXTURE_PARTIAL_RETRY").ok().as_deref())
    })
}

/// Returns whether a partly-mapped (`!committed`) staging refresh is due on
/// `frame`.
///
/// - When `retry_frames == 0` (default off): exact legacy 30-frame throttle.
/// - When `retry_frames > 0`: uses `retry_frames.min(2).max(1)` while the
///   texture has never been detiled with non-zero bytes or is missing page 0
///   (the smallest mips that prevent solid-black faces/blankets), and
///   `retry_frames` once page 0 is populated.
pub(crate) fn partial_refresh_due(
    frame: u64,
    last_partial: Option<u64>,
    never_detiled: bool,
    page0_committed: bool,
    retry_frames: u64,
) -> bool {
    let Some(at) = last_partial else {
        return true;
    };
    let wait = if retry_frames == 0 {
        LEGACY_PARTIAL_RETRY_FRAMES
    } else if never_detiled || !page0_committed {
        retry_frames.min(2).max(1)
    } else {
        retry_frames
    };
    frame >= at.saturating_add(wait)
}

/// Retry decision for a partly-mapped placed texture in `TextureQueue` whose
/// mapped byte count has not grown since its last upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueRetryDecision {
    /// Frames to wait before looking at this slot again (`due = frame + wait`).
    pub(crate) wait: u64,
    /// True when `wait` is strictly shorter than the legacy `most`-capped wait.
    pub(crate) is_fast: bool,
    /// True on the exact look where the slot exhausts its bounded fast window
    /// and relaxes back to legacy backoff.
    pub(crate) relaxed_now: bool,
}

/// Computes the bounded backoff wait for a partly-mapped `TextureQueue` slot.
///
/// - When `retry_frames == 0`: exact legacy exponential backoff `(1 << looks).min(most)`.
/// - When `retry_frames > 0`: caps exponential backoff at `retry_frames` (or
///   `retry_frames.min(4).max(1)` while page 0 is missing) for a bounded number
///   of looks (`QUEUE_FAST_LOOKS_PAGE0` / `QUEUE_FAST_LOOKS_NO_PAGE0`) so
///   streaming textures catch late-arriving pages quickly, then relaxes back to
///   `most` so permanently sparse textures do not hammer `heap_worker`, and
///   after [`QUEUE_SETTLED_AFTER`] more looks to `most *`
///   [`QUEUE_SETTLED_MOST_MULT`].
pub(crate) fn queue_partial_retry_decision(
    looks: u8,
    most: u64,
    page0_committed: bool,
    retry_frames: u64,
) -> QueueRetryDecision {
    let cap_most = most.max(1);
    let exp = 1u64 << looks.min(16);
    let legacy_wait = exp.min(cap_most);
    if retry_frames == 0 {
        return QueueRetryDecision {
            wait: legacy_wait,
            is_fast: false,
            relaxed_now: false,
        };
    }
    let fast_limit = if page0_committed {
        QUEUE_FAST_LOOKS_PAGE0
    } else {
        QUEUE_FAST_LOOKS_NO_PAGE0
    };
    let fast_cap = if page0_committed {
        cap_most.min(retry_frames)
    } else {
        cap_most.min(retry_frames.min(4).max(1))
    };
    if looks < fast_limit {
        let wait = exp.min(fast_cap);
        QueueRetryDecision {
            wait,
            is_fast: wait < legacy_wait,
            relaxed_now: false,
        }
    } else {
        // Settled: no residency change for many looks. The runtime's own
        // mapping changes reset the slot, so look less often still.
        let cap = if looks >= fast_limit.saturating_add(QUEUE_SETTLED_AFTER) {
            cap_most.saturating_mul(QUEUE_SETTLED_MOST_MULT)
        } else {
            cap_most
        };
        QueueRetryDecision {
            wait: exp.min(cap),
            is_fast: false,
            relaxed_now: looks == fast_limit && legacy_wait > fast_cap,
        }
    }
}

/// Whether `heap_textures` should sample a 48 KiB content fingerprint on a
/// partly-mapped slot whose mapped byte count stayed unchanged, to detect
/// in-place streaming writes into already-mapped pages.
///
/// Strictly bounded to at most 3 looks (`looks` 1, 3, 6) and at most
/// [`QUEUE_MAX_SAME_MAPPED_REUPLOADS`] reuploads per partial slot.
pub(crate) const fn should_recheck_partial_content(
    looks: u8,
    part_reuploads: u8,
    retry_frames: u64,
) -> bool {
    retry_frames > 0
        && part_reuploads < QUEUE_MAX_SAME_MAPPED_REUPLOADS
        && matches!(looks, 1 | 3 | 6)
}

/// Looks after the fast window during which a still-partial `TextureQueue`
/// slot keeps the legacy `most` cap, before the settled cap applies.
pub(crate) const QUEUE_SETTLED_AFTER: u8 = 4;
/// Settled backoff cap for a partial slot whose residency has not changed for
/// many looks, as a multiple of `most` (about four seconds of frames). The
/// runtime reports every mapping change it makes (`descriptor::host::remapped`
/// resets the slot), so these looks only catch what it does not report.
pub(crate) const QUEUE_SETTLED_MOST_MULT: u64 = 4;

/// The mapped part of a partly-mapped texture, as seen by the 64 KiB block
/// walk of `texture::mapped_bytes`: the bytes mapped and an order-dependent
/// hash of which blocks are mapped (`set`, never 0 when `mapped > 0`).
///
/// Two signatures with the same `mapped` and a different `set` mean pages were
/// mapped in place of others; a byte count alone misses that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidencySig {
    pub(crate) mapped: u64,
    pub(crate) set: u64,
}

/// Builds a [`ResidencySig`] one block at a time, in address order.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ResidencySigBuilder {
    mapped: u64,
    hash: u64,
}

impl ResidencySigBuilder {
    /// Block number `index` (from the texture's first block) covering `bytes`
    /// of the texture's range, mapped or not.
    pub(crate) fn block(&mut self, index: u64, bytes: u64, present: bool) {
        if !present {
            return;
        }
        self.mapped += bytes;
        // splitmix64 step over the present block numbers.
        let mut z = (self.hash ^ index).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.hash = z ^ (z >> 31);
    }

    pub(crate) fn finish(self) -> ResidencySig {
        ResidencySig {
            mapped: self.mapped,
            set: if self.mapped == 0 { 0 } else { self.hash | 1 },
        }
    }
}

/// What changed between the residency recorded at a partly-mapped slot's last
/// upload (`prev`) and now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResidencyChange {
    /// Never uploaded in part (`prev.mapped == 0`): upload.
    First,
    /// More bytes mapped than at the last upload: upload.
    Grew,
    /// As many bytes mapped, but other blocks (pages mapped in place of
    /// others): upload.
    Moved,
    /// Fewer bytes mapped: the host copy keeps what it had (better than
    /// zeros); no upload, and the recorded residency stays the larger one so
    /// pages that come back do not upload again.
    Shrank,
    /// The same blocks: nothing new to upload.
    Same,
}

impl ResidencyChange {
    /// Whether the slot's texture should be uploaded again.
    pub(crate) const fn uploads(self) -> bool {
        matches!(self, Self::First | Self::Grew | Self::Moved)
    }
}

/// Compares a partly-mapped slot's residency with the one at its last upload.
/// `prev.set == 0` with `prev.mapped > 0` is a slot recorded by byte count
/// alone: an equal count is then `Same`.
pub(crate) const fn residency_change(prev: ResidencySig, now: ResidencySig) -> ResidencyChange {
    if prev.mapped == 0 {
        ResidencyChange::First
    } else if now.mapped > prev.mapped {
        ResidencyChange::Grew
    } else if now.mapped < prev.mapped {
        ResidencyChange::Shrank
    } else if prev.set != 0 && now.set != prev.set {
        ResidencyChange::Moved
    } else {
        ResidencyChange::Same
    }
}

/// Retry delay (in frames) for a `!whole` texture object in `heap_textures`
/// after `tries` partial uploads in a row with no slot write in between:
/// `retry_frames`, doubling with each try, up to the legacy 120 frames.
/// `retry_frames == 0`: the legacy 120 frames.
pub(crate) const fn object_partial_retry_backoff(retry_frames: u64, tries: u8) -> u64 {
    if retry_frames == 0 {
        return LEGACY_OBJECT_PARTIAL_RETRY_FRAMES;
    }
    let shift = if tries > 8 { 8 } else { tries as u32 };
    let wait = retry_frames << shift;
    if wait > LEGACY_OBJECT_PARTIAL_RETRY_FRAMES {
        LEGACY_OBJECT_PARTIAL_RETRY_FRAMES
    } else {
        wait
    }
}

/// Partial slots whose mapped byte count stayed the same while other blocks
/// were mapped (`ResidencyChange::Moved`), uploaded again.
pub(crate) static QUEUE_PARTIAL_MOVED: AtomicU64 = AtomicU64::new(0);
/// Looks at partial slots that found fewer bytes mapped than at the last
/// upload (`ResidencyChange::Shrank`): not uploaded.
pub(crate) static QUEUE_PARTIAL_SHRANK: AtomicU64 = AtomicU64::new(0);
/// `!whole` texture-object retries scheduled later than `retry_frames`
/// because of [`object_partial_retry_backoff`].
pub(crate) static OBJECT_PARTIAL_BACKED_OFF: AtomicU64 = AtomicU64::new(0);

/// Counters since start for `VICTORY_TEXTURE_NO_WAIT_MAPPED=1`:
/// `[rescued_non_zero, still_all_zero]`.
pub(crate) static NO_WAIT_FALLBACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Count of actively-sampled partial refreshes triggered earlier than the
/// legacy 30-frame window (`VICTORY_TEXTURE_PARTIAL_RETRY`).
pub(crate) static PARTIAL_FAST_RETRIES: AtomicU64 = AtomicU64::new(0);

/// Count of `TextureQueue` partial-slot retries scheduled faster than the
/// legacy `most`-capped backoff (`VICTORY_TEXTURE_PARTIAL_RETRY`).
pub(crate) static QUEUE_PARTIAL_FAST_RETRIES: AtomicU64 = AtomicU64::new(0);

/// Count of `TextureQueue` partial slots re-uploaded because mapped content
/// changed in place while mapped byte count stayed unchanged.
pub(crate) static QUEUE_PARTIAL_REUPLOAD_SAME_MAPPED: AtomicU64 = AtomicU64::new(0);

/// Count of `TextureQueue` partial slots that exhausted their bounded fast
/// retry window and relaxed back to legacy backoff.
pub(crate) static QUEUE_PARTIAL_RELAXED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_default_off_and_clamp() {
        assert!(!parse_no_wait_mapped(None));
        assert!(!parse_no_wait_mapped(Some("0")));
        assert!(!parse_no_wait_mapped(Some("yes")));
        assert!(parse_no_wait_mapped(Some("1")));
        assert!(parse_no_wait_mapped(Some(" 1 ")));

        assert_eq!(parse_partial_retry(None), 0);
        assert_eq!(parse_partial_retry(Some("0")), 0);
        assert_eq!(parse_partial_retry(Some("bad")), 0);
        assert_eq!(parse_partial_retry(Some("8")), 8);
        assert_eq!(parse_partial_retry(Some("1")), 1);
        assert_eq!(parse_partial_retry(Some("99")), LEGACY_PARTIAL_RETRY_FRAMES);
    }

    #[test]
    fn partial_refresh_due_preserves_legacy_and_accelerates_missing_page0() {
        // First read is always due.
        assert!(partial_refresh_due(10, None, true, false, 0));
        assert!(partial_refresh_due(10, None, false, true, 8));

        // Legacy (retry_frames = 0): strictly 30 frames regardless of page 0.
        assert!(!partial_refresh_due(39, Some(10), true, false, 0));
        assert!(partial_refresh_due(40, Some(10), true, false, 0));

        // Configured retry_frames = 8 with page 0 present and detiled: 8 frames.
        assert!(!partial_refresh_due(17, Some(10), false, true, 8));
        assert!(partial_refresh_due(18, Some(10), false, true, 8));

        // Missing page 0 or never detiled: fast 2-frame cadence (or 1 if retry_frames=1).
        assert!(!partial_refresh_due(11, Some(10), false, false, 8));
        assert!(partial_refresh_due(12, Some(10), false, false, 8));
        assert!(partial_refresh_due(12, Some(10), true, true, 8));
        assert!(partial_refresh_due(11, Some(10), true, false, 1));
    }

    #[test]
    fn queue_partial_retry_is_fast_and_bounded_for_both_page0_states() {
        // Off (retry_frames = 0): exact legacy exponential backoff up to `most`.
        for (looks, expected) in [(0, 1), (1, 2), (2, 4), (3, 8), (4, 16), (6, 64), (10, 64)] {
            let d = queue_partial_retry_decision(looks, 64, true, 0);
            assert_eq!(d.wait, expected);
            assert!(!d.is_fast);
            assert!(!d.relaxed_now);
        }

        // retry_frames = 8, page0 = true: fast-capped at 8f for looks 4..8,
        // relaxes to 64f at look 8, stays 64f thereafter.
        assert_eq!(
            queue_partial_retry_decision(3, 64, true, 8),
            QueueRetryDecision { wait: 8, is_fast: false, relaxed_now: false }
        );
        for looks in 4..QUEUE_FAST_LOOKS_PAGE0 {
            assert_eq!(
                queue_partial_retry_decision(looks, 64, true, 8),
                QueueRetryDecision { wait: 8, is_fast: true, relaxed_now: false },
                "looks={looks}"
            );
        }
        assert_eq!(
            queue_partial_retry_decision(QUEUE_FAST_LOOKS_PAGE0, 64, true, 8),
            QueueRetryDecision { wait: 64, is_fast: false, relaxed_now: true }
        );
        assert_eq!(
            queue_partial_retry_decision(QUEUE_FAST_LOOKS_PAGE0 + 1, 64, true, 8),
            QueueRetryDecision { wait: 64, is_fast: false, relaxed_now: false }
        );

        // retry_frames = 8, page0 = false: tighter 4f cap for looks 3..12, then relaxes.
        for looks in 3..QUEUE_FAST_LOOKS_NO_PAGE0 {
            assert_eq!(
                queue_partial_retry_decision(looks, 64, false, 8),
                QueueRetryDecision { wait: 4, is_fast: true, relaxed_now: false },
                "looks={looks}"
            );
        }
        assert_eq!(
            queue_partial_retry_decision(QUEUE_FAST_LOOKS_NO_PAGE0, 64, false, 8),
            QueueRetryDecision { wait: 64, is_fast: false, relaxed_now: true }
        );

        // When `most` is already smaller than `retry_frames`, never exceeds `most`.
        assert_eq!(
            queue_partial_retry_decision(5, 4, true, 8),
            QueueRetryDecision { wait: 4, is_fast: false, relaxed_now: false }
        );

        assert_eq!(object_partial_retry_backoff(0, 0), 120);
        assert_eq!(object_partial_retry_backoff(8, 0), 8);
    }

    fn sig(blocks: &[bool]) -> ResidencySig {
        let mut b = ResidencySigBuilder::default();
        for (i, &present) in blocks.iter().enumerate() {
            b.block(i as u64, 64 << 10, present);
        }
        b.finish()
    }

    #[test]
    fn residency_signature_tracks_the_mapped_block_set() {
        // Nothing mapped: an empty signature.
        assert_eq!(sig(&[false, false]), ResidencySig::default());
        let a = sig(&[true, true, false, false]);
        assert_eq!(a.mapped, 128 << 10);
        assert_ne!(a.set, 0);
        // The same blocks: the same signature, every time.
        assert_eq!(a, sig(&[true, true, false, false]));
        // As many bytes, other blocks: same count, another set.
        let b = sig(&[true, false, true, false]);
        assert_eq!(b.mapped, a.mapped);
        assert_ne!(b.set, a.set);
        let c = sig(&[false, true, true, false]);
        assert_ne!(c.set, a.set);
        assert_ne!(c.set, b.set);
        // A short last block counts its own bytes.
        let mut short = ResidencySigBuilder::default();
        short.block(0, 64 << 10, true);
        short.block(1, 4096, true);
        assert_eq!(short.finish().mapped, (64 << 10) + 4096);
    }

    #[test]
    fn partial_slot_uploads_only_on_new_residency() {
        let two = sig(&[true, true, false, false]);
        let three = sig(&[true, true, true, false]);
        let moved = sig(&[true, false, true, false]);
        let one = sig(&[true, false, false, false]);
        // Never uploaded in part.
        assert_eq!(residency_change(ResidencySig::default(), two), ResidencyChange::First);
        // The static scene: the same pages look after look, no upload.
        assert_eq!(residency_change(two, two), ResidencyChange::Same);
        assert!(!residency_change(two, two).uploads());
        // Pages arrive: upload.
        assert_eq!(residency_change(two, three), ResidencyChange::Grew);
        assert!(residency_change(two, three).uploads());
        // Pages mapped in place of others: upload, though the count is the same.
        assert_eq!(residency_change(two, moved), ResidencyChange::Moved);
        assert!(residency_change(two, moved).uploads());
        // Pages leave: keep the host copy, no upload.
        assert_eq!(residency_change(three, one), ResidencyChange::Shrank);
        assert!(!residency_change(three, one).uploads());
        // Recorded by byte count alone (no set): equal count is unchanged.
        let counted = ResidencySig { mapped: two.mapped, set: 0 };
        assert_eq!(residency_change(counted, moved), ResidencyChange::Same);
        assert_eq!(residency_change(counted, three), ResidencyChange::Grew);
    }

    #[test]
    fn settled_partial_slots_back_off_past_most() {
        let most = 40;
        // Fast window, then `most` for QUEUE_SETTLED_AFTER looks, then 4x `most`.
        let waits: Vec<u64> = (0..20u8)
            .map(|looks| queue_partial_retry_decision(looks, most, true, 8).wait)
            .collect();
        assert_eq!(&waits[..8], &[1, 2, 4, 8, 8, 8, 8, 8]);
        let settled_at = usize::from(QUEUE_FAST_LOOKS_PAGE0 + QUEUE_SETTLED_AFTER);
        assert!(waits[8..settled_at].iter().all(|&w| w == most));
        assert!(waits[settled_at..].iter().all(|&w| w == most * QUEUE_SETTLED_MOST_MULT));
        // Never faster than the legacy backoff once out of the fast window.
        for looks in QUEUE_FAST_LOOKS_PAGE0..40 {
            let legacy = queue_partial_retry_decision(looks, most, true, 0).wait;
            assert!(queue_partial_retry_decision(looks, most, true, 8).wait >= legacy);
        }
        // Page 0 missing: the same settling after its longer fast window.
        let settled_no_page0 = QUEUE_FAST_LOOKS_NO_PAGE0 + QUEUE_SETTLED_AFTER;
        assert_eq!(
            queue_partial_retry_decision(settled_no_page0, most, false, 8).wait,
            most * QUEUE_SETTLED_MOST_MULT
        );
        // Legacy (retry 0) is unchanged: capped at `most` forever.
        assert_eq!(queue_partial_retry_decision(30, most, true, 0).wait, most);
    }

    #[test]
    fn object_partial_retries_back_off_to_the_legacy_wait() {
        assert_eq!(object_partial_retry_backoff(0, 0), LEGACY_OBJECT_PARTIAL_RETRY_FRAMES);
        assert_eq!(object_partial_retry_backoff(0, 9), LEGACY_OBJECT_PARTIAL_RETRY_FRAMES);
        let waits: Vec<u64> = (0..8).map(|t| object_partial_retry_backoff(8, t)).collect();
        assert_eq!(waits, [8, 16, 32, 64, 120, 120, 120, 120]);
        assert_eq!(object_partial_retry_backoff(8, u8::MAX), LEGACY_OBJECT_PARTIAL_RETRY_FRAMES);
        assert_eq!(object_partial_retry_backoff(30, 0), 30);
        assert_eq!(object_partial_retry_backoff(30, 2), 120);
    }

    #[test]
    fn partial_content_recheck_is_strictly_bounded() {
        assert!(!should_recheck_partial_content(1, 0, 0));
        assert!(!should_recheck_partial_content(0, 0, 8));
        assert!(should_recheck_partial_content(1, 0, 8));
        assert!(!should_recheck_partial_content(2, 0, 8));
        assert!(should_recheck_partial_content(3, 1, 8));
        assert!(should_recheck_partial_content(6, 3, 8));
        assert!(!should_recheck_partial_content(7, 0, 8));
        assert!(!should_recheck_partial_content(1, QUEUE_MAX_SAME_MAPPED_REUPLOADS, 8));
    }
}
