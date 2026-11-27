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
//!   object retry from 120 frames to `<frames>`.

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
///   `most` so permanently sparse textures do not hammer `heap_worker`.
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
        QueueRetryDecision {
            wait: legacy_wait,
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

/// Retry delay (in frames) for `!whole` texture objects in `heap_textures`.
pub(crate) const fn object_partial_retry_delay(retry_frames: u64) -> u64 {
    if retry_frames == 0 {
        LEGACY_OBJECT_PARTIAL_RETRY_FRAMES
    } else {
        retry_frames
    }
}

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

        assert_eq!(object_partial_retry_delay(0), 120);
        assert_eq!(object_partial_retry_delay(8), 8);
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
