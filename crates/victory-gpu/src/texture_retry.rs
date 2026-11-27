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

/// Caps `heap_textures` backoff (`most`) for a partly-mapped placed texture
/// whose mapped byte count has not grown since its last upload.
///
/// Leaves backoff unchanged when page 0 is already committed (distant textures
/// intentionally keep high mips unmapped) and caps at `retry_frames` only when
/// page 0 itself is missing.
pub(crate) fn heap_partial_backoff_cap(
    most: u64,
    page0_committed: bool,
    retry_frames: u64,
) -> u64 {
    if retry_frames == 0 || page0_committed {
        most
    } else {
        most.min(retry_frames)
    }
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
    fn heap_backoff_caps_only_when_page0_is_missing() {
        assert_eq!(heap_partial_backoff_cap(64, false, 0), 64);
        assert_eq!(heap_partial_backoff_cap(64, true, 8), 64);
        assert_eq!(heap_partial_backoff_cap(64, false, 8), 8);
        assert_eq!(heap_partial_backoff_cap(4, false, 8), 4);

        assert_eq!(object_partial_retry_delay(0), 120);
        assert_eq!(object_partial_retry_delay(8), 8);
    }
}
