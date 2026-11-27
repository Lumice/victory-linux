//! Pure, OS-independent classification, candidate extraction, and telemetry
//! for `VICTORY_BAKE_SOURCES=1` (adapted from victory-nvidia `b3d49db3`).
//!
//! Default off (`VICTORY_BAKE_SOURCES=0` or unset) so trials can A/B it.
//!
//! GTA VI bakes character skin and clothing decorations once into offscreen
//! atlases (`PS_BakeDecorations_*`, `PS_DecorationBlend_*`, ped compositor
//! geometry stages, and multi-RT square bakes). Those shaders pick source
//! textures by bindless heap slot index read from CBV byte `0x20` and from
//! 304-byte records in the pixel stage's structured SRV buffer (`[0x78, 0x7c)`
//! of the constants). If any source slot still shows null, a `KEEP_SHOWN`
//! stand-in, or stale/partial/zero bytes when the bake runs, the wrong pixels
//! (solid-black face or colored skin artifacts) are baked permanently into the
//! character atlas.

use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Pixel shaders of the title's decoration/skin bakes (first 16 hex digits of
/// container hash): extends `pipeline_wait::BAKE_PIXEL_SHADERS` with the three
/// additional permutations identified in `victory-nvidia`.
pub(crate) const ALL_BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by ped texture compositor / decoration bake
/// permutations (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh).
pub(crate) const BAKE_GEOMETRY_SHADERS: [&str; 2] = [
    "089d6271be6650ef",
    "d4111a6e6ea49d91",
];

/// Parses `VICTORY_BAKE_SOURCES`: `"1"` -> `true`, anything else / unset -> `false`.
pub(crate) fn parse_bake_sources(val: Option<&str>) -> bool {
    val.is_some_and(|v| v.trim() == "1")
}

/// Whether synchronous bake-source verification and upload is enabled
/// (`VICTORY_BAKE_SOURCES=1`; default off).
pub(crate) fn bake_sources_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_bake_sources(std::env::var("VICTORY_BAKE_SOURCES").ok().as_deref())
    })
}

/// Whether a shader stage hash matches one of the known decoration/ped bake
/// pixel or geometry stages.
pub(crate) fn is_bake_stage_hash(hash: &str) -> bool {
    ALL_BAKE_PIXEL_SHADERS.contains(&hash) || BAKE_GEOMETRY_SHADERS.contains(&hash)
}

/// Heuristic fallback for ped/decoration bakes beyond known hashes: no depth
/// target, at least 4 colour render targets, first target square and `>= 512`.
pub(crate) fn is_multi_rt_square_bake(
    has_depth: bool,
    target_count: usize,
    first_target_dims: Option<(u64, u32)>,
) -> bool {
    !has_depth
        && target_count >= 4
        && first_target_dims.is_some_and(|(w, h)| w >= 512 && w == u64::from(h))
}

/// Extracts the decoration record range `[first, end)` stored at bytes `0x78`
/// and `0x7c` of a bake draw's constant buffer, if it is a plausible non-empty
/// range of at most 256 records.
pub(crate) fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

/// Extracts unique non-zero candidate texture descriptor slot indices from
/// `words` in discovery order, capped at 1,024 slots.
pub(crate) fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

/// Counts kept by `bring_bake_sources` since start:
/// - `[0]` bakes checked
/// - `[1]` candidate texture sources found
/// - `[2]` already up to date (slot shows view + full non-zero title bytes uploaded)
/// - `[3]` slot showed another view (stand-in/neutral/old) -> uploaded + published
/// - `[4]` texture had no host copy yet -> created + uploaded + published
/// - `[5]` host-written texture published into slot
/// - `[6]` source memory unmapped (`mapped == 0`)
/// - `[7]` host copy held stale/partial/zero bytes -> re-uploaded synchronously
/// - `[8]` upload/creation failed
pub(crate) const BAKE_SOURCE_COUNTS: usize = 9;
pub(crate) static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] =
    [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// Adds one bake draw's counts to [`BAKE_SOURCES`] and logs whenever a bake
/// rescued stale/missing sources (first 256) and at power-of-two totals.
pub(crate) fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: [u64; BAKE_SOURCE_COUNTS] = std::array::from_fn(|i| {
        BAKE_SOURCES[i].fetch_add(n[i], Ordering::Relaxed) + n[i]
    });
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "decoration bake sources brought up to date synchronously before bake (VICTORY_BAKE_SOURCES=1)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start (VICTORY_BAKE_SOURCES=1)"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_sources_switch_defaults_off() {
        assert!(!parse_bake_sources(None));
        assert!(!parse_bake_sources(Some("")));
        assert!(!parse_bake_sources(Some("0")));
        assert!(!parse_bake_sources(Some("true")));
        assert!(parse_bake_sources(Some("1")));
        assert!(parse_bake_sources(Some(" 1 ")));
    }

    #[test]
    fn bake_stage_and_multi_rt_detection() {
        for h in ALL_BAKE_PIXEL_SHADERS {
            assert!(is_bake_stage_hash(h));
        }
        for h in BAKE_GEOMETRY_SHADERS {
            assert!(is_bake_stage_hash(h));
        }
        assert!(!is_bake_stage_hash("0000000000000000"));

        assert!(is_multi_rt_square_bake(false, 4, Some((2048, 2048))));
        assert!(is_multi_rt_square_bake(false, 5, Some((512, 512))));
        assert!(!is_multi_rt_square_bake(true, 4, Some((2048, 2048))));
        assert!(!is_multi_rt_square_bake(false, 3, Some((2048, 2048))));
        assert!(!is_multi_rt_square_bake(false, 4, Some((256, 256))));
        assert!(!is_multi_rt_square_bake(false, 4, Some((1920, 1080))));
        assert!(!is_multi_rt_square_bake(false, 4, None));
    }

    #[test]
    fn bake_record_range_reads_0x78_and_rejects_invalid() {
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        // Empty, reversed, over cap, or short buffer.
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    #[test]
    fn bake_candidates_dedup_order_and_cap() {
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(
            bake_candidates(words, |w| w < 1000 && w != 7),
            vec![12, 9, 5]
        );
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }
}
