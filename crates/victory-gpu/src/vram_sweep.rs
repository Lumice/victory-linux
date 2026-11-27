//! Pure, OS-independent VRAM-headroom-aware texture sweep policy and telemetry
//! (`VICTORY_SWEEP_FREE_MB`, `VICTORY_VRAM_IDLE_MS`).
//!
//! Both switches default to `0` (off), preserving the legacy `host::vram_idle_ms`
//! schedule (`5000 / 2500 / 1000 ms`).
//!
//! With `VICTORY_SWEEP_FREE_MB=<MB>` enabled (for example `1024`), idle-time
//! eviction in `resource::let_go_idle` is skipped while effective VRAM headroom
//! (bounded by both raw DXGI `budget - used` and `resource::room()`'s line
//! `budget * room_percent / 100 - (used + reserved)`) stays at or above the
//! target threshold, while unmapped (`source_gone`) placed textures are still
//! reclaimed promptly. Once headroom drops below the threshold, idle eviction
//! ramps smoothly down to `1000 ms` before `resource::room()` slams shut and
//! parks new textures in `TextureQueue::held`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default base idle timeout (ms) when `VICTORY_SWEEP_FREE_MB > 0` and
/// `VICTORY_VRAM_IDLE_MS` is not explicitly set.
pub(crate) const DEFAULT_HEADROOM_IDLE_MS: u64 = 30_000;

/// Minimum allowed idle timeout (ms) so handles not yet recorded into a list or
/// slot remain protected across in-flight recording.
pub(crate) const MIN_IDLE_MS: u64 = 1_000;
const MAX_IDLE_MS: u64 = 3_600_000;
const MAX_FREE_MB: u64 = 32_768;

/// What `resource::let_go_idle` should evict on this sweep tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SweepPolicy {
    /// Plenty of VRAM headroom: skip idle-time eviction and only reclaim
    /// unmapped (`source_gone`) placed textures held by no slot or list.
    UnmappedOnly,
    /// Reclaim unmapped textures plus filled textures idle for at least `ms`.
    IdleMs(u64),
}

/// Parses `VICTORY_SWEEP_FREE_MB`: `0` / unset / invalid -> `0` (off),
/// otherwise clamped to `[1, 32768]` MiB.
pub(crate) fn parse_sweep_free_mb(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(0, |mb| mb.min(MAX_FREE_MB))
}

/// Parses `VICTORY_VRAM_IDLE_MS`: `0` / unset / invalid -> `0` (off),
/// otherwise clamped to `[1000, 3_600_000]` ms.
pub(crate) fn parse_vram_idle_ms(val: Option<&str>) -> u64 {
    match val.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(ms) if ms > 0 => ms.clamp(MIN_IDLE_MS, MAX_IDLE_MS),
        _ => 0,
    }
}

/// Target VRAM headroom threshold in MiB (`VICTORY_SWEEP_FREE_MB`, default `0` = off).
pub(crate) fn sweep_free_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        parse_sweep_free_mb(std::env::var("VICTORY_SWEEP_FREE_MB").ok().as_deref())
    })
}

/// Explicit base idle timeout in ms (`VICTORY_VRAM_IDLE_MS`, default `0` = off).
pub(crate) fn vram_idle_ms_override() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        parse_vram_idle_ms(std::env::var("VICTORY_VRAM_IDLE_MS").ok().as_deref())
    })
}

/// Whether either VRAM-aware sweep switch is active.
pub(crate) fn enabled() -> bool {
    sweep_free_mb() > 0 || vram_idle_ms_override() > 0
}

/// Legacy `host::vram_idle_ms` schedule (`5000 / 2500 / 1000 ms`).
pub(crate) fn legacy_vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Pure sweep policy decision for unit testing and `resource::let_go_idle`.
pub(crate) fn sweep_policy(
    video_memory: Option<[u64; 4]>,
    room_percent: u64,
    reserved_bytes: u64,
    free_mb: u64,
    idle_ms_override: u64,
) -> SweepPolicy {
    if free_mb == 0 && idle_ms_override == 0 {
        return SweepPolicy::IdleMs(legacy_vram_idle_ms(video_memory));
    }
    if free_mb == 0 {
        let base = idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS);
        let moderate = (base / 2).clamp(MIN_IDLE_MS, 5_000).min(base);
        let Some([budget, used, ..]) = video_memory else {
            return SweepPolicy::IdleMs(base);
        };
        if budget == 0 {
            return SweepPolicy::IdleMs(base);
        }
        let used_pct = (u128::from(used) * 100) / u128::from(budget);
        return if used_pct >= 85 {
            SweepPolicy::IdleMs(MIN_IDLE_MS)
        } else if used_pct >= 75 {
            SweepPolicy::IdleMs(moderate)
        } else {
            SweepPolicy::IdleMs(base)
        };
    }

    let base = if idle_ms_override > 0 {
        idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS)
    } else {
        DEFAULT_HEADROOM_IDLE_MS
    };
    let moderate = (base / 4).clamp(MIN_IDLE_MS, 5_000).min(base);
    let free_target = free_mb.min(MAX_FREE_MB) << 20;
    let Some([budget, used, ..]) = video_memory else {
        return SweepPolicy::IdleMs(base);
    };
    if budget == 0 {
        return SweepPolicy::IdleMs(base);
    }
    let raw_free = budget.saturating_sub(used);
    let room_limit = (budget / 100).saturating_mul(room_percent.clamp(50, 97));
    let room_free = room_limit.saturating_sub(used.saturating_add(reserved_bytes));
    let effective_free = raw_free.min(room_free);
    let used_pct = (u128::from(used) * 100) / u128::from(budget);

    if effective_free >= free_target && used_pct < 85 {
        SweepPolicy::UnmappedOnly
    } else if effective_free < free_target / 4 || used_pct >= 85 {
        SweepPolicy::IdleMs(MIN_IDLE_MS)
    } else if effective_free < free_target / 2 || used_pct >= 75 {
        SweepPolicy::IdleMs(moderate)
    } else {
        SweepPolicy::IdleMs(base)
    }
}

/// Evaluates [`sweep_policy`] using the configured environment switches.
pub(crate) fn decide(
    video_memory: Option<[u64; 4]>,
    room_percent: u64,
    reserved_bytes: u64,
) -> SweepPolicy {
    sweep_policy(
        video_memory,
        room_percent,
        reserved_bytes,
        sweep_free_mb(),
        vram_idle_ms_override(),
    )
}

/// Telemetry counters since the start:
/// - `[0]` sweeps that skipped idle-time eviction (headroom above threshold)
/// - `[1]` sweeps that ran idle-time eviction
/// - `[2]` filled host copies evicted as unmapped (`source_gone`)
/// - `[3]` filled host copies evicted as idle
/// - `[4]` bytes evicted as idle
pub(crate) static SWEEP_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Non-null stand-in telemetry since the start:
/// - `[0]` `HostHeap::unmake` replaced evicted/stale texture slot with neutral stand-in
/// - `[1]` `TextureQueue::held` slot ensured neutral stand-in instead of null
pub(crate) static STANDIN_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn record_sweep(
    unmapped_only: bool,
    unmapped_evicted: u64,
    idle_evicted: u64,
    idle_bytes: u64,
) {
    SWEEP_STATS[usize::from(!unmapped_only)].fetch_add(1, Ordering::Relaxed);
    if unmapped_evicted > 0 {
        SWEEP_STATS[2].fetch_add(unmapped_evicted, Ordering::Relaxed);
    }
    if idle_evicted > 0 {
        SWEEP_STATS[3].fetch_add(idle_evicted, Ordering::Relaxed);
        SWEEP_STATS[4].fetch_add(idle_bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn switches_default_off_and_clamp() {
        assert_eq!(parse_sweep_free_mb(None), 0);
        assert_eq!(parse_sweep_free_mb(Some("")), 0);
        assert_eq!(parse_sweep_free_mb(Some("0")), 0);
        assert_eq!(parse_sweep_free_mb(Some("1024")), 1024);
        assert_eq!(parse_sweep_free_mb(Some("999999")), MAX_FREE_MB);

        assert_eq!(parse_vram_idle_ms(None), 0);
        assert_eq!(parse_vram_idle_ms(Some("0")), 0);
        assert_eq!(parse_vram_idle_ms(Some("250")), MIN_IDLE_MS);
        assert_eq!(parse_vram_idle_ms(Some("30000")), 30_000);
        assert_eq!(parse_vram_idle_ms(Some("99999999")), MAX_IDLE_MS);
    }

    #[test]
    fn legacy_policy_matches_vram_idle_ms() {
        let cases = [
            None,
            Some([0, 100, 0, 0]),
            Some([100, 74, 0, 0]),
            Some([100, 75, 0, 0]),
            Some([100, 84, 0, 0]),
            Some([100, 85, 0, 0]),
            Some([10_000 * MIB, 12_000 * MIB, 0, 0]),
        ];
        for vm in cases {
            assert_eq!(
                sweep_policy(vm, 90, 700 * MIB, 0, 0),
                SweepPolicy::IdleMs(legacy_vram_idle_ms(vm))
            );
        }
    }

    #[test]
    fn headroom_gated_skips_idle_when_plenty_and_ramps_before_room_cutoff() {
        // Mirrors RTX 5070 12 GiB DXGI budget (~9,982 MiB), room_percent=90 (~8,984 MiB),
        // reserved=700 MiB (room cutoff ~8,284 MiB), free_mb=1024 MiB.
        let budget = 9_982 * MIB;
        let reserved = 700 * MIB;
        let free_mb = 1024;
        let idle = 30_000;

        // 6,500 MiB used -> ~1,784 MiB room headroom >= 1,024 MiB -> skip idle eviction.
        assert_eq!(
            sweep_policy(Some([budget, 6_500 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            SweepPolicy::UnmappedOnly
        );
        // 7,400 MiB used -> ~884 MiB headroom (< 1,024, >= 512, < 75%) -> gentle 30s idle.
        assert_eq!(
            sweep_policy(Some([budget, 7_400 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            SweepPolicy::IdleMs(30_000)
        );
        // 7,900 MiB used -> ~384 MiB headroom (< 512, >= 256) -> moderate 5s idle.
        assert_eq!(
            sweep_policy(Some([budget, 7_900 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            SweepPolicy::IdleMs(5_000)
        );
        // 8,100 MiB used -> ~184 MiB headroom (< 256) -> aggressive 1s idle before room() fails.
        assert_eq!(
            sweep_policy(Some([budget, 8_100 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            SweepPolicy::IdleMs(1_000)
        );
        // 8,600 MiB used (>= 85% of budget) -> aggressive 1s idle even if reserved were 0.
        assert_eq!(
            sweep_policy(Some([budget, 8_600 * MIB, 0, 0]), 90, 0, free_mb, idle),
            SweepPolicy::IdleMs(1_000)
        );
        // No DXGI telemetry -> safe fallback to base idle timeout (never disable eviction blindly).
        assert_eq!(
            sweep_policy(None, 90, reserved, free_mb, idle),
            SweepPolicy::IdleMs(30_000)
        );
        // Default base when idle_ms_override == 0 is 30_000 ms.
        assert_eq!(
            sweep_policy(Some([budget, 7_400 * MIB, 0, 0]), 90, reserved, free_mb, 0),
            SweepPolicy::IdleMs(DEFAULT_HEADROOM_IDLE_MS)
        );
    }

    #[test]
    fn idle_override_without_free_mb_scales_under_pressure() {
        let budget = 10_000 * MIB;
        assert_eq!(
            sweep_policy(Some([budget, 5_000 * MIB, 0, 0]), 90, 0, 0, 20_000),
            SweepPolicy::IdleMs(20_000)
        );
        assert_eq!(
            sweep_policy(Some([budget, 7_600 * MIB, 0, 0]), 90, 0, 0, 20_000),
            SweepPolicy::IdleMs(5_000)
        );
        assert_eq!(
            sweep_policy(Some([budget, 8_600 * MIB, 0, 0]), 90, 0, 0, 20_000),
            SweepPolicy::IdleMs(1_000)
        );
    }
}
