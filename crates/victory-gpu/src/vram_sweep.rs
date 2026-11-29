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
//! reclaimed promptly. Below the threshold, textures idle for the base time
//! (`VICTORY_VRAM_IDLE_MS`, 30 s when unset) go; below a quarter of it, those
//! idle for `1000 ms` go, before `resource::room()` slams shut and parks new
//! textures in `TextureQueue::held`. The share of the budget in use plays no
//! part then: with `VICTORY_TEXTURE_ROOM_PERCENT=94` the texture queue fills
//! the card well past 75 %, and fixed 75 % / 85 % steps kept a 5 s / 1 s sweep
//! on all the time (~20k evictions and ~2 GB of re-uploads a minute, the
//! open world's ground flicker: briefs/openworld-black-20261129.md, fix 3).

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

/// Why [`sweep_decision`] chose its policy (logged on the sweep line).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum SweepReason {
    /// Neither switch: the legacy `5000 / 2500 / 1000 ms` schedule by use.
    Legacy = 0,
    /// `VICTORY_VRAM_IDLE_MS` alone: its time, shortened at 75 % / 85 % use.
    IdleByUse = 1,
    /// No DXGI numbers (or a zero budget): the base idle time.
    NoTelemetry = 2,
    /// Headroom at or above `VICTORY_SWEEP_FREE_MB`: unmapped textures only.
    Headroom = 3,
    /// Headroom under the line: textures idle for the base time.
    UnderLine = 4,
    /// Headroom under a quarter of the line: textures idle for `1000 ms`.
    NearlyFull = 5,
}

impl SweepReason {
    const ALL: [Self; 6] = [
        Self::Legacy,
        Self::IdleByUse,
        Self::NoTelemetry,
        Self::Headroom,
        Self::UnderLine,
        Self::NearlyFull,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy schedule by use",
            Self::IdleByUse => "idle ms by use",
            Self::NoTelemetry => "no memory numbers",
            Self::Headroom => "headroom over the line",
            Self::UnderLine => "headroom under the line",
            Self::NearlyFull => "headroom under a quarter of the line",
        }
    }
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

/// Pure sweep policy decision (the policy of [`sweep_decision`]), for tests.
#[cfg(test)]
pub(crate) fn sweep_policy(
    video_memory: Option<[u64; 4]>,
    room_percent: u64,
    reserved_bytes: u64,
    free_mb: u64,
    idle_ms_override: u64,
) -> SweepPolicy {
    sweep_decision(video_memory, room_percent, reserved_bytes, free_mb, idle_ms_override).0
}

/// [`sweep_policy`] and why. With `free_mb > 0` the headroom against that
/// line alone decides (the share of the budget in use does not): at or over
/// it, unmapped textures only; under it, the base idle time
/// (`idle_ms_override`, or [`DEFAULT_HEADROOM_IDLE_MS`]); under a quarter of
/// it, [`MIN_IDLE_MS`]. Without it, as before.
pub(crate) fn sweep_decision(
    video_memory: Option<[u64; 4]>,
    room_percent: u64,
    reserved_bytes: u64,
    free_mb: u64,
    idle_ms_override: u64,
) -> (SweepPolicy, SweepReason) {
    if free_mb == 0 && idle_ms_override == 0 {
        return (SweepPolicy::IdleMs(legacy_vram_idle_ms(video_memory)), SweepReason::Legacy);
    }
    if free_mb == 0 {
        let base = idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS);
        let moderate = (base / 2).clamp(MIN_IDLE_MS, 5_000).min(base);
        let Some([budget, used, ..]) = video_memory else {
            return (SweepPolicy::IdleMs(base), SweepReason::NoTelemetry);
        };
        if budget == 0 {
            return (SweepPolicy::IdleMs(base), SweepReason::NoTelemetry);
        }
        let used_pct = (u128::from(used) * 100) / u128::from(budget);
        let ms = if used_pct >= 85 {
            MIN_IDLE_MS
        } else if used_pct >= 75 {
            moderate
        } else {
            base
        };
        return (SweepPolicy::IdleMs(ms), SweepReason::IdleByUse);
    }

    let base = if idle_ms_override > 0 {
        idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS)
    } else {
        DEFAULT_HEADROOM_IDLE_MS
    };
    let free_target = free_mb.min(MAX_FREE_MB) << 20;
    let Some([budget, used, ..]) = video_memory else {
        return (SweepPolicy::IdleMs(base), SweepReason::NoTelemetry);
    };
    if budget == 0 {
        return (SweepPolicy::IdleMs(base), SweepReason::NoTelemetry);
    }
    let raw_free = budget.saturating_sub(used);
    let room_limit = (budget / 100).saturating_mul(room_percent.clamp(50, 97));
    let room_free = room_limit.saturating_sub(used.saturating_add(reserved_bytes));
    let effective_free = raw_free.min(room_free);

    if effective_free >= free_target {
        (SweepPolicy::UnmappedOnly, SweepReason::Headroom)
    } else if effective_free < free_target / 4 {
        (SweepPolicy::IdleMs(MIN_IDLE_MS), SweepReason::NearlyFull)
    } else {
        (SweepPolicy::IdleMs(base), SweepReason::UnderLine)
    }
}

/// Evaluates [`sweep_decision`] using the configured environment switches
/// and notes it for the sweep line ([`last_decision`], [`REASONS`]).
pub(crate) fn decide(
    video_memory: Option<[u64; 4]>,
    room_percent: u64,
    reserved_bytes: u64,
) -> SweepPolicy {
    let (policy, reason) = sweep_decision(
        video_memory,
        room_percent,
        reserved_bytes,
        sweep_free_mb(),
        vram_idle_ms_override(),
    );
    note_decision(policy, reason);
    policy
}

/// Sweeps by the reason [`decide`] gave, since the start (index: `SweepReason as usize`).
pub(crate) static REASONS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// The last decision: idle ms (0: unmapped only) in the low 56 bits, the
/// reason in the top 8 (`u64::MAX`: none yet).
static LAST: AtomicU64 = AtomicU64::new(u64::MAX);

fn note_decision(policy: SweepPolicy, reason: SweepReason) {
    let ms = match policy {
        SweepPolicy::UnmappedOnly => 0,
        SweepPolicy::IdleMs(ms) => ms.min((1 << 56) - 1),
    };
    REASONS[reason as usize].fetch_add(1, Ordering::Relaxed);
    LAST.store((u64::from(reason as u8) << 56) | ms, Ordering::Relaxed);
}

/// The last decision's idle time (`None`: unmapped only) and reason.
pub(crate) fn last_decision() -> Option<(Option<u64>, SweepReason)> {
    let v = LAST.load(Ordering::Relaxed);
    if v == u64::MAX {
        return None;
    }
    let reason = *SweepReason::ALL.get((v >> 56) as usize)?;
    let ms = v & ((1 << 56) - 1);
    Some(((ms > 0).then_some(ms), reason))
}

/// The sweep line's part on decisions: the last one, and the count by reason.
pub(crate) fn decision_summary() -> String {
    let last = match last_decision() {
        None => "none yet".to_owned(),
        Some((None, reason)) => format!("unmapped only ({})", reason.name()),
        Some((Some(ms), reason)) => format!("idle {ms} ms ({})", reason.name()),
    };
    let counts = SweepReason::ALL
        .iter()
        .filter_map(|&r| {
            let n = REASONS[r as usize].load(Ordering::Relaxed);
            (n > 0).then(|| format!("{} {n}", r.name()))
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("last decision: {last}; by reason: {}", if counts.is_empty() { "none" } else { &counts })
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
        // 7,400 MiB used -> ~884 MiB headroom (< 1,024) -> the base 30s idle.
        assert_eq!(
            sweep_decision(Some([budget, 7_400 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)
        );
        // 7,900 MiB used -> ~384 MiB headroom (< 1,024, >= 256) -> still the base
        // idle: no 5 s step (it kept the sweep on, briefs/openworld-black-20261129.md).
        assert_eq!(
            sweep_decision(Some([budget, 7_900 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)
        );
        // 8,100 MiB used -> ~184 MiB headroom (< 256) -> aggressive 1s idle before room() fails.
        assert_eq!(
            sweep_decision(Some([budget, 8_100 * MIB, 0, 0]), 90, reserved, free_mb, idle),
            (SweepPolicy::IdleMs(1_000), SweepReason::NearlyFull)
        );
        // 8,600 MiB used (86 % of the budget), room 94, no reservations: ~783 MiB of
        // headroom under the room line -> the base idle; the share in use no
        // longer forces 1 s.
        assert_eq!(
            sweep_decision(Some([budget, 8_600 * MIB, 0, 0]), 94, 0, free_mb, idle),
            (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)
        );
        // No DXGI telemetry -> safe fallback to base idle timeout (never disable eviction blindly).
        assert_eq!(
            sweep_decision(None, 90, reserved, free_mb, idle),
            (SweepPolicy::IdleMs(30_000), SweepReason::NoTelemetry)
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

    #[test]
    fn headroom_alone_decides_at_room_94() {
        // The play profile: 12 GiB card (~9,982 MiB budget), ROOM_PERCENT=94,
        // SWEEP_FREE_MB=1024, VRAM_IDLE_MS=30000. Before, 75 % use (7,487 MiB)
        // gave 5 s and 85 % (8,485 MiB) 1 s, whatever the headroom.
        let budget = 9_982 * MIB;
        let (room, free_mb, idle) = (94, 1024, 30_000);
        for (used, reserved, want) in [
            // 76 % in use, 1.9 GiB under the room line: nothing idle goes.
            (7_600, 0, (SweepPolicy::UnmappedOnly, SweepReason::Headroom)),
            // 80 % in use, 1.3 GiB headroom: still over the line.
            (8_000, 0, (SweepPolicy::UnmappedOnly, SweepReason::Headroom)),
            // 84 % in use, 0.9 GiB headroom: the profile's 30 s idle, not 5 s.
            (8_400, 0, (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)),
            // 88 % in use, ~580 MiB headroom: 30 s, not 1 s.
            (8_800, 0, (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)),
            // 92 % in use, ~180 MiB headroom: 1 s before room() refuses.
            (9_200, 0, (SweepPolicy::IdleMs(1_000), SweepReason::NearlyFull)),
            // Reservations count against the room line (~280 MiB left).
            (7_600, 1_500, (SweepPolicy::IdleMs(30_000), SweepReason::UnderLine)),
        ] {
            assert_eq!(
                sweep_decision(Some([budget, used * MIB, 0, 0]), room, reserved * MIB, free_mb, idle),
                want,
                "used {used} MiB, reserved {reserved} MiB"
            );
        }
        // The idle time is VRAM_IDLE_MS's own, long or short.
        assert_eq!(
            sweep_policy(Some([budget, 8_800 * MIB, 0, 0]), room, 0, free_mb, 120_000),
            SweepPolicy::IdleMs(120_000)
        );
        assert_eq!(
            sweep_policy(Some([budget, 8_800 * MIB, 0, 0]), room, 0, free_mb, 2_000),
            SweepPolicy::IdleMs(2_000)
        );
    }

    #[test]
    fn decisions_are_noted_for_the_sweep_line() {
        note_decision(SweepPolicy::IdleMs(30_000), SweepReason::UnderLine);
        assert_eq!(last_decision(), Some((Some(30_000), SweepReason::UnderLine)));
        assert!(decision_summary().starts_with("last decision: idle 30000 ms (headroom under the line)"));
        note_decision(SweepPolicy::UnmappedOnly, SweepReason::Headroom);
        assert_eq!(last_decision(), Some((None, SweepReason::Headroom)));
        let line = decision_summary();
        assert!(line.contains("headroom over the line"), "{line}");
        assert!(line.contains("by reason:"), "{line}");
    }
}
