//! Pure, OS-independent VRAM-headroom-aware texture sweep policy and telemetry
//! (`VICTORY_SWEEP_FREE_MB`, `VICTORY_VRAM_IDLE_MS`).
//!
//! Both switches default to `0` (off), preserving the legacy `host::vram_idle_ms`
//! schedule (`5000 / 2500 / 1000 ms`).
//!
//! With `VICTORY_SWEEP_FREE_MB=<MB>` enabled (any value above 0; the number
//! itself no longer matters), eviction follows the texture queue's demand:
//! filled textures idle for the base time (`VICTORY_VRAM_IDLE_MS`, 30 s when
//! unset; never 1 s) are let go only while the queue refuses slots for lack
//! of room, that is when its last pass refused or any refusal ("no room"
//! pass or held slot) happened since the last sweep. Otherwise only unmapped
//! (`source_gone`) placed textures are reclaimed.
//!
//! Why: deciding by headroom against a line did not work, because the texture
//! queue fills the card right up to `resource::room()`'s line
//! (`used + kept < budget * room_percent / 100`). With the 75 % / 85 % steps
//! (fix 3) and with headroom against `VICTORY_SWEEP_FREE_MB` (fix 4, 84 of 194
//! decisions at 1 s) the sweep evicted ~23k textures a minute either way
//! (briefs/openworld-black-20261129.md, "Fix 4 result").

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
    /// `VICTORY_SWEEP_FREE_MB`: the texture queue refuses slots, so textures
    /// idle for the base time go.
    QueueRefusing = 2,
    /// `VICTORY_SWEEP_FREE_MB`: the texture queue has room, so only unmapped
    /// textures go.
    QueueHasRoom = 3,
}

impl SweepReason {
    const ALL: [Self; 4] = [Self::Legacy, Self::IdleByUse, Self::QueueRefusing, Self::QueueHasRoom];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy schedule by use",
            Self::IdleByUse => "idle ms by use",
            Self::QueueRefusing => "queue refusing: idle sweep",
            Self::QueueHasRoom => "queue has room: unmapped only",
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
    free_mb: u64,
    idle_ms_override: u64,
    queue_refusing: bool,
) -> SweepPolicy {
    sweep_decision(video_memory, free_mb, idle_ms_override, queue_refusing).0
}

/// [`sweep_policy`] and why. With `free_mb > 0` the texture queue's demand
/// alone decides: while it refuses slots (`queue_refusing`), filled textures
/// idle for the base time (`idle_ms_override`, or
/// [`DEFAULT_HEADROOM_IDLE_MS`]) go; otherwise unmapped textures only. The
/// card's numbers play no part then. Without it, as before (the queue's
/// state is not looked at).
pub(crate) fn sweep_decision(
    video_memory: Option<[u64; 4]>,
    free_mb: u64,
    idle_ms_override: u64,
    queue_refusing: bool,
) -> (SweepPolicy, SweepReason) {
    if free_mb == 0 && idle_ms_override == 0 {
        return (SweepPolicy::IdleMs(legacy_vram_idle_ms(video_memory)), SweepReason::Legacy);
    }
    if free_mb == 0 {
        let base = idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS);
        let moderate = (base / 2).clamp(MIN_IDLE_MS, 5_000).min(base);
        let ms = match video_memory {
            Some([budget, used, ..]) if budget > 0 => {
                let used_pct = (u128::from(used) * 100) / u128::from(budget);
                if used_pct >= 85 {
                    MIN_IDLE_MS
                } else if used_pct >= 75 {
                    moderate
                } else {
                    base
                }
            }
            _ => base,
        };
        return (SweepPolicy::IdleMs(ms), SweepReason::IdleByUse);
    }
    if queue_refusing {
        let base = if idle_ms_override > 0 {
            idle_ms_override.clamp(MIN_IDLE_MS, MAX_IDLE_MS)
        } else {
            DEFAULT_HEADROOM_IDLE_MS
        };
        (SweepPolicy::IdleMs(base), SweepReason::QueueRefusing)
    } else {
        (SweepPolicy::UnmappedOnly, SweepReason::QueueHasRoom)
    }
}

/// Whether the texture queue refuses slots, from its counters
/// (`[no-room passes, refused slots]` since the start) and whether its last
/// pass refused: that pass, or any refusal since the counters were last seen
/// (`seen`, updated here).
pub(crate) fn refusing_since(seen: &mut [u64; 2], now: [u64; 2], last_pass_refused: bool) -> bool {
    let since = now[0] != seen[0] || now[1] != seen[1];
    *seen = now;
    last_pass_refused || since
}

/// [`refusing_since`] against the counters the last sweep saw.
pub(crate) fn queue_refusing(now: [u64; 2], last_pass_refused: bool) -> bool {
    static SEEN: std::sync::Mutex<[u64; 2]> = std::sync::Mutex::new([0, 0]);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    refusing_since(&mut seen, now, last_pass_refused)
}

/// Evaluates [`sweep_decision`] using the configured environment switches
/// and notes it for the sweep line ([`last_decision`], [`REASONS`]).
pub(crate) fn decide(video_memory: Option<[u64; 4]>, queue_refusing: bool) -> SweepPolicy {
    let (policy, reason) =
        sweep_decision(video_memory, sweep_free_mb(), vram_idle_ms_override(), queue_refusing);
    note_decision(policy, reason);
    policy
}

/// Sweeps by the reason [`decide`] gave, since the start (index: `SweepReason as usize`).
pub(crate) static REASONS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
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
/// - `[0]` sweeps that skipped idle-time eviction (unmapped only)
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
            // Unset: the queue's state is not looked at.
            for refusing in [false, true] {
                assert_eq!(
                    sweep_decision(vm, 0, 0, refusing),
                    (SweepPolicy::IdleMs(legacy_vram_idle_ms(vm)), SweepReason::Legacy)
                );
            }
        }
    }

    #[test]
    fn idle_override_without_free_mb_scales_under_pressure() {
        let budget = 10_000 * MIB;
        for refusing in [false, true] {
            assert_eq!(
                sweep_policy(Some([budget, 5_000 * MIB, 0, 0]), 0, 20_000, refusing),
                SweepPolicy::IdleMs(20_000)
            );
            assert_eq!(
                sweep_policy(Some([budget, 7_600 * MIB, 0, 0]), 0, 20_000, refusing),
                SweepPolicy::IdleMs(5_000)
            );
            assert_eq!(
                sweep_policy(Some([budget, 8_600 * MIB, 0, 0]), 0, 20_000, refusing),
                SweepPolicy::IdleMs(1_000)
            );
            assert_eq!(sweep_policy(None, 0, 20_000, refusing), SweepPolicy::IdleMs(20_000));
        }
    }

    #[test]
    fn with_free_mb_the_queue_alone_decides() {
        // The play profile: 12 GiB card (~9,982 MiB budget), SWEEP_FREE_MB=1024,
        // VRAM_IDLE_MS=30000. The card's numbers play no part, whatever its use
        // (fix 4: 1 s for 84 of 194 decisions with the queue at its line).
        let budget = 9_982 * MIB;
        for vm in [
            None,
            Some([0, 0, 0, 0]),
            Some([budget, 6_500 * MIB, 0, 0]),
            Some([budget, 8_600 * MIB, 0, 0]),
            Some([budget, 9_300 * MIB, 0, 0]),
            Some([budget, 10_400 * MIB, 0, 0]),
        ] {
            assert_eq!(
                sweep_decision(vm, 1024, 30_000, false),
                (SweepPolicy::UnmappedOnly, SweepReason::QueueHasRoom)
            );
            assert_eq!(
                sweep_decision(vm, 1024, 30_000, true),
                (SweepPolicy::IdleMs(30_000), SweepReason::QueueRefusing)
            );
            // Never 1 s: the base time, VRAM_IDLE_MS's own or 30 s.
            assert_eq!(sweep_policy(vm, 1024, 0, true), SweepPolicy::IdleMs(DEFAULT_HEADROOM_IDLE_MS));
            assert_eq!(sweep_policy(vm, 1024, 120_000, true), SweepPolicy::IdleMs(120_000));
            assert_eq!(sweep_policy(vm, 1024, 2_000, true), SweepPolicy::IdleMs(2_000));
        }
    }

    #[test]
    fn refusing_follows_the_last_pass_and_refusals_since_the_last_sweep() {
        let mut seen = [0u64; 2];
        // Nothing refused yet, the last pass had room.
        assert!(!refusing_since(&mut seen, [0, 0], false));
        // The last pass began without room (a no-room pass counted).
        assert!(refusing_since(&mut seen, [1, 0], true));
        // A second sweep before the next pass: still that pass's state.
        assert!(refusing_since(&mut seen, [1, 0], true));
        // The next pass had room and refused nothing: idle eviction stops.
        assert!(!refusing_since(&mut seen, [1, 0], false));
        // A pass that refused slots mid-way and a pass after it with room,
        // both since the last sweep: the refusal still counts once.
        assert!(refusing_since(&mut seen, [1, 40], false));
        assert!(!refusing_since(&mut seen, [1, 40], false));
        // A no-room pass since the last sweep counts even if the last pass had room.
        assert!(refusing_since(&mut seen, [2, 40], false));
        assert_eq!(seen, [2, 40]);
    }

    #[test]
    fn decisions_are_noted_for_the_sweep_line() {
        note_decision(SweepPolicy::IdleMs(30_000), SweepReason::QueueRefusing);
        assert_eq!(last_decision(), Some((Some(30_000), SweepReason::QueueRefusing)));
        assert!(decision_summary().starts_with("last decision: idle 30000 ms (queue refusing: idle sweep)"));
        note_decision(SweepPolicy::UnmappedOnly, SweepReason::QueueHasRoom);
        assert_eq!(last_decision(), Some((None, SweepReason::QueueHasRoom)));
        let line = decision_summary();
        assert!(line.contains("queue has room: unmapped only"), "{line}");
        assert!(line.contains("by reason:"), "{line}");
    }
}
