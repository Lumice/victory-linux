//! Cold-start pipeline wait policy, static pipeline write classification, and
//! per-class wait/drop telemetry (`VICTORY_PIPELINE_WAIT_COMPUTE=<ms>`).
//!
//! Under `VICTORY_PIPELINE_WAIT_MS=0` with a cold pipeline cache, the title
//! binds hundreds of new pipelines on its first 3D frames and pushes them into
//! one FIFO worker queue. Dropping plain graphics draws only loses one frame,
//! but dropping compute dispatches (skinning, facial deformers, irradiance
//! cache, screen probes, sky/LUT bakes, sim-buffer init) or UAV-writing /
//! decoration-bake graphics draws skips one-time or rarely repeated GPU state
//! updates whose damage persists for the rest of the run.
//!
//! When `VICTORY_PIPELINE_WAIT_COMPUTE=<ms>` is set (default off), compute
//! pipelines, statically classified UAV-writing graphics pipelines (reusing
//! `segment_hazard::classify_gfx10_writes` + `UsedResource` UAV declarations
//! from `c89b2a6e`), and known one-shot decoration-bake pixel pipelines are:
//! 1. Promoted to the `URGENT` queue tier ahead of plain graphics (`REQUESTED`)
//!    and background prewarm (`EARLY`).
//! 2. Waited on with a bounded per-pipeline timeout (`<ms>`, honoring
//!    `VICTORY_PIPELINE_WAIT_ONCE` so a genuinely hung compile only stalls
//!    once) instead of being dropped.
//!
//! Plain graphics pipelines keep `REQUESTED` priority and follow
//! `VICTORY_PIPELINE_WAIT_MS` (0 in our profiles), so they may still drop for
//! one frame.
//!
//! Kept OS-independent so all policy, classification, and telemetry logic runs
//! in native host unit tests.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::segment_hazard::{WriteFlags, classify_gfx10_writes};

/// The pixel shaders of the title's one-shot decoration/skin bake passes
/// (`PS_BakeDecorations_*` and `PS_DecorationBlend_*`), by the first 16 hex
/// digits of their BLAKE3 container hash. They write persistent 2048x2048
/// render targets rather than UAVs, so static GFX10 UAV classification sees
/// `WriteFlags::NONE`, yet dropping them on cold start leaves character
/// skin/shirt decorations permanently unbaked.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
];

/// Pipeline class governing cold-start wait/priority policy and telemetry.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipelineClass {
    /// Compute shader pipeline (direct or indirect `Dispatch`).
    Compute = 0,
    /// Graphics/mesh pipeline whose shaders statically write UAV/global memory
    /// (per `classify_gfx10_writes`, explicit `ResourceType::Uav`,
    /// `ResourceType::Other`, or missing/undecodable native code).
    GraphicsWrite = 1,
    /// Graphics/mesh pipeline using one of [`BAKE_PIXEL_SHADERS`].
    GraphicsBake = 2,
    /// Plain graphics/mesh pipeline (render targets / depth only, no UAV
    /// writes): dropping only loses one frame.
    GraphicsPlain = 3,
}

impl PipelineClass {
    pub(crate) const COUNT: usize = 4;

    pub(crate) const fn label(self) -> &'static str {
        match self {
            PipelineClass::Compute => "compute",
            PipelineClass::GraphicsWrite => "gfx_write",
            PipelineClass::GraphicsBake => "gfx_bake",
            PipelineClass::GraphicsPlain => "gfx_plain",
        }
    }

    /// Whether this class writes persistent GPU state that should be waited on
    /// and priority-bumped when `VICTORY_PIPELINE_WAIT_COMPUTE` is enabled.
    pub(crate) const fn is_critical(self) -> bool {
        matches!(
            self,
            PipelineClass::Compute | PipelineClass::GraphicsWrite | PipelineClass::GraphicsBake
        )
    }
}

/// Statically inspects one console shader container's native GFX10 programs
/// and `UsedResource` table for memory/UAV writes, without running DXIL
/// translation or compiling a host pipeline.
///
/// Mirrors the static classification in `c89b2a6e` (`pipeline::translate` +
/// `segment_hazard::classify_stage_writes`):
/// - GFX10 buffer/SMEM/flat/global stores and atomics (excluding scratch) or
///   GDS/append/consume/GWS ops -> `BUFFER_STORE`
/// - GFX10 `Mimg` image stores and atomics -> `IMAGE_STORE`
/// - Explicit `UsedResource` `ResourceType::Uav` (8 dwords -> `IMAGE_STORE`,
///   else `BUFFER_STORE`)
/// - `ResourceType::Other(_)`, indirect jumps (`s_setpc_b64`/`s_swappc_b64`),
///   unknown opcodes, decode errors, or absent native programs -> `UNKNOWN`
/// - Read-only bindless graphics shaders (`ResourceHeap` with zero decoded
///   writes and no declared UAVs) -> `WriteFlags::NONE`.
pub(crate) fn classify_shader_container_writes(container: &[u8]) -> WriteFlags {
    use victory_shader::{Container, FourCC, ResourceType, native_programs};
    let Ok(parsed) = Container::parse(container) else {
        return WriteFlags::UNKNOWN;
    };
    let Some(part) = parsed.part(FourCC::DXIL) else {
        return WriteFlags::UNKNOWN;
    };
    let Ok(programs) = native_programs(part.data) else {
        return WriteFlags::UNKNOWN;
    };
    if programs.is_empty() {
        return WriteFlags::UNKNOWN;
    }
    let mut flags = WriteFlags::NONE;
    for p in &programs {
        flags |= classify_gfx10_writes(&p.code);
        for u in &p.used {
            match u.kind {
                ResourceType::Uav => {
                    if u.dwords == 8 {
                        flags |= WriteFlags::IMAGE_STORE;
                    } else {
                        flags |= WriteFlags::BUFFER_STORE;
                    }
                }
                ResourceType::Other(_) => flags |= WriteFlags::UNKNOWN,
                _ => {}
            }
        }
    }
    flags
}

/// Classifies a pipeline from `(stage_name, shader_hash_16hex, static_writes)`
/// tuples into a [`PipelineClass`].
pub(crate) fn classify_pipeline_stages(stages: &[(&str, &str, WriteFlags)]) -> PipelineClass {
    if stages.iter().any(|&(stage, _, _)| stage == "compute") {
        return PipelineClass::Compute;
    }
    if stages.iter().any(|&(_, _, writes)| !writes.is_empty()) {
        return PipelineClass::GraphicsWrite;
    }
    if stages
        .iter()
        .any(|&(stage, hash, _)| stage == "pixel" && BAKE_PIXEL_SHADERS.contains(&hash))
    {
        return PipelineClass::GraphicsBake;
    }
    PipelineClass::GraphicsPlain
}

/// Parses `VICTORY_PIPELINE_WAIT_COMPUTE=<ms>` (milliseconds per critical
/// pipeline). Unset, empty, `"0"`, or invalid values disable the policy
/// (default off).
pub(crate) fn parse_compute_wait_ms(value: Option<&str>) -> Option<u64> {
    let raw = value?.trim();
    if raw.is_empty() || raw == "0" {
        return None;
    }
    match raw.parse::<u64>() {
        Ok(0) => None,
        Ok(ms) => Some(ms),
        Err(_) => {
            #[cfg(windows)]
            tracing::warn!(
                value = raw,
                "VICTORY_PIPELINE_WAIT_COMPUTE expects a non-negative integer (ms); disabled"
            );
            None
        }
    }
}

/// Configured bounded per-pipeline wait for critical pipelines
/// (`VICTORY_PIPELINE_WAIT_COMPUTE=<ms>`, default `None` = off).
pub(crate) fn compute_wait_budget() -> Option<Duration> {
    static BUDGET: OnceLock<Option<Duration>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let parsed =
            parse_compute_wait_ms(std::env::var("VICTORY_PIPELINE_WAIT_COMPUTE").ok().as_deref());
        #[cfg(windows)]
        if let Some(ms) = parsed {
            tracing::info!(
                millis = ms,
                "cold-start compute/UAV-write pipeline wait active (VICTORY_PIPELINE_WAIT_COMPUTE)"
            );
        }
        parsed.map(Duration::from_millis)
    })
}

/// Exact queueing and wait action chosen for one still-making pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WaitPlan {
    /// Promote this pipeline to the `URGENT` make-queue tier ahead of
    /// `REQUESTED` plain graphics and `EARLY` prewarm.
    pub(crate) priority_bump: bool,
    /// When `Some(d)`, wait up to `d` for this pipeline (per-pipeline bound,
    /// independent of the shared per-frame `VICTORY_PIPELINE_WAIT_MS` budget).
    /// When `None`, fall back to the standard `VICTORY_PIPELINE_WAIT_MS` path.
    pub(crate) per_pipeline_wait: Option<Duration>,
}

/// Pure policy decision for a pipeline of `class` under `compute_wait`.
pub(crate) fn decide_wait_plan(class: PipelineClass, compute_wait: Option<Duration>) -> WaitPlan {
    match compute_wait {
        Some(budget) if !budget.is_zero() && class.is_critical() => WaitPlan {
            priority_bump: true,
            per_pipeline_wait: Some(budget),
        },
        _ => WaitPlan {
            priority_bump: false,
            per_pipeline_wait: None,
        },
    }
}

/// Remaining wait allowance for one critical pipeline given its cumulative
/// `waited_us` so far and whether `VICTORY_PIPELINE_WAIT_ONCE` is active.
pub(crate) fn remaining_per_pipeline_wait(
    budget: Duration,
    waited_us: u64,
    wait_once: bool,
) -> Duration {
    if wait_once {
        budget.saturating_sub(Duration::from_micros(waited_us))
    } else {
        budget
    }
}

/// Result of waiting for a still-making pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    /// Worker published a usable `HostPipeline` before timeout.
    Hit,
    /// Worker finished but resolved `None` (untranslatable/refused/denied).
    ResolvedNone,
    /// Wait budget expired while the pipeline was still being made.
    TimedOut,
}

/// Snapshot of per-class pipeline wait and drop counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WaitStatsSnapshot {
    pub(crate) waits: [u64; PipelineClass::COUNT],
    pub(crate) wait_hits: [u64; PipelineClass::COUNT],
    pub(crate) wait_failed: [u64; PipelineClass::COUNT],
    pub(crate) wait_timeouts: [u64; PipelineClass::COUNT],
    pub(crate) wait_us: [u64; PipelineClass::COUNT],
    pub(crate) drops_making: [u64; PipelineClass::COUNT],
    pub(crate) drops_other: [u64; PipelineClass::COUNT],
    pub(crate) priority_bumps: u64,
}

impl WaitStatsSnapshot {
    pub(crate) fn total_waits(&self) -> u64 {
        self.waits.iter().sum()
    }

    pub(crate) fn total_wait_hits(&self) -> u64 {
        self.wait_hits.iter().sum()
    }

    pub(crate) fn total_wait_timeouts(&self) -> u64 {
        self.wait_timeouts.iter().sum()
    }

    pub(crate) fn total_wait_us(&self) -> u64 {
        self.wait_us.iter().sum()
    }

    pub(crate) fn total_drops_making(&self) -> u64 {
        self.drops_making.iter().sum()
    }

    /// True if any wait, making-drop, or priority bump occurred in this window.
    pub(crate) fn any_cold_activity(&self) -> bool {
        self.total_waits() > 0
            || self.total_wait_us() > 0
            || self.total_drops_making() > 0
            || self.priority_bumps > 0
    }
}

struct AtomicWaitCounters {
    waits: [AtomicU64; PipelineClass::COUNT],
    wait_hits: [AtomicU64; PipelineClass::COUNT],
    wait_failed: [AtomicU64; PipelineClass::COUNT],
    wait_timeouts: [AtomicU64; PipelineClass::COUNT],
    wait_us: [AtomicU64; PipelineClass::COUNT],
    drops_making: [AtomicU64; PipelineClass::COUNT],
    drops_other: [AtomicU64; PipelineClass::COUNT],
    priority_bumps: AtomicU64,
}

impl AtomicWaitCounters {
    const fn new() -> Self {
        Self {
            waits: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            wait_hits: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            wait_failed: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            wait_timeouts: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            wait_us: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            drops_making: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            drops_other: [const { AtomicU64::new(0) }; PipelineClass::COUNT],
            priority_bumps: AtomicU64::new(0),
        }
    }

    fn record_wait(&self, class: PipelineClass, waited_us: u64, outcome: WaitOutcome) {
        let i = class as usize;
        self.waits[i].fetch_add(1, Ordering::Relaxed);
        self.wait_us[i].fetch_add(waited_us, Ordering::Relaxed);
        match outcome {
            WaitOutcome::Hit => {
                self.wait_hits[i].fetch_add(1, Ordering::Relaxed);
            }
            WaitOutcome::ResolvedNone => {
                self.wait_failed[i].fetch_add(1, Ordering::Relaxed);
            }
            WaitOutcome::TimedOut => {
                self.wait_timeouts[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn record_drop(&self, class: PipelineClass, being_made: bool) {
        let i = class as usize;
        if being_made {
            self.drops_making[i].fetch_add(1, Ordering::Relaxed);
        } else {
            self.drops_other[i].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_priority_bump(&self) {
        self.priority_bumps.fetch_add(1, Ordering::Relaxed);
    }

    fn swap_zero(&self) -> WaitStatsSnapshot {
        WaitStatsSnapshot {
            waits: std::array::from_fn(|i| self.waits[i].swap(0, Ordering::Relaxed)),
            wait_hits: std::array::from_fn(|i| self.wait_hits[i].swap(0, Ordering::Relaxed)),
            wait_failed: std::array::from_fn(|i| self.wait_failed[i].swap(0, Ordering::Relaxed)),
            wait_timeouts: std::array::from_fn(|i| self.wait_timeouts[i].swap(0, Ordering::Relaxed)),
            wait_us: std::array::from_fn(|i| self.wait_us[i].swap(0, Ordering::Relaxed)),
            drops_making: std::array::from_fn(|i| self.drops_making[i].swap(0, Ordering::Relaxed)),
            drops_other: std::array::from_fn(|i| self.drops_other[i].swap(0, Ordering::Relaxed)),
            priority_bumps: self.priority_bumps.swap(0, Ordering::Relaxed),
        }
    }

    fn load(&self) -> WaitStatsSnapshot {
        WaitStatsSnapshot {
            waits: std::array::from_fn(|i| self.waits[i].load(Ordering::Relaxed)),
            wait_hits: std::array::from_fn(|i| self.wait_hits[i].load(Ordering::Relaxed)),
            wait_failed: std::array::from_fn(|i| self.wait_failed[i].load(Ordering::Relaxed)),
            wait_timeouts: std::array::from_fn(|i| self.wait_timeouts[i].load(Ordering::Relaxed)),
            wait_us: std::array::from_fn(|i| self.wait_us[i].load(Ordering::Relaxed)),
            drops_making: std::array::from_fn(|i| self.drops_making[i].load(Ordering::Relaxed)),
            drops_other: std::array::from_fn(|i| self.drops_other[i].load(Ordering::Relaxed)),
            priority_bumps: self.priority_bumps.load(Ordering::Relaxed),
        }
    }
}

static INTERVAL_STATS: AtomicWaitCounters = AtomicWaitCounters::new();
static TOTAL_STATS: AtomicWaitCounters = AtomicWaitCounters::new();

pub(crate) fn record_wait(class: PipelineClass, waited_us: u64, outcome: WaitOutcome) {
    INTERVAL_STATS.record_wait(class, waited_us, outcome);
    TOTAL_STATS.record_wait(class, waited_us, outcome);
}

pub(crate) fn record_drop(class: PipelineClass, being_made: bool) {
    INTERVAL_STATS.record_drop(class, being_made);
    TOTAL_STATS.record_drop(class, being_made);
}

pub(crate) fn record_priority_bump() {
    INTERVAL_STATS.record_priority_bump();
    TOTAL_STATS.record_priority_bump();
}

pub(crate) fn take_interval() -> WaitStatsSnapshot {
    INTERVAL_STATS.swap_zero()
}

pub(crate) fn totals() -> WaitStatsSnapshot {
    TOTAL_STATS.load()
}

fn policy_tag(policy_ms: Option<u64>) -> String {
    match policy_ms {
        Some(ms) => format!("VICTORY_PIPELINE_WAIT_COMPUTE={ms} ms"),
        None => "VICTORY_PIPELINE_WAIT_COMPUTE=off".to_owned(),
    }
}

/// Formats the per-frame wait/drop summary by class for one host frame
/// reporting interval. Returns `None` when the interval had zero waits,
/// zero `being_made` drops, and zero priority bumps (quiet warm gameplay).
pub(crate) fn format_interval_line(
    interval: &WaitStatsSnapshot,
    totals: &WaitStatsSnapshot,
    frames: f64,
    policy_ms: Option<u64>,
) -> Option<String> {
    if !interval.any_cold_activity() {
        return None;
    }
    let f = frames.max(1.0);
    let c = PipelineClass::Compute as usize;
    let gw = PipelineClass::GraphicsWrite as usize;
    let gb = PipelineClass::GraphicsBake as usize;
    let gp = PipelineClass::GraphicsPlain as usize;
    Some(format!(
        "pipeline waits/drops per frame ({}): waited {:.1}/f ({:.1} ms/f: compute {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_write {:.1} [{:.1} ok, {:.1} to, {:.1} ms], gfx_bake {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_plain {:.1} [{:.1} ms]); dropped being_made {:.1}/f (compute {:.1}, gfx_write {:.1}, gfx_bake {:.1}, gfx_plain {:.1}); \
         dropped other {:.1}/f (compute {:.1}, gfx_write {:.1}, gfx_bake {:.1}, gfx_plain {:.1}); \
         bumps {}; totals since start: waited {} ({} ok, {} to, {:.1} ms), dropped_making compute={} gfx_write={} gfx_bake={} gfx_plain={} bumps={}",
        policy_tag(policy_ms),
        interval.total_waits() as f64 / f,
        interval.total_wait_us() as f64 / 1000.0 / f,
        interval.waits[c] as f64 / f,
        interval.wait_hits[c] as f64 / f,
        interval.wait_timeouts[c] as f64 / f,
        interval.wait_us[c] as f64 / 1000.0 / f,
        interval.waits[gw] as f64 / f,
        interval.wait_hits[gw] as f64 / f,
        interval.wait_timeouts[gw] as f64 / f,
        interval.wait_us[gw] as f64 / 1000.0 / f,
        interval.waits[gb] as f64 / f,
        interval.wait_hits[gb] as f64 / f,
        interval.wait_timeouts[gb] as f64 / f,
        interval.wait_us[gb] as f64 / 1000.0 / f,
        interval.waits[gp] as f64 / f,
        interval.wait_us[gp] as f64 / 1000.0 / f,
        interval.total_drops_making() as f64 / f,
        interval.drops_making[c] as f64 / f,
        interval.drops_making[gw] as f64 / f,
        interval.drops_making[gb] as f64 / f,
        interval.drops_making[gp] as f64 / f,
        interval.drops_other.iter().sum::<u64>() as f64 / f,
        interval.drops_other[c] as f64 / f,
        interval.drops_other[gw] as f64 / f,
        interval.drops_other[gb] as f64 / f,
        interval.drops_other[gp] as f64 / f,
        interval.priority_bumps,
        totals.total_waits(),
        totals.total_wait_hits(),
        totals.total_wait_timeouts(),
        totals.total_wait_us() as f64 / 1000.0,
        totals.drops_making[c],
        totals.drops_making[gw],
        totals.drops_making[gb],
        totals.drops_making[gp],
        totals.priority_bumps,
    ))
}

/// Formats cumulative wait/drop totals by class (logged when the worker queue
/// drains after a batch).
pub(crate) fn format_totals_line(totals: &WaitStatsSnapshot, policy_ms: Option<u64>) -> String {
    let c = PipelineClass::Compute as usize;
    let gw = PipelineClass::GraphicsWrite as usize;
    let gb = PipelineClass::GraphicsBake as usize;
    let gp = PipelineClass::GraphicsPlain as usize;
    format!(
        "pipeline wait/drop totals ({}): waited {} ({} ok, {} fail, {} timeout, {:.1} ms total: \
         compute {} [{:.1} ms], gfx_write {} [{:.1} ms], gfx_bake {} [{:.1} ms], gfx_plain {} [{:.1} ms]); \
         dropped being_made {} (compute={}, gfx_write={}, gfx_bake={}, gfx_plain={}); priority_bumps={}",
        policy_tag(policy_ms),
        totals.total_waits(),
        totals.total_wait_hits(),
        totals.wait_failed.iter().sum::<u64>(),
        totals.total_wait_timeouts(),
        totals.total_wait_us() as f64 / 1000.0,
        totals.waits[c],
        totals.wait_us[c] as f64 / 1000.0,
        totals.waits[gw],
        totals.wait_us[gw] as f64 / 1000.0,
        totals.waits[gb],
        totals.wait_us[gb] as f64 / 1000.0,
        totals.waits[gp],
        totals.wait_us[gp] as f64 / 1000.0,
        totals.total_drops_making(),
        totals.drops_making[c],
        totals.drops_making[gw],
        totals.drops_making[gb],
        totals.drops_making[gp],
        totals.priority_bumps,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_compute_wait_ms_handles_off_valid_and_invalid() {
        assert_eq!(parse_compute_wait_ms(None), None);
        assert_eq!(parse_compute_wait_ms(Some("")), None);
        assert_eq!(parse_compute_wait_ms(Some("   ")), None);
        assert_eq!(parse_compute_wait_ms(Some("0")), None);
        assert_eq!(parse_compute_wait_ms(Some(" 0 ")), None);
        assert_eq!(parse_compute_wait_ms(Some("-10")), None);
        assert_eq!(parse_compute_wait_ms(Some("abc")), None);
        assert_eq!(parse_compute_wait_ms(Some("1")), Some(1));
        assert_eq!(parse_compute_wait_ms(Some(" 30000 ")), Some(30_000));
    }

    #[test]
    fn decide_wait_plan_is_default_off_and_targets_critical_classes_only() {
        for class in [
            PipelineClass::Compute,
            PipelineClass::GraphicsWrite,
            PipelineClass::GraphicsBake,
            PipelineClass::GraphicsPlain,
        ] {
            assert_eq!(
                decide_wait_plan(class, None),
                WaitPlan {
                    priority_bump: false,
                    per_pipeline_wait: None,
                },
                "default off must never bump or override wait for {class:?}"
            );
            assert_eq!(
                decide_wait_plan(class, Some(Duration::ZERO)),
                WaitPlan {
                    priority_bump: false,
                    per_pipeline_wait: None,
                },
                "zero budget must behave as off for {class:?}"
            );
        }

        let budget = Duration::from_millis(30_000);
        for class in [
            PipelineClass::Compute,
            PipelineClass::GraphicsWrite,
            PipelineClass::GraphicsBake,
        ] {
            assert_eq!(
                decide_wait_plan(class, Some(budget)),
                WaitPlan {
                    priority_bump: true,
                    per_pipeline_wait: Some(budget),
                },
                "critical class {class:?} must priority-bump and wait bounded"
            );
        }
        assert_eq!(
            decide_wait_plan(PipelineClass::GraphicsPlain, Some(budget)),
            WaitPlan {
                priority_bump: false,
                per_pipeline_wait: None,
            },
            "plain graphics must stay non-urgent and follow VICTORY_PIPELINE_WAIT_MS"
        );
    }

    #[test]
    fn remaining_per_pipeline_wait_honors_wait_once_and_saturates() {
        let budget = Duration::from_millis(15_000);
        assert_eq!(
            remaining_per_pipeline_wait(budget, 0, true),
            Duration::from_millis(15_000)
        );
        assert_eq!(
            remaining_per_pipeline_wait(budget, 4_500_000, true),
            Duration::from_millis(10_500)
        );
        assert_eq!(
            remaining_per_pipeline_wait(budget, 15_000_000, true),
            Duration::ZERO
        );
        assert_eq!(
            remaining_per_pipeline_wait(budget, 99_000_000, true),
            Duration::ZERO
        );
        assert_eq!(
            remaining_per_pipeline_wait(budget, 99_000_000, false),
            budget
        );
    }

    #[test]
    fn classify_pipeline_stages_separates_compute_write_bake_and_plain() {
        assert_eq!(
            classify_pipeline_stages(&[("compute", "3a79195f06d3ed85", WriteFlags::NONE)]),
            PipelineClass::Compute
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("vertex", "0000000000000001", WriteFlags::NONE),
                ("pixel", "0000000000000002", WriteFlags::IMAGE_STORE),
            ]),
            PipelineClass::GraphicsWrite
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("mesh", "0000000000000003", WriteFlags::BUFFER_STORE),
                ("pixel", "0000000000000004", WriteFlags::NONE),
            ]),
            PipelineClass::GraphicsWrite
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("vertex", "0000000000000005", WriteFlags::UNKNOWN),
                ("pixel", "0000000000000006", WriteFlags::NONE),
            ]),
            PipelineClass::GraphicsWrite
        );
        for bake_hash in BAKE_PIXEL_SHADERS {
            assert_eq!(
                classify_pipeline_stages(&[
                    ("vertex", "089d6271be6650ef", WriteFlags::NONE),
                    ("pixel", bake_hash, WriteFlags::NONE),
                ]),
                PipelineClass::GraphicsBake,
                "decoration bake pixel shader {bake_hash} must classify as GraphicsBake"
            );
        }
        assert_eq!(
            classify_pipeline_stages(&[
                ("mesh", "ba8d52f4ea1a1bac", WriteFlags::NONE),
                ("pixel", "b37565055f2f7d3b", WriteFlags::NONE),
            ]),
            PipelineClass::GraphicsPlain
        );
        assert_eq!(classify_pipeline_stages(&[]), PipelineClass::GraphicsPlain);
    }

    #[test]
    fn classify_shader_container_writes_is_conservative_on_invalid_containers() {
        assert_eq!(classify_shader_container_writes(&[]), WriteFlags::UNKNOWN);
        assert_eq!(
            classify_shader_container_writes(b"not-a-dxbc-container"),
            WriteFlags::UNKNOWN
        );
    }

    #[test]
    fn telemetry_tracks_per_class_waits_drops_and_stays_silent_when_quiet() {
        let counters = AtomicWaitCounters::new();
        let empty = counters.swap_zero();
        assert!(!empty.any_cold_activity());
        assert_eq!(format_interval_line(&empty, &empty, 10.0, Some(30_000)), None);

        // Other drops alone (e.g. denied raytracing shaders during warm gameplay)
        // must not spam cold-start wait lines.
        counters.record_drop(PipelineClass::Compute, false);
        let denied_only = counters.swap_zero();
        assert!(!denied_only.any_cold_activity());
        assert_eq!(
            format_interval_line(&denied_only, &denied_only, 10.0, Some(30_000)),
            None
        );

        counters.record_priority_bump();
        counters.record_priority_bump();
        counters.record_wait(PipelineClass::Compute, 42_500, WaitOutcome::Hit);
        counters.record_wait(PipelineClass::GraphicsWrite, 12_000, WaitOutcome::TimedOut);
        counters.record_wait(PipelineClass::GraphicsBake, 8_500, WaitOutcome::Hit);
        counters.record_drop(PipelineClass::GraphicsWrite, true);
        counters.record_drop(PipelineClass::GraphicsPlain, true);
        counters.record_drop(PipelineClass::GraphicsPlain, true);

        let snap = counters.swap_zero();
        assert!(snap.any_cold_activity());
        assert_eq!(snap.total_waits(), 3);
        assert_eq!(snap.total_wait_hits(), 2);
        assert_eq!(snap.total_wait_timeouts(), 1);
        assert_eq!(snap.total_wait_us(), 63_000);
        assert_eq!(snap.total_drops_making(), 3);
        assert_eq!(snap.priority_bumps, 2);

        let line = format_interval_line(&snap, &snap, 2.0, Some(30_000))
            .expect("active interval must format a log line");
        assert!(line.contains("VICTORY_PIPELINE_WAIT_COMPUTE=30000 ms"));
        assert!(line.contains("waited 1.5/f (31.5 ms/f:"));
        assert!(line.contains("compute 0.5 [0.5 ok, 0.0 to, 21.2 ms]"));
        assert!(line.contains("gfx_write 0.5 [0.0 ok, 0.5 to, 6.0 ms]"));
        assert!(line.contains("gfx_bake 0.5 [0.5 ok, 0.0 to, 4.2 ms]"));
        assert!(line.contains("dropped being_made 1.5/f (compute 0.0, gfx_write 0.5, gfx_bake 0.0, gfx_plain 1.0)"));
        assert!(line.contains("bumps 2;"));

        let totals_line = format_totals_line(&snap, None);
        assert!(totals_line.contains("VICTORY_PIPELINE_WAIT_COMPUTE=off"));
        assert!(totals_line.contains("waited 3 (2 ok, 0 fail, 1 timeout, 63.0 ms total:"));
        assert!(totals_line.contains("dropped being_made 3 (compute=0, gfx_write=1, gfx_bake=0, gfx_plain=2)"));
    }
}
