//! Cold-start pipeline wait policy, static + render-target bake classification,
//! per-frame critical wait capping, and wait/drop telemetry.
//!
//! Under `VICTORY_PIPELINE_WAIT_MS=0` with a cold pipeline cache, the title
//! binds hundreds of new pipelines on its first 3D frames. Dropping plain
//! per-frame graphics draws only loses one frame, but dropping compute
//! dispatches (skinning, facial deformers, irradiance cache, screen probes,
//! sky/LUT bakes, sim-buffer init), UAV-writing graphics draws, or one-shot
//! offscreen render-target bakes (BRDF/area-light/iridescence/phase LUTs,
//! character decoration/skin atlases) causes damage that persists for the rest
//! of the run.
//!
//! Switches (all default off):
//! - `VICTORY_PIPELINE_WAIT_COMPUTE=<ms>`: per-pipeline bounded wait and
//!   `URGENT` promotion for critical pipelines (compute, UAV-writing graphics,
//!   offscreen/first-write render-target bakes, and fallback bake allow-list).
//! - `VICTORY_PIPELINE_WAIT_FRAME_MS=<ms>`: wall-clock cap on critical waits
//!   per title frame so cold bursts cannot trip `VICTORY_STALL_DUMP_SECS`;
//!   offscreen/first-write/fallback bake rules keep a small guaranteed reserve
//!   ([`BAKE_RESERVE_MS`]) so ~10-20 ms LUT/atlas bakes are never dropped by a
//!   heavy compute burst.
//! - `VICTORY_PIPELINE_EARLY_COMPUTE=<0|1|N>`: on a cold cache
//!   (`early-pipelines.txt` < 64 keys), speculatively precompile created
//!   compute pipelines in a lowest-priority `SPECULATIVE` tier during loading
//!   until 3 world frames (`>= 500` draws) have presented.
//! - `VICTORY_PIPELINE_URGENT_WORKERS=<0|1|auto|N>`: temporarily raise worker
//!   count while `URGENT` pipelines are queued or waited on, then retire back
//!   to [`normal_worker_count`].
//!
//! Kept OS-independent so all policy, classification, capping, and telemetry
//! logic runs in native host unit tests.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::segment_hazard::{WriteFlags, classify_gfx10_writes};

/// Fallback pixel-shader allow-list for one-shot decoration/skin bake passes
/// (`PS_BakeDecorations_*` and `PS_DecorationBlend_*`), by the first 16 hex
/// digits of their BLAKE3 container hash.
///
/// The primary cold-start bake detector is the general render-target rules
/// ([`WaitRule::TargetOffscreen`] and [`WaitRule::TargetFirstWrite`]); this
/// list remains only as a fallback for passes without a colour render target
/// (for example `PS_BakeDecorations_0000`'s depth-only pre-pass, `nRT=0,
/// DSV=20`).
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
];

/// Default cap for `VICTORY_PIPELINE_EARLY_COMPUTE=1` (max cold compute
/// pipelines speculatively queued at create time).
pub(crate) const DEFAULT_EARLY_COMPUTE_CAP: usize = 4096;

/// Small guaranteed per-frame wait reserve (ms) for one-shot render-target
/// bake rules (`TargetOffscreen`, `TargetFirstWrite`, `BakeFallback`) even
/// after `VICTORY_PIPELINE_WAIT_FRAME_MS` expires, so 10-20 ms LUT/decoration
/// bakes are never dropped by a heavy compute burst while total wall-clock
/// frame wait stays below `VICTORY_STALL_DUMP_SECS`.
pub(crate) const BAKE_RESERVE_MS: u64 = 2_000;

/// Minimum `early-pipelines.txt` entry count considered a warm cache (above
/// this threshold cold speculative compute precompile stays inactive).
pub(crate) const COLD_EARLY_LIST_MAX: usize = 64;

/// Effective rule governing cold-start wait/priority policy and telemetry.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitRule {
    /// Compute shader pipeline (direct or indirect `Dispatch`).
    Compute = 0,
    /// Graphics/mesh pipeline whose shaders statically write UAV/global memory
    /// (per `classify_gfx10_writes`, explicit `ResourceType::Uav`,
    /// `ResourceType::Other`, or missing/undecodable native code).
    GraphicsWrite = 1,
    /// General render-target rule: non-depth draw writing to a non-presented
    /// offscreen LUT, atlas, 1D/3D/array, power-of-two/square, or non-16:9
    /// mip/SRV target.
    TargetOffscreen = 2,
    /// General first-write safety net: first draw of a pipeline with no depth
    /// target onto a non-presented texture that has never been drawn to before.
    TargetFirstWrite = 3,
    /// Fallback allow-list ([`BAKE_PIXEL_SHADERS`]), e.g. depth-only bake
    /// pre-passes with no bound render target.
    BakeFallback = 4,
    /// Plain per-frame graphics/mesh draw (screen/G-buffer/depth target, no
    /// UAV writes): dropping only loses one frame.
    GraphicsPlain = 5,
}

impl WaitRule {
    pub(crate) const COUNT: usize = 6;

    pub(crate) const fn label(self) -> &'static str {
        match self {
            WaitRule::Compute => "compute",
            WaitRule::GraphicsWrite => "gfx_write",
            WaitRule::TargetOffscreen => "gfx_offscreen",
            WaitRule::TargetFirstWrite => "gfx_first_rt",
            WaitRule::BakeFallback => "gfx_bake_fb",
            WaitRule::GraphicsPlain => "gfx_plain",
        }
    }

    /// Whether this rule protects persistent GPU state that should be
    /// priority-bumped to `URGENT` and waited on under
    /// `VICTORY_PIPELINE_WAIT_COMPUTE`.
    pub(crate) const fn is_critical(self) -> bool {
        !matches!(self, WaitRule::GraphicsPlain)
    }

    /// Whether this rule is a graphics one-shot bake rule that keeps the
    /// [`BAKE_RESERVE_MS`] reserve even after the per-frame compute cap hits.
    pub(crate) const fn is_bake_rule(self) -> bool {
        matches!(
            self,
            WaitRule::TargetOffscreen | WaitRule::TargetFirstWrite | WaitRule::BakeFallback
        )
    }
}

/// Snapshot of one bound render target's structural properties for cold-start
/// bake classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TargetDesc {
    /// D3D12 resource dimension (`1` = buffer, `2` = 1D, `3` = 2D, `4` = 3D).
    pub(crate) dimension: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) depth_or_array: u16,
    pub(crate) mip_levels: u16,
    pub(crate) format: u32,
    pub(crate) sample_count: u32,
    /// True once this resource has been passed to `Present` (plane 0 or 1).
    pub(crate) presented: bool,
    /// True once any draw has succeeded with this resource bound as an RTV.
    pub(crate) rt_drawn: bool,
    /// True once `CreateShaderResourceView` has targeted this resource.
    pub(crate) has_srv: bool,
}

/// Draw-time target context used to refine `GraphicsPlain` / `BakeFallback`
/// pipelines into general target-based bake rules.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DrawTargetContext<'a> {
    pub(crate) targets: &'a [TargetDesc],
    pub(crate) has_depth: bool,
    /// True while this pipeline has never completed a draw yet.
    pub(crate) pipeline_first_draw: bool,
}

/// Returns `true` when `(width, height)` has a non-power-of-two landscape
/// display / screen-pyramid aspect ratio (covering 16:10, 16:9, 16-aligned
/// 1920x1088, 21:9, and integer-rounded halving chains of 960x540 / 1920x1080
/// down to 3x2). Power-of-two by power-of-two dimensions (`128x64`, `256x128`,
/// `2048x2048`, `1x1`) are never treated as screen-aspect targets.
pub(crate) const fn is_screen_aspect(width: u64, height: u32) -> bool {
    let h = height as u64;
    if width == 0 || h == 0 || width <= h {
        return false;
    }
    if width.is_power_of_two() && h.is_power_of_two() {
        return false;
    }
    width.saturating_mul(2) >= h.saturating_mul(3)
        && width.saturating_mul(2) <= h.saturating_mul(5)
}

/// General structural rule identifying offscreen LUT, atlas, and persistent
/// bake render targets (no depth buffer bound, not a presented swap-chain
/// plane).
///
/// Matches:
/// 1. 1D, 3D, or texture-array/cubemap render targets (non-screen-aspect).
/// 2. Power-of-two by power-of-two or square 2D render targets (BRDF,
///    area-light, iridescence, phase LUTs; 128x128 sky/noise bakes; 1x1
///    exposure reset; 512..2048 character decoration/skin atlases).
/// 3. Non-screen-aspect 2D render targets with a mip chain (`mip_levels > 1`)
///    or an explicit SRV (`has_srv`).
///
/// Excludes all depth-bound 3D scene/G-buffer draws (`has_depth == true`),
/// depth-only shadow passes (`targets.is_empty()`), presented swap-chain/UI
/// planes (`presented == true`), and repeated per-frame 16:9 post-FX/bloom
/// targets (`960x540`, `480x270`, `240x135`, `120x67`, `60x34`, `30x16`,
/// `15x8`, `7x4`, `1920x1080`, `3840x2160`).
pub(crate) const fn is_offscreen_bake_target(t: TargetDesc, has_depth: bool) -> bool {
    const BUFFER: u32 = 1;
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_3D: u32 = 4;

    if has_depth || t.presented || t.dimension == BUFFER || t.width == 0 || t.height == 0 {
        return false;
    }
    let w = t.width;
    let h = t.height as u64;
    let is_pot = w.is_power_of_two() && h.is_power_of_two();
    let is_square = w == h;
    let non_2d_single =
        t.dimension == TEXTURE_1D || t.dimension == TEXTURE_3D || t.depth_or_array > 1;
    if non_2d_single && !is_screen_aspect(w, t.height) {
        return true;
    }
    if is_pot || is_square {
        return true;
    }
    if !is_screen_aspect(w, t.height) && (t.mip_levels > 1 || t.has_srv) {
        return true;
    }
    false
}

/// Combines a pipeline's static [`WaitRule`] with draw-time render-target
/// context. General target rules take priority over [`WaitRule::BakeFallback`]
/// so telemetry accurately credits the general rule when both match, while
/// keeping [`BAKE_PIXEL_SHADERS`] as a fallback for depth-only bake passes.
pub(crate) fn classify_draw_wait_rule(
    static_rule: WaitRule,
    ctx: DrawTargetContext<'_>,
) -> WaitRule {
    match static_rule {
        WaitRule::Compute | WaitRule::GraphicsWrite => static_rule,
        WaitRule::BakeFallback | WaitRule::GraphicsPlain => {
            if ctx
                .targets
                .iter()
                .any(|&t| is_offscreen_bake_target(t, ctx.has_depth))
            {
                return WaitRule::TargetOffscreen;
            }
            if !ctx.has_depth
                && ctx.pipeline_first_draw
                && ctx.targets.iter().any(|t| {
                    !t.presented
                        && !t.rt_drawn
                        && t.dimension != 1
                        && t.width > 0
                        && t.height > 0
                })
            {
                return WaitRule::TargetFirstWrite;
            }
            static_rule
        }
        WaitRule::TargetOffscreen | WaitRule::TargetFirstWrite => static_rule,
    }
}

/// Statically inspects one console shader container's native GFX10 programs
/// and `UsedResource` table for memory/UAV writes, without running DXIL
/// translation or compiling a host pipeline.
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
/// tuples into its static [`WaitRule`].
pub(crate) fn classify_pipeline_stages(stages: &[(&str, &str, WriteFlags)]) -> WaitRule {
    if stages.iter().any(|&(stage, _, _)| stage == "compute") {
        return WaitRule::Compute;
    }
    if stages.iter().any(|&(_, _, writes)| !writes.is_empty()) {
        return WaitRule::GraphicsWrite;
    }
    if stages
        .iter()
        .any(|&(stage, hash, _)| stage == "pixel" && BAKE_PIXEL_SHADERS.contains(&hash))
    {
        return WaitRule::BakeFallback;
    }
    WaitRule::GraphicsPlain
}

/// Normal in-game worker count: half the logical processors, 2 to 8 (6 on a
/// 12-thread CPU).
pub(crate) fn normal_worker_count(processors: usize) -> usize {
    (processors / 2).clamp(2, 8)
}

/// Boosted worker count while boot warm-up or `URGENT` cold compiles run:
/// uses most of the CPU (leaving 2 threads for OS/vkd3d/driver work, capped at
/// 12; 10 on a 12-thread CPU), then retires back to [`normal_worker_count`].
pub(crate) fn warm_worker_count(processors: usize) -> usize {
    let normal = normal_worker_count(processors);
    processors.saturating_sub(2).clamp(normal, 12)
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

/// Parses `VICTORY_PIPELINE_WAIT_FRAME_MS=<ms>` (wall-clock cap on critical
/// waits per frame). Unset, empty, `"0"`, or invalid values disable the cap
/// (default off).
pub(crate) fn parse_frame_wait_cap_ms(value: Option<&str>) -> Option<u64> {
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
                "VICTORY_PIPELINE_WAIT_FRAME_MS expects a non-negative integer (ms); disabled"
            );
            None
        }
    }
}

/// Parses `VICTORY_PIPELINE_EARLY_COMPUTE=<0|1|N>`:
/// - Unset, empty, `"0"`, `"off"`, `"false"`, or invalid -> `None` (default off).
/// - `"1"`, `"on"`, `"true"` -> `Some(DEFAULT_EARLY_COMPUTE_CAP)` (`4096`).
/// - Integer `N >= 2` -> `Some(N)` (capped at `16384`).
pub(crate) fn parse_early_compute_cap(value: Option<&str>) -> Option<usize> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.eq_ignore_ascii_case("0")
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("false")
    {
        return None;
    }
    if raw.eq_ignore_ascii_case("1")
        || raw.eq_ignore_ascii_case("on")
        || raw.eq_ignore_ascii_case("true")
    {
        return Some(DEFAULT_EARLY_COMPUTE_CAP);
    }
    match raw.parse::<usize>() {
        Ok(0) => None,
        Ok(1) => Some(DEFAULT_EARLY_COMPUTE_CAP),
        Ok(n) => Some(n.min(16_384)),
        Err(_) => {
            #[cfg(windows)]
            tracing::warn!(
                value = raw,
                "VICTORY_PIPELINE_EARLY_COMPUTE expects 0, 1, or a cap integer; disabled"
            );
            None
        }
    }
}

/// Parses `VICTORY_PIPELINE_URGENT_WORKERS=<0|1|auto|N>`:
/// - Unset, empty, `"0"`, `"off"`, `"false"`, or invalid -> `None` (default off).
/// - `"1"`, `"auto"`, `"on"`, `"true"` -> `Some(warm_worker_count(processors))`.
/// - Integer `N >= 2` -> `Some(N.clamp(normal_worker_count(processors), 16))`.
pub(crate) fn parse_urgent_workers(value: Option<&str>, processors: usize) -> Option<usize> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.eq_ignore_ascii_case("0")
        || raw.eq_ignore_ascii_case("off")
        || raw.eq_ignore_ascii_case("false")
    {
        return None;
    }
    let normal = normal_worker_count(processors);
    let warm = warm_worker_count(processors);
    if raw.eq_ignore_ascii_case("1")
        || raw.eq_ignore_ascii_case("auto")
        || raw.eq_ignore_ascii_case("on")
        || raw.eq_ignore_ascii_case("true")
    {
        return Some(warm);
    }
    match raw.parse::<usize>() {
        Ok(0) => None,
        Ok(1) => Some(warm),
        Ok(n) => Some(n.clamp(normal, 16)),
        Err(_) => {
            #[cfg(windows)]
            tracing::warn!(
                value = raw,
                "VICTORY_PIPELINE_URGENT_WORKERS expects 0, 1, auto, or a worker count; disabled"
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
                "cold-start critical pipeline wait active (VICTORY_PIPELINE_WAIT_COMPUTE)"
            );
        }
        parsed.map(Duration::from_millis)
    })
}

/// Configured per-frame wall-clock critical wait cap
/// (`VICTORY_PIPELINE_WAIT_FRAME_MS=<ms>`, default `None` = off).
pub(crate) fn frame_wait_cap() -> Option<Duration> {
    static CAP: OnceLock<Option<Duration>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let parsed = parse_frame_wait_cap_ms(
            std::env::var("VICTORY_PIPELINE_WAIT_FRAME_MS")
                .ok()
                .as_deref(),
        );
        #[cfg(windows)]
        if let Some(ms) = parsed {
            tracing::info!(
                millis = ms,
                bake_reserve_ms = BAKE_RESERVE_MS,
                "per-frame critical pipeline wait cap active (VICTORY_PIPELINE_WAIT_FRAME_MS)"
            );
        }
        parsed.map(Duration::from_millis)
    })
}

/// Configured cold-start speculative compute precompile cap
/// (`VICTORY_PIPELINE_EARLY_COMPUTE=<0|1|N>`, default `None` = off).
pub(crate) fn early_compute_cap() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let parsed = parse_early_compute_cap(
            std::env::var("VICTORY_PIPELINE_EARLY_COMPUTE")
                .ok()
                .as_deref(),
        );
        #[cfg(windows)]
        if let Some(cap) = parsed {
            tracing::info!(
                cap,
                "cold-start speculative compute precompile active (VICTORY_PIPELINE_EARLY_COMPUTE)"
            );
        }
        parsed
    })
}

/// Configured boosted worker count for `URGENT` pipeline queues/waits
/// (`VICTORY_PIPELINE_URGENT_WORKERS=<0|1|auto|N>`, default `None` = off).
pub(crate) fn urgent_worker_count(processors: usize) -> Option<usize> {
    static COUNT: OnceLock<Option<usize>> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let parsed = parse_urgent_workers(
            std::env::var("VICTORY_PIPELINE_URGENT_WORKERS")
                .ok()
                .as_deref(),
            processors,
        );
        #[cfg(windows)]
        if let Some(workers) = parsed {
            tracing::info!(
                urgent_workers = workers,
                normal_workers = normal_worker_count(processors),
                "dynamic URGENT pipeline worker boost active (VICTORY_PIPELINE_URGENT_WORKERS)"
            );
        }
        parsed
    })
}

/// Summary of active cold-start switches for telemetry formatting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PolicySummary {
    pub(crate) compute_wait_ms: Option<u64>,
    pub(crate) frame_cap_ms: Option<u64>,
    pub(crate) early_compute_cap: Option<usize>,
    pub(crate) urgent_workers: Option<usize>,
}

#[cfg(windows)]
pub(crate) fn policy_summary() -> PolicySummary {
    let procs = std::thread::available_parallelism().map_or(2, |n| n.get());
    PolicySummary {
        compute_wait_ms: compute_wait_budget().map(|d| d.as_millis() as u64),
        frame_cap_ms: frame_wait_cap().map(|d| d.as_millis() as u64),
        early_compute_cap: early_compute_cap(),
        urgent_workers: urgent_worker_count(procs),
    }
}

/// Exact queueing and wait action chosen for one still-making pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WaitPlan {
    /// Promote this pipeline to the `URGENT` make-queue tier ahead of
    /// `REQUESTED` plain graphics, `EARLY` prewarm, and `SPECULATIVE`.
    pub(crate) priority_bump: bool,
    /// When `Some(d)`, wait up to `d` for this pipeline (per-pipeline bound,
    /// subject to any active [`FrameWaitGate`] cap). When `None`, fall back to
    /// the standard `VICTORY_PIPELINE_WAIT_MS` path.
    pub(crate) per_pipeline_wait: Option<Duration>,
}

/// Pure policy decision for a pipeline/draw of `rule` under `compute_wait`.
pub(crate) fn decide_wait_plan(rule: WaitRule, compute_wait: Option<Duration>) -> WaitPlan {
    match compute_wait {
        Some(budget) if !budget.is_zero() && rule.is_critical() => WaitPlan {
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

/// Result of consulting [`FrameWaitGate`] before entering `wait_critical`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameWaitBudget {
    /// Allowed duration for this wait (`Duration::ZERO` means skip waiting).
    pub(crate) allowed: Duration,
    /// True when the per-frame cap limited or suppressed this wait.
    pub(crate) frame_capped: bool,
    /// True when this allowance comes from the post-cap [`BAKE_RESERVE_MS`]
    /// reserve rather than the main frame cap.
    pub(crate) from_bake_reserve: bool,
}

/// Wall-clock per-frame critical wait gate (`VICTORY_PIPELINE_WAIT_FRAME_MS`).
///
/// Anchored to the wall-clock `now_us` of the first critical wait in a frame
/// (matching `stallwatch.rs`'s wall-clock stall timer even when multiple title
/// recording threads block concurrently). Once the main frame cap elapses,
/// `Compute` and `GraphicsWrite` waits return immediately (still promoted to
/// `URGENT` so workers compile them in parallel while recording continues),
/// whereas one-shot bake rules (`TargetOffscreen`, `TargetFirstWrite`,
/// `BakeFallback`) retain a small guaranteed [`BAKE_RESERVE_MS`] reserve.
#[derive(Debug, Default)]
pub(crate) struct FrameWaitGate {
    frame: u64,
    started_us: u64,
    bake_reserve_spent_us: u64,
}

impl FrameWaitGate {
    pub(crate) const fn new() -> Self {
        Self {
            frame: u64::MAX,
            started_us: 0,
            bake_reserve_spent_us: 0,
        }
    }

    pub(crate) fn allowance(
        &mut self,
        frame: u64,
        now_us: u64,
        rule: WaitRule,
        per_pipeline_left: Duration,
        frame_cap: Option<Duration>,
    ) -> FrameWaitBudget {
        if per_pipeline_left.is_zero() {
            return FrameWaitBudget {
                allowed: Duration::ZERO,
                frame_capped: false,
                from_bake_reserve: false,
            };
        }
        let Some(cap) = frame_cap.filter(|d| !d.is_zero()) else {
            return FrameWaitBudget {
                allowed: per_pipeline_left,
                frame_capped: false,
                from_bake_reserve: false,
            };
        };
        if self.frame != frame {
            self.frame = frame;
            self.started_us = 0;
            self.bake_reserve_spent_us = 0;
        }
        if self.started_us == 0 {
            self.started_us = now_us.max(1);
        }
        let elapsed = Duration::from_micros(now_us.saturating_sub(self.started_us));
        let frame_left = cap.saturating_sub(elapsed);
        if !frame_left.is_zero() {
            return FrameWaitBudget {
                allowed: per_pipeline_left.min(frame_left),
                frame_capped: frame_left < per_pipeline_left,
                from_bake_reserve: false,
            };
        }
        if rule.is_bake_rule() {
            let reserve = Duration::from_millis(BAKE_RESERVE_MS);
            let reserve_left =
                reserve.saturating_sub(Duration::from_micros(self.bake_reserve_spent_us));
            if !reserve_left.is_zero() {
                return FrameWaitBudget {
                    allowed: per_pipeline_left.min(reserve_left),
                    frame_capped: reserve_left < per_pipeline_left,
                    from_bake_reserve: true,
                };
            }
        }
        FrameWaitBudget {
            allowed: Duration::ZERO,
            frame_capped: true,
            from_bake_reserve: false,
        }
    }

    pub(crate) fn record_finished(&mut self, frame: u64, from_bake_reserve: bool, waited: Duration) {
        if from_bake_reserve && self.frame == frame {
            self.bake_reserve_spent_us = self
                .bake_reserve_spent_us
                .saturating_add(waited.as_micros() as u64);
        }
    }
}

static FRAME_WAIT_GATE: Mutex<FrameWaitGate> = Mutex::new(FrameWaitGate::new());

pub(crate) fn frame_wait_allowance(
    frame: u64,
    now_us: u64,
    rule: WaitRule,
    per_pipeline_left: Duration,
) -> FrameWaitBudget {
    let cap = frame_wait_cap();
    if cap.is_none() {
        return FrameWaitBudget {
            allowed: per_pipeline_left,
            frame_capped: false,
            from_bake_reserve: false,
        };
    }
    FRAME_WAIT_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .allowance(frame, now_us, rule, per_pipeline_left, cap)
}

pub(crate) fn frame_wait_finished(frame: u64, from_bake_reserve: bool, waited: Duration) {
    if !from_bake_reserve {
        return;
    }
    FRAME_WAIT_GATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .record_finished(frame, from_bake_reserve, waited);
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

/// Snapshot of per-rule pipeline wait, drop, and hitch-reduction counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WaitStatsSnapshot {
    pub(crate) waits: [u64; WaitRule::COUNT],
    pub(crate) wait_hits: [u64; WaitRule::COUNT],
    pub(crate) wait_failed: [u64; WaitRule::COUNT],
    pub(crate) wait_timeouts: [u64; WaitRule::COUNT],
    pub(crate) wait_us: [u64; WaitRule::COUNT],
    pub(crate) drops_making: [u64; WaitRule::COUNT],
    pub(crate) drops_other: [u64; WaitRule::COUNT],
    pub(crate) frame_capped: [u64; WaitRule::COUNT],
    pub(crate) priority_bumps: u64,
    pub(crate) bind_bumps: u64,
    pub(crate) max_wait_us: u64,
    pub(crate) early_cs_queued: u64,
    pub(crate) early_cs_done: u64,
    pub(crate) early_cs_dropped: u64,
    pub(crate) worker_boosts: u64,
    pub(crate) peak_workers: u64,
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

    pub(crate) fn total_frame_capped(&self) -> u64 {
        self.frame_capped.iter().sum()
    }

    /// True if any wait, making-drop, priority/bind bump, frame cap, early
    /// speculative compute activity, or worker boost occurred in this window.
    pub(crate) fn any_cold_activity(&self) -> bool {
        self.total_waits() > 0
            || self.total_wait_us() > 0
            || self.total_drops_making() > 0
            || self.total_frame_capped() > 0
            || self.priority_bumps > 0
            || self.bind_bumps > 0
            || self.early_cs_queued > 0
            || self.early_cs_done > 0
            || self.early_cs_dropped > 0
            || self.worker_boosts > 0
    }
}

struct AtomicWaitCounters {
    waits: [AtomicU64; WaitRule::COUNT],
    wait_hits: [AtomicU64; WaitRule::COUNT],
    wait_failed: [AtomicU64; WaitRule::COUNT],
    wait_timeouts: [AtomicU64; WaitRule::COUNT],
    wait_us: [AtomicU64; WaitRule::COUNT],
    drops_making: [AtomicU64; WaitRule::COUNT],
    drops_other: [AtomicU64; WaitRule::COUNT],
    frame_capped: [AtomicU64; WaitRule::COUNT],
    priority_bumps: AtomicU64,
    bind_bumps: AtomicU64,
    max_wait_us: AtomicU64,
    early_cs_queued: AtomicU64,
    early_cs_done: AtomicU64,
    early_cs_dropped: AtomicU64,
    worker_boosts: AtomicU64,
    peak_workers: AtomicU64,
}

impl AtomicWaitCounters {
    const fn new() -> Self {
        Self {
            waits: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            wait_hits: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            wait_failed: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            wait_timeouts: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            wait_us: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            drops_making: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            drops_other: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            frame_capped: [const { AtomicU64::new(0) }; WaitRule::COUNT],
            priority_bumps: AtomicU64::new(0),
            bind_bumps: AtomicU64::new(0),
            max_wait_us: AtomicU64::new(0),
            early_cs_queued: AtomicU64::new(0),
            early_cs_done: AtomicU64::new(0),
            early_cs_dropped: AtomicU64::new(0),
            worker_boosts: AtomicU64::new(0),
            peak_workers: AtomicU64::new(0),
        }
    }

    fn record_wait(&self, rule: WaitRule, waited_us: u64, outcome: WaitOutcome) {
        let i = rule as usize;
        self.waits[i].fetch_add(1, Ordering::Relaxed);
        self.wait_us[i].fetch_add(waited_us, Ordering::Relaxed);
        self.max_wait_us.fetch_max(waited_us, Ordering::Relaxed);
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

    fn record_drop(&self, rule: WaitRule, being_made: bool) {
        let i = rule as usize;
        if being_made {
            self.drops_making[i].fetch_add(1, Ordering::Relaxed);
        } else {
            self.drops_other[i].fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_frame_capped(&self, rule: WaitRule) {
        self.frame_capped[rule as usize].fetch_add(1, Ordering::Relaxed);
    }

    fn record_priority_bump(&self) {
        self.priority_bumps.fetch_add(1, Ordering::Relaxed);
    }

    fn record_bind_bump(&self) {
        self.bind_bumps.fetch_add(1, Ordering::Relaxed);
    }

    fn record_early_cs_queued(&self) {
        self.early_cs_queued.fetch_add(1, Ordering::Relaxed);
    }

    fn record_early_cs_done(&self) {
        self.early_cs_done.fetch_add(1, Ordering::Relaxed);
    }

    fn record_early_cs_dropped(&self, count: u64) {
        self.early_cs_dropped.fetch_add(count, Ordering::Relaxed);
    }

    fn record_worker_boost(&self, workers: u64) {
        self.worker_boosts.fetch_add(1, Ordering::Relaxed);
        self.peak_workers.fetch_max(workers, Ordering::Relaxed);
    }

    fn record_peak_workers(&self, workers: u64) {
        self.peak_workers.fetch_max(workers, Ordering::Relaxed);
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
            frame_capped: std::array::from_fn(|i| self.frame_capped[i].swap(0, Ordering::Relaxed)),
            priority_bumps: self.priority_bumps.swap(0, Ordering::Relaxed),
            bind_bumps: self.bind_bumps.swap(0, Ordering::Relaxed),
            max_wait_us: self.max_wait_us.swap(0, Ordering::Relaxed),
            early_cs_queued: self.early_cs_queued.swap(0, Ordering::Relaxed),
            early_cs_done: self.early_cs_done.swap(0, Ordering::Relaxed),
            early_cs_dropped: self.early_cs_dropped.swap(0, Ordering::Relaxed),
            worker_boosts: self.worker_boosts.swap(0, Ordering::Relaxed),
            peak_workers: self.peak_workers.swap(0, Ordering::Relaxed),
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
            frame_capped: std::array::from_fn(|i| self.frame_capped[i].load(Ordering::Relaxed)),
            priority_bumps: self.priority_bumps.load(Ordering::Relaxed),
            bind_bumps: self.bind_bumps.load(Ordering::Relaxed),
            max_wait_us: self.max_wait_us.load(Ordering::Relaxed),
            early_cs_queued: self.early_cs_queued.load(Ordering::Relaxed),
            early_cs_done: self.early_cs_done.load(Ordering::Relaxed),
            early_cs_dropped: self.early_cs_dropped.load(Ordering::Relaxed),
            worker_boosts: self.worker_boosts.load(Ordering::Relaxed),
            peak_workers: self.peak_workers.load(Ordering::Relaxed),
        }
    }
}

static INTERVAL_STATS: AtomicWaitCounters = AtomicWaitCounters::new();
static TOTAL_STATS: AtomicWaitCounters = AtomicWaitCounters::new();

pub(crate) fn record_wait(rule: WaitRule, waited_us: u64, outcome: WaitOutcome) {
    INTERVAL_STATS.record_wait(rule, waited_us, outcome);
    TOTAL_STATS.record_wait(rule, waited_us, outcome);
}

pub(crate) fn record_drop(rule: WaitRule, being_made: bool) {
    INTERVAL_STATS.record_drop(rule, being_made);
    TOTAL_STATS.record_drop(rule, being_made);
}

pub(crate) fn record_frame_capped(rule: WaitRule) {
    INTERVAL_STATS.record_frame_capped(rule);
    TOTAL_STATS.record_frame_capped(rule);
}

pub(crate) fn record_priority_bump() {
    INTERVAL_STATS.record_priority_bump();
    TOTAL_STATS.record_priority_bump();
}

pub(crate) fn record_bind_bump() {
    INTERVAL_STATS.record_bind_bump();
    TOTAL_STATS.record_bind_bump();
}

pub(crate) fn record_early_cs_queued() {
    INTERVAL_STATS.record_early_cs_queued();
    TOTAL_STATS.record_early_cs_queued();
}

pub(crate) fn record_early_cs_done() {
    INTERVAL_STATS.record_early_cs_done();
    TOTAL_STATS.record_early_cs_done();
}

pub(crate) fn record_early_cs_dropped(count: u64) {
    if count == 0 {
        return;
    }
    INTERVAL_STATS.record_early_cs_dropped(count);
    TOTAL_STATS.record_early_cs_dropped(count);
}

pub(crate) fn record_worker_boost(workers: u64) {
    INTERVAL_STATS.record_worker_boost(workers);
    TOTAL_STATS.record_worker_boost(workers);
}

pub(crate) fn record_peak_workers(workers: u64) {
    INTERVAL_STATS.record_peak_workers(workers);
    TOTAL_STATS.record_peak_workers(workers);
}

pub(crate) fn take_interval() -> WaitStatsSnapshot {
    INTERVAL_STATS.swap_zero()
}

pub(crate) fn totals() -> WaitStatsSnapshot {
    TOTAL_STATS.load()
}

fn policy_tag(policy: PolicySummary) -> String {
    let mut parts = Vec::with_capacity(4);
    match policy.compute_wait_ms {
        Some(ms) => parts.push(format!("VICTORY_PIPELINE_WAIT_COMPUTE={ms} ms")),
        None => parts.push("VICTORY_PIPELINE_WAIT_COMPUTE=off".to_owned()),
    }
    if let Some(cap) = policy.frame_cap_ms {
        parts.push(format!("frame_cap={cap} ms"));
    }
    if let Some(cap) = policy.early_compute_cap {
        parts.push(format!("early_cs={cap}"));
    }
    if let Some(w) = policy.urgent_workers {
        parts.push(format!("urgent_w={w}"));
    }
    parts.join(", ")
}

/// Formats the per-frame wait/drop summary by rule plus hitch-reduction
/// counters for one host frame reporting interval. Returns `None` when the
/// interval had no cold-start pipeline activity (quiet warm gameplay).
pub(crate) fn format_interval_line(
    interval: &WaitStatsSnapshot,
    totals: &WaitStatsSnapshot,
    frames: f64,
    policy: PolicySummary,
) -> Option<String> {
    if !interval.any_cold_activity() {
        return None;
    }
    let f = frames.max(1.0);
    let c = WaitRule::Compute as usize;
    let gw = WaitRule::GraphicsWrite as usize;
    let go = WaitRule::TargetOffscreen as usize;
    let gf = WaitRule::TargetFirstWrite as usize;
    let gb = WaitRule::BakeFallback as usize;
    let gp = WaitRule::GraphicsPlain as usize;
    Some(format!(
        "pipeline waits/drops per frame ({}): waited {:.1}/f ({:.1} ms/f, max {:.1} ms: \
         compute {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_write {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_offscreen {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_first_rt {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_bake_fb {:.1} [{:.1} ok, {:.1} to, {:.1} ms], \
         gfx_plain {:.1} [{:.1} ms]); \
         frame_capped {} (compute={}, gfx_write={}, bake={}); \
         dropped being_made {:.1}/f (compute {:.1}, gfx_write {:.1}, gfx_offscreen {:.1}, gfx_first_rt {:.1}, gfx_bake_fb {:.1}, gfx_plain {:.1}); \
         dropped other {:.1}/f (compute {:.1}, gfx_write {:.1}, gfx_offscreen {:.1}, gfx_first_rt {:.1}, gfx_bake_fb {:.1}, gfx_plain {:.1}); \
         bumps {} (bind {}); early_cs q={} done={} drop={}; boosts {} peak_w={}; \
         totals since start: waited {} ({} ok, {} to, {:.1} ms, max {:.1} ms: compute={}, gfx_write={}, gfx_offscreen={}, gfx_first_rt={}, gfx_bake_fb={}, gfx_plain={}), \
         frame_capped={}, dropped_making compute={} gfx_write={} gfx_offscreen={} gfx_first_rt={} gfx_bake_fb={} gfx_plain={} \
         bumps={} bind={} early_cs={}/{}/{} boosts={} peak_w={}",
        policy_tag(policy),
        interval.total_waits() as f64 / f,
        interval.total_wait_us() as f64 / 1000.0 / f,
        interval.max_wait_us as f64 / 1000.0,
        interval.waits[c] as f64 / f,
        interval.wait_hits[c] as f64 / f,
        interval.wait_timeouts[c] as f64 / f,
        interval.wait_us[c] as f64 / 1000.0 / f,
        interval.waits[gw] as f64 / f,
        interval.wait_hits[gw] as f64 / f,
        interval.wait_timeouts[gw] as f64 / f,
        interval.wait_us[gw] as f64 / 1000.0 / f,
        interval.waits[go] as f64 / f,
        interval.wait_hits[go] as f64 / f,
        interval.wait_timeouts[go] as f64 / f,
        interval.wait_us[go] as f64 / 1000.0 / f,
        interval.waits[gf] as f64 / f,
        interval.wait_hits[gf] as f64 / f,
        interval.wait_timeouts[gf] as f64 / f,
        interval.wait_us[gf] as f64 / 1000.0 / f,
        interval.waits[gb] as f64 / f,
        interval.wait_hits[gb] as f64 / f,
        interval.wait_timeouts[gb] as f64 / f,
        interval.wait_us[gb] as f64 / 1000.0 / f,
        interval.waits[gp] as f64 / f,
        interval.wait_us[gp] as f64 / 1000.0 / f,
        interval.total_frame_capped(),
        interval.frame_capped[c],
        interval.frame_capped[gw],
        interval.frame_capped[go] + interval.frame_capped[gf] + interval.frame_capped[gb],
        interval.total_drops_making() as f64 / f,
        interval.drops_making[c] as f64 / f,
        interval.drops_making[gw] as f64 / f,
        interval.drops_making[go] as f64 / f,
        interval.drops_making[gf] as f64 / f,
        interval.drops_making[gb] as f64 / f,
        interval.drops_making[gp] as f64 / f,
        interval.drops_other.iter().sum::<u64>() as f64 / f,
        interval.drops_other[c] as f64 / f,
        interval.drops_other[gw] as f64 / f,
        interval.drops_other[go] as f64 / f,
        interval.drops_other[gf] as f64 / f,
        interval.drops_other[gb] as f64 / f,
        interval.drops_other[gp] as f64 / f,
        interval.priority_bumps,
        interval.bind_bumps,
        interval.early_cs_queued,
        interval.early_cs_done,
        interval.early_cs_dropped,
        interval.worker_boosts,
        interval.peak_workers,
        totals.total_waits(),
        totals.total_wait_hits(),
        totals.total_wait_timeouts(),
        totals.total_wait_us() as f64 / 1000.0,
        totals.max_wait_us as f64 / 1000.0,
        totals.waits[c],
        totals.waits[gw],
        totals.waits[go],
        totals.waits[gf],
        totals.waits[gb],
        totals.waits[gp],
        totals.total_frame_capped(),
        totals.drops_making[c],
        totals.drops_making[gw],
        totals.drops_making[go],
        totals.drops_making[gf],
        totals.drops_making[gb],
        totals.drops_making[gp],
        totals.priority_bumps,
        totals.bind_bumps,
        totals.early_cs_queued,
        totals.early_cs_done,
        totals.early_cs_dropped,
        totals.worker_boosts,
        totals.peak_workers,
    ))
}

/// Formats cumulative wait/drop totals by rule plus hitch-reduction counters
/// (logged when the worker queue drains after a batch).
pub(crate) fn format_totals_line(totals: &WaitStatsSnapshot, policy: PolicySummary) -> String {
    let c = WaitRule::Compute as usize;
    let gw = WaitRule::GraphicsWrite as usize;
    let go = WaitRule::TargetOffscreen as usize;
    let gf = WaitRule::TargetFirstWrite as usize;
    let gb = WaitRule::BakeFallback as usize;
    let gp = WaitRule::GraphicsPlain as usize;
    format!(
        "pipeline wait/drop totals ({}): waited {} ({} ok, {} fail, {} timeout, {:.1} ms total, max {:.1} ms: \
         compute {} [{:.1} ms], gfx_write {} [{:.1} ms], gfx_offscreen {} [{:.1} ms], \
         gfx_first_rt {} [{:.1} ms], gfx_bake_fb {} [{:.1} ms], gfx_plain {} [{:.1} ms]); \
         frame_capped={} (compute={}, gfx_write={}, bake={}); \
         dropped being_made {} (compute={}, gfx_write={}, gfx_offscreen={}, gfx_first_rt={}, gfx_bake_fb={}, gfx_plain={}); \
         priority_bumps={} bind_bumps={} early_cs={}/{}/{} boosts={} peak_w={}",
        policy_tag(policy),
        totals.total_waits(),
        totals.total_wait_hits(),
        totals.wait_failed.iter().sum::<u64>(),
        totals.total_wait_timeouts(),
        totals.total_wait_us() as f64 / 1000.0,
        totals.max_wait_us as f64 / 1000.0,
        totals.waits[c],
        totals.wait_us[c] as f64 / 1000.0,
        totals.waits[gw],
        totals.wait_us[gw] as f64 / 1000.0,
        totals.waits[go],
        totals.wait_us[go] as f64 / 1000.0,
        totals.waits[gf],
        totals.wait_us[gf] as f64 / 1000.0,
        totals.waits[gb],
        totals.wait_us[gb] as f64 / 1000.0,
        totals.waits[gp],
        totals.wait_us[gp] as f64 / 1000.0,
        totals.total_frame_capped(),
        totals.frame_capped[c],
        totals.frame_capped[gw],
        totals.frame_capped[go] + totals.frame_capped[gf] + totals.frame_capped[gb],
        totals.total_drops_making(),
        totals.drops_making[c],
        totals.drops_making[gw],
        totals.drops_making[go],
        totals.drops_making[gf],
        totals.drops_making[gb],
        totals.drops_making[gp],
        totals.priority_bumps,
        totals.bind_bumps,
        totals.early_cs_queued,
        totals.early_cs_done,
        totals.early_cs_dropped,
        totals.worker_boosts,
        totals.peak_workers,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex2d(width: u64, height: u32) -> TargetDesc {
        TargetDesc {
            dimension: 3,
            width,
            height,
            depth_or_array: 1,
            mip_levels: 1,
            format: 28,
            sample_count: 1,
            presented: false,
            rt_drawn: false,
            has_srv: false,
        }
    }

    #[test]
    fn parse_env_switches_handle_off_valid_and_invalid() {
        assert_eq!(parse_compute_wait_ms(None), None);
        assert_eq!(parse_compute_wait_ms(Some("")), None);
        assert_eq!(parse_compute_wait_ms(Some("   ")), None);
        assert_eq!(parse_compute_wait_ms(Some("0")), None);
        assert_eq!(parse_compute_wait_ms(Some(" 0 ")), None);
        assert_eq!(parse_compute_wait_ms(Some("-10")), None);
        assert_eq!(parse_compute_wait_ms(Some("abc")), None);
        assert_eq!(parse_compute_wait_ms(Some("1")), Some(1));
        assert_eq!(parse_compute_wait_ms(Some(" 30000 ")), Some(30_000));

        assert_eq!(parse_frame_wait_cap_ms(None), None);
        assert_eq!(parse_frame_wait_cap_ms(Some("")), None);
        assert_eq!(parse_frame_wait_cap_ms(Some("0")), None);
        assert_eq!(parse_frame_wait_cap_ms(Some("bad")), None);
        assert_eq!(parse_frame_wait_cap_ms(Some("14000")), Some(14_000));

        assert_eq!(parse_early_compute_cap(None), None);
        assert_eq!(parse_early_compute_cap(Some("")), None);
        assert_eq!(parse_early_compute_cap(Some("0")), None);
        assert_eq!(parse_early_compute_cap(Some("off")), None);
        assert_eq!(parse_early_compute_cap(Some("false")), None);
        assert_eq!(parse_early_compute_cap(Some("abc")), None);
        assert_eq!(
            parse_early_compute_cap(Some("1")),
            Some(DEFAULT_EARLY_COMPUTE_CAP)
        );
        assert_eq!(
            parse_early_compute_cap(Some("true")),
            Some(DEFAULT_EARLY_COMPUTE_CAP)
        );
        assert_eq!(parse_early_compute_cap(Some("512")), Some(512));
        assert_eq!(parse_early_compute_cap(Some("999999")), Some(16_384));

        assert_eq!(parse_urgent_workers(None, 12), None);
        assert_eq!(parse_urgent_workers(Some("0"), 12), None);
        assert_eq!(parse_urgent_workers(Some("off"), 12), None);
        assert_eq!(parse_urgent_workers(Some("bad"), 12), None);
        assert_eq!(parse_urgent_workers(Some("1"), 12), Some(10));
        assert_eq!(parse_urgent_workers(Some("auto"), 12), Some(10));
        assert_eq!(parse_urgent_workers(Some("auto"), 16), Some(12));
        assert_eq!(parse_urgent_workers(Some("2"), 12), Some(6)); // clamped to normal
        assert_eq!(parse_urgent_workers(Some("10"), 12), Some(10));
        assert_eq!(parse_urgent_workers(Some("99"), 12), Some(16));
    }

    #[test]
    fn decide_wait_plan_is_default_off_and_targets_critical_rules_only() {
        let all = [
            WaitRule::Compute,
            WaitRule::GraphicsWrite,
            WaitRule::TargetOffscreen,
            WaitRule::TargetFirstWrite,
            WaitRule::BakeFallback,
            WaitRule::GraphicsPlain,
        ];
        for rule in all {
            assert_eq!(
                decide_wait_plan(rule, None),
                WaitPlan {
                    priority_bump: false,
                    per_pipeline_wait: None,
                },
                "default off must never bump or override wait for {rule:?}"
            );
            assert_eq!(
                decide_wait_plan(rule, Some(Duration::ZERO)),
                WaitPlan {
                    priority_bump: false,
                    per_pipeline_wait: None,
                },
                "zero budget must behave as off for {rule:?}"
            );
        }

        let budget = Duration::from_millis(16_000);
        for rule in [
            WaitRule::Compute,
            WaitRule::GraphicsWrite,
            WaitRule::TargetOffscreen,
            WaitRule::TargetFirstWrite,
            WaitRule::BakeFallback,
        ] {
            assert_eq!(
                decide_wait_plan(rule, Some(budget)),
                WaitPlan {
                    priority_bump: true,
                    per_pipeline_wait: Some(budget),
                },
                "critical rule {rule:?} must priority-bump and wait bounded"
            );
        }
        assert_eq!(
            decide_wait_plan(WaitRule::GraphicsPlain, Some(budget)),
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
    fn classify_pipeline_stages_separates_compute_write_bake_fallback_and_plain() {
        assert_eq!(
            classify_pipeline_stages(&[("compute", "3a79195f06d3ed85", WriteFlags::NONE)]),
            WaitRule::Compute
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("vertex", "0000000000000001", WriteFlags::NONE),
                ("pixel", "0000000000000002", WriteFlags::IMAGE_STORE),
            ]),
            WaitRule::GraphicsWrite
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("mesh", "0000000000000003", WriteFlags::BUFFER_STORE),
                ("pixel", "0000000000000004", WriteFlags::NONE),
            ]),
            WaitRule::GraphicsWrite
        );
        assert_eq!(
            classify_pipeline_stages(&[
                ("vertex", "0000000000000005", WriteFlags::UNKNOWN),
                ("pixel", "0000000000000006", WriteFlags::NONE),
            ]),
            WaitRule::GraphicsWrite
        );
        for bake_hash in BAKE_PIXEL_SHADERS {
            assert_eq!(
                classify_pipeline_stages(&[
                    ("vertex", "089d6271be6650ef", WriteFlags::NONE),
                    ("pixel", bake_hash, WriteFlags::NONE),
                ]),
                WaitRule::BakeFallback,
                "fallback allow-list pixel shader {bake_hash} must classify as BakeFallback"
            );
        }
        assert_eq!(
            classify_pipeline_stages(&[
                ("mesh", "ba8d52f4ea1a1bac", WriteFlags::NONE),
                ("pixel", "b37565055f2f7d3b", WriteFlags::NONE),
            ]),
            WaitRule::GraphicsPlain
        );
        assert_eq!(classify_pipeline_stages(&[]), WaitRule::GraphicsPlain);
    }

    #[test]
    fn general_target_rule_catches_all_8_missed_bakes_without_allow_list() {
        // The 6 f944 LUT shaders on VS_screenTransformS_e4d137db (ce57291b5a1750ca)
        // plus PS_DecorationBlend_0000 (d126bcae5d5d8d26) and _0011 (fcee612943c008e0)
        // are NOT in BAKE_PIXEL_SHADERS, so statically they are GraphicsPlain.
        let lut_shaders = [
            ("a467d848ace5810d", tex2d(128, 128)), // PS_IntegrateEnvBRDF
            ("8992ac65c3b6b5eb", tex2d(128, 128)), // PS_IntegrateEnvBRDF_Beckmann
            ("f9b6e2728e0628b0", tex2d(128, 128)), // PS_IntegrateEnvBRDF_ThinFilm
            ("8919e24c5ce2816a", tex2d(64, 64)),   // PS_AreaLightIlluminance
            ("1b86ffadd1d70850", tex2d(256, 64)),  // PS_IridescenceSpectralIntegration
            ("2a0d503ba0532798", tex2d(256, 128)), // PS_AnisotropicPhaseFunction
        ];
        for (ps_hash, target) in lut_shaders {
            let static_rule = classify_pipeline_stages(&[
                ("vertex", "ce57291b5a1750ca", WriteFlags::NONE),
                ("pixel", ps_hash, WriteFlags::NONE),
            ]);
            assert_eq!(static_rule, WaitRule::GraphicsPlain);
            let effective = classify_draw_wait_rule(
                static_rule,
                DrawTargetContext {
                    targets: &[target],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            );
            assert_eq!(
                effective,
                WaitRule::TargetOffscreen,
                "LUT shader {ps_hash} must be caught by TargetOffscreen"
            );
        }

        // PS_DecorationBlend_0000 and _0011 render into reused 2048x2048 decoration
        // atlases (5 RTs, DSV=0) that may ALREADY have rt_drawn=true from f735
        // PS_BakeDecorations_0000; TargetOffscreen must still catch them.
        let mut reused_atlas = tex2d(2048, 2048);
        reused_atlas.rt_drawn = true;
        let targets = [reused_atlas; 5];
        for ps_hash in ["d126bcae5d5d8d26", "fcee612943c008e0"] {
            let static_rule = classify_pipeline_stages(&[
                ("vertex", "089d6271be6650ef", WriteFlags::NONE),
                ("pixel", ps_hash, WriteFlags::NONE),
            ]);
            assert_eq!(static_rule, WaitRule::GraphicsPlain);
            assert_eq!(
                classify_draw_wait_rule(
                    static_rule,
                    DrawTargetContext {
                        targets: &targets,
                        has_depth: false,
                        pipeline_first_draw: true,
                    },
                ),
                WaitRule::TargetOffscreen,
                "DecorationBlend {ps_hash} on reused 2048x2048 atlas must hit TargetOffscreen"
            );
        }

        // Also catches 128x128 offscreen bake (a7cfe758751c20aa) and 1x1 ResetExposure,
        // plus 3D/array LUT targets.
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[tex2d(128, 128)],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::TargetOffscreen
        );
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[tex2d(1, 1)],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::TargetOffscreen
        );
        let mut lut3d = tex2d(32, 32);
        lut3d.dimension = 4;
        lut3d.depth_or_array = 32;
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[lut3d],
                    has_depth: false,
                    pipeline_first_draw: false,
                },
            ),
            WaitRule::TargetOffscreen
        );
    }

    #[test]
    fn general_target_rule_excludes_screen_gbuffer_shadow_and_swapchain_draws() {
        // 1. Depth-bound 3D scene / G-buffer / hair / alpha draws (960x540, 1920x1080)
        //    and even depth-bound square targets stay GraphicsPlain.
        for (w, h) in [(960, 540), (1920, 1080), (512, 512)] {
            assert_eq!(
                classify_draw_wait_rule(
                    WaitRule::GraphicsPlain,
                    DrawTargetContext {
                        targets: &[tex2d(w, h)],
                        has_depth: true,
                        pipeline_first_draw: true,
                    },
                ),
                WaitRule::GraphicsPlain,
                "depth-bound {w}x{h} draw must remain GraphicsPlain"
            );
        }

        // 2. Depth-only shadow passes (no colour targets) stay GraphicsPlain.
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[],
                    has_depth: true,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::GraphicsPlain
        );

        // 3. Presented swap-chain / UI planes stay GraphicsPlain even without depth.
        for (w, h) in [(1920, 1080), (3840, 2160), (1024, 1024)] {
            let mut backbuffer = tex2d(w, h);
            backbuffer.presented = true;
            assert_eq!(
                classify_draw_wait_rule(
                    WaitRule::GraphicsPlain,
                    DrawTargetContext {
                        targets: &[backbuffer],
                        has_depth: false,
                        pipeline_first_draw: true,
                    },
                ),
                WaitRule::GraphicsPlain,
                "presented {w}x{h} plane must remain GraphicsPlain"
            );
        }

        // 4. Per-frame 16:9 screen/bloom/post-FX pyramid targets are recognized as
        //    screen-aspect (never TargetOffscreen), and stay GraphicsPlain once drawn
        //    or on non-first-draw pipelines.
        for (w, h) in [
            (3840, 2160),
            (1920, 1080),
            (1920, 1088),
            (960, 540),
            (480, 270),
            (240, 135),
            (120, 67),
            (60, 34),
            (60, 33),
            (30, 16),
            (15, 8),
            (7, 4),
            (3, 2),
        ] {
            assert!(
                is_screen_aspect(w, h),
                "{w}x{h} must be recognized as a screen-aspect target"
            );
            let mut rt = tex2d(w, h);
            rt.mip_levels = 4;
            rt.has_srv = true;
            rt.rt_drawn = true;
            assert!(!is_offscreen_bake_target(rt, false));
            assert_eq!(
                classify_draw_wait_rule(
                    WaitRule::GraphicsPlain,
                    DrawTargetContext {
                        targets: &[rt],
                        has_depth: false,
                        pipeline_first_draw: true,
                    },
                ),
                WaitRule::GraphicsPlain,
                "already-drawn screen-aspect {w}x{h} must remain GraphicsPlain"
            );
        }
    }

    #[test]
    fn target_first_write_and_bake_fallback_cover_edge_cases() {
        // Non-PoT non-screen-aspect fresh target without mips/SRV hits TargetFirstWrite
        // once, then returns to GraphicsPlain after rt_drawn=true or pipeline drawn.
        let mut odd_lut = tex2d(96, 48); // 2:1 non-PoT
        assert!(!is_offscreen_bake_target(odd_lut, false));
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[odd_lut],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::TargetFirstWrite
        );
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[odd_lut],
                    has_depth: false,
                    pipeline_first_draw: false,
                },
            ),
            WaitRule::GraphicsPlain
        );
        odd_lut.rt_drawn = true;
        assert_eq!(
            classify_draw_wait_rule(
                WaitRule::GraphicsPlain,
                DrawTargetContext {
                    targets: &[odd_lut],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::GraphicsPlain
        );

        // Non-screen-aspect non-PoT target with mips or SRV promotes to TargetOffscreen.
        let mut odd_atlas = tex2d(300, 240); // 1.25 ratio, not screen-aspect
        odd_atlas.has_srv = true;
        assert!(is_offscreen_bake_target(odd_atlas, false));

        // PS_BakeDecorations_0000 colour pass credits TargetOffscreen over BakeFallback;
        // its depth-only pass (nRT=0, DSV!=0) falls back to BakeFallback.
        let static_bake = classify_pipeline_stages(&[
            ("vertex", "089d6271be6650ef", WriteFlags::NONE),
            ("pixel", BAKE_PIXEL_SHADERS[0], WriteFlags::NONE),
        ]);
        assert_eq!(static_bake, WaitRule::BakeFallback);
        assert_eq!(
            classify_draw_wait_rule(
                static_bake,
                DrawTargetContext {
                    targets: &[tex2d(2048, 2048)],
                    has_depth: false,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::TargetOffscreen
        );
        assert_eq!(
            classify_draw_wait_rule(
                static_bake,
                DrawTargetContext {
                    targets: &[],
                    has_depth: true,
                    pipeline_first_draw: true,
                },
            ),
            WaitRule::BakeFallback
        );
    }

    #[test]
    fn frame_wait_gate_enforces_wall_clock_cap_bake_reserve_and_rollover() {
        let mut gate = FrameWaitGate::new();
        let cap = Some(Duration::from_millis(12_000));
        let per_pipe = Duration::from_millis(15_000);

        // Off mode returns full per-pipeline wait unchanged.
        assert_eq!(
            gate.allowance(944, 1_000_000, WaitRule::Compute, per_pipe, None),
            FrameWaitBudget {
                allowed: per_pipe,
                frame_capped: false,
                from_bake_reserve: false,
            }
        );

        // First critical wait on frame 944 anchors wall-clock start at t=10s.
        let b0 = gate.allowance(944, 10_000_000, WaitRule::Compute, per_pipe, cap);
        assert_eq!(b0.allowed, Duration::from_millis(12_000));
        assert!(b0.frame_capped);
        assert!(!b0.from_bake_reserve);

        // Concurrent thread at t=15s (5s elapsed) sees 7s wall-clock left.
        let b1 = gate.allowance(944, 15_000_000, WaitRule::GraphicsWrite, per_pipe, cap);
        assert_eq!(b1.allowed, Duration::from_millis(7_000));
        assert!(b1.frame_capped);
        assert!(!b1.from_bake_reserve);

        // At t=22s (12s elapsed), main cap expired -> Compute & GraphicsWrite get 0ms.
        let b2 = gate.allowance(944, 22_000_000, WaitRule::Compute, per_pipe, cap);
        assert_eq!(b2.allowed, Duration::ZERO);
        assert!(b2.frame_capped);
        assert!(!b2.from_bake_reserve);

        // Bake rule still gets BAKE_RESERVE_MS (2000ms) after main cap expires!
        let b3 = gate.allowance(944, 22_000_000, WaitRule::TargetOffscreen, per_pipe, cap);
        assert_eq!(b3.allowed, Duration::from_millis(BAKE_RESERVE_MS));
        assert!(b3.frame_capped);
        assert!(b3.from_bake_reserve);
        gate.record_finished(944, b3.from_bake_reserve, Duration::from_millis(20));

        // Second bake sees 1980ms reserve left.
        let b4 = gate.allowance(944, 22_020_000, WaitRule::TargetFirstWrite, per_pipe, cap);
        assert_eq!(b4.allowed, Duration::from_millis(BAKE_RESERVE_MS - 20));
        assert!(b4.from_bake_reserve);
        gate.record_finished(944, b4.from_bake_reserve, Duration::from_millis(1980));

        // Reserve exhausted -> bake now capped to 0ms too.
        let b5 = gate.allowance(944, 24_000_000, WaitRule::BakeFallback, per_pipe, cap);
        assert_eq!(b5.allowed, Duration::ZERO);
        assert!(b5.frame_capped);

        // Next frame (945) resets wall-clock anchor and bake reserve cleanly.
        let b6 = gate.allowance(945, 25_000_000, WaitRule::Compute, Duration::from_millis(5_000), cap);
        assert_eq!(b6.allowed, Duration::from_millis(5_000));
        assert!(!b6.frame_capped);
        assert!(!b6.from_bake_reserve);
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
    fn telemetry_tracks_all_rules_and_hitch_counters_and_stays_silent_when_quiet() {
        let counters = AtomicWaitCounters::new();
        let policy = PolicySummary {
            compute_wait_ms: Some(16_000),
            frame_cap_ms: Some(14_000),
            early_compute_cap: Some(4096),
            urgent_workers: Some(10),
        };
        let empty = counters.swap_zero();
        assert!(!empty.any_cold_activity());
        assert_eq!(format_interval_line(&empty, &empty, 10.0, policy), None);

        // Denied/other drops alone must not spam cold-start lines.
        counters.record_drop(WaitRule::Compute, false);
        let denied_only = counters.swap_zero();
        assert!(!denied_only.any_cold_activity());
        assert_eq!(
            format_interval_line(&denied_only, &denied_only, 10.0, policy),
            None
        );

        counters.record_priority_bump();
        counters.record_priority_bump();
        counters.record_bind_bump();
        counters.record_early_cs_queued();
        counters.record_early_cs_queued();
        counters.record_early_cs_done();
        counters.record_early_cs_dropped(1);
        counters.record_worker_boost(10);
        counters.record_wait(WaitRule::Compute, 42_500, WaitOutcome::Hit);
        counters.record_wait(WaitRule::GraphicsWrite, 12_000, WaitOutcome::TimedOut);
        counters.record_wait(WaitRule::TargetOffscreen, 8_500, WaitOutcome::Hit);
        counters.record_wait(WaitRule::TargetFirstWrite, 4_000, WaitOutcome::Hit);
        counters.record_wait(WaitRule::BakeFallback, 3_000, WaitOutcome::Hit);
        counters.record_frame_capped(WaitRule::Compute);
        counters.record_drop(WaitRule::GraphicsWrite, true);
        counters.record_drop(WaitRule::GraphicsPlain, true);
        counters.record_drop(WaitRule::GraphicsPlain, true);

        let snap = counters.swap_zero();
        assert!(snap.any_cold_activity());
        assert_eq!(snap.total_waits(), 5);
        assert_eq!(snap.total_wait_hits(), 4);
        assert_eq!(snap.total_wait_timeouts(), 1);
        assert_eq!(snap.total_wait_us(), 70_000);
        assert_eq!(snap.max_wait_us, 42_500);
        assert_eq!(snap.total_frame_capped(), 1);
        assert_eq!(snap.total_drops_making(), 3);
        assert_eq!(snap.priority_bumps, 2);
        assert_eq!(snap.bind_bumps, 1);
        assert_eq!(
            (snap.early_cs_queued, snap.early_cs_done, snap.early_cs_dropped),
            (2, 1, 1)
        );
        assert_eq!((snap.worker_boosts, snap.peak_workers), (1, 10));

        let line = format_interval_line(&snap, &snap, 2.0, policy)
            .expect("active interval must format a log line");
        assert!(line.contains(
            "VICTORY_PIPELINE_WAIT_COMPUTE=16000 ms, frame_cap=14000 ms, early_cs=4096, urgent_w=10"
        ));
        assert!(line.contains("waited 2.5/f (35.0 ms/f, max 42.5 ms:"));
        assert!(line.contains("gfx_offscreen 0.5 [0.5 ok, 0.0 to, 4.2 ms]"));
        assert!(line.contains("gfx_first_rt 0.5 [0.5 ok, 0.0 to, 2.0 ms]"));
        assert!(line.contains("gfx_bake_fb 0.5 [0.5 ok, 0.0 to, 1.5 ms]"));
        assert!(line.contains("frame_capped 1 (compute=1, gfx_write=0, bake=0)"));
        assert!(line.contains("bumps 2 (bind 1); early_cs q=2 done=1 drop=1; boosts 1 peak_w=10;"));

        let totals_line = format_totals_line(&snap, PolicySummary::default());
        assert!(totals_line.contains("VICTORY_PIPELINE_WAIT_COMPUTE=off"));
        assert!(totals_line.contains("waited 5 (4 ok, 0 fail, 1 timeout, 70.0 ms total, max 42.5 ms:"));
        assert!(totals_line.contains("frame_capped=1 (compute=1, gfx_write=0, bake=0)"));
        assert!(totals_line.contains("early_cs=2/1/1 boosts=1 peak_w=10"));
    }
}
