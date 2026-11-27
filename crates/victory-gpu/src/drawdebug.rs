//! Release-enabled opt-in per-draw debugging toolkit (P0-1).
//!
//! Zero overhead on the hot path when unset (a single relaxed atomic load or
//! empty `OnceLock` check). All switches are opt-in:
//!
//! - `VICTORY_SHOT_AT=<seconds>|f<frame>|w<world_frame>[,...]`: capture one
//!   frame's draws/dispatches into `VICTORY_SHOT` (default `Z:\out\shot` when
//!   `VICTORY_SHOT_AT` is set), writing `draws.jsonl`, `events.txt`,
//!   `info.txt`, and `done`.
//! - `VICTORY_SHOT_TARGETS=1|<N>`: optionally copy bound colour target 0 to a
//!   readback buffer after every draw (or every Nth colour-target draw) during
//!   the shot frame, writing `snap-d<idx>-rt0-<w>x<h>-f<fmt>.png` and
//!   `snaps.txt`. Capped by `VICTORY_SHOT_TARGETS_MAX` (default 300) and
//!   `VICTORY_SHOT_MB` (default 512 MiB).
//! - `VICTORY_SKIP_PIPELINES=<hash>[@n|@a-b|@n+],...` and
//!   `VICTORY_SKIP_PIPELINES_FILE=<path>`: release-enabled draw/dispatch skip
//!   bisect matching either a 32-hex pipeline key (or 16-hex prefix) or a
//!   16-hex stage shader hash. `@n` skips only the 0-based `n`-th draw of that
//!   rule within each frame.
//! - `VICTORY_CULL_NONE=0|1|rectlist`: disables face culling on all graphics
//!   and mesh pipelines (`1`/`all`), only console `RECTLIST` pipelines
//!   (`rectlist`, PSO topology 19), or none (`0`/`off`, default).
//! - `VICTORY_CULL_NONE_ONLY=<hash>,...` (or `none`): when set and non-empty,
//!   overrides `VICTORY_CULL_NONE` and forces `D3D12_CULL_MODE_NONE` only on
//!   matching pipelines/shaders.
//! - `VICTORY_FLIP_FRONT_FACE=0|1|mesh|vertex|<hash>,...`: opt-in winding
//!   diagnostic that inverts `FrontCounterClockwise` on matching pipelines
//!   (default off).
//! - `VICTORY_SHADER_OVERRIDE_DIR=<dir>`: replaces translated DXIL bytecode
//!   for any shader whose hash matches a file in `<dir>`
//!   (`<hash>.<stage>.dxil`, `<hash>.dxil`, `<hash>.<stage>`, or `<hash>`)
//!   without mutating the on-disk shader cache or invalidating other pipelines.
//! - `VICTORY_PSO_NAMES=1`: enables `ID3D12Object::SetName` on host PSOs in
//!   release builds (keeping the exact `[stage hash, ...]` format, e.g.
//!   `[compute 495c6013589afd60]`) so `VKD3D_CONFIG=debug_utils` +
//!   `VK_LAYER_VICTORY_pipestats` can map VkPipelines to VIctory hashes.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// 1. Shader name extraction (Flamingo 03479ddf)
// ---------------------------------------------------------------------------

/// Extracts the shader program name as spelled inside a console shader
/// container (the first `XX_Name` identifier of length >= 6, skipping
/// system-value semantics like `SV_Position`).
pub(crate) fn program_name(container: &[u8]) -> Option<&str> {
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i + 3 < container.len() {
        let w = &container[i..];
        let starts = w[0].is_ascii_uppercase()
            && w[1].is_ascii_uppercase()
            && w[2] == b'_'
            && (i == 0 || !ident(container[i - 1]));
        if starts && !w.starts_with(b"SV_") {
            let len = w.iter().take_while(|&&b| ident(b)).count();
            if len >= 6 {
                return std::str::from_utf8(&w[..len]).ok();
            }
            i += len.max(1);
            continue;
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// 2. Hash helpers & pipeline/shader matching
// ---------------------------------------------------------------------------

fn parse_hex_hash(raw: &str) -> Option<String> {
    let h = raw.trim();
    if (h.len() == 16 || h.len() == 32) && h.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(h.to_ascii_lowercase())
    } else {
        None
    }
}

fn hash_matches(pattern: &str, pipeline_key: &str, stage_hashes: &[&str]) -> bool {
    if !pipeline_key.is_empty()
        && (pipeline_key.eq_ignore_ascii_case(pattern)
            || (pattern.len() == 16
                && pipeline_key.len() >= 16
                && pipeline_key[..16].eq_ignore_ascii_case(pattern)))
    {
        return true;
    }
    stage_hashes
        .iter()
        .any(|s| s.eq_ignore_ascii_case(pattern))
}

// ---------------------------------------------------------------------------
// 3. Release-enabled VICTORY_SKIP_PIPELINES (+ _FILE) with @n per-frame bisect
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OccurrenceSpec {
    /// Skip every draw/dispatch matching this hash.
    All,
    /// Skip only the 0-based `n`-th draw/dispatch in the current frame.
    Only(u64),
    /// Skip 0-based draws `start..=end` (inclusive) in the current frame.
    Range(u64, u64),
    /// Skip 0-based draws `>= start` in the current frame.
    From(u64),
}

impl OccurrenceSpec {
    fn matches(&self, occ: u64) -> bool {
        match *self {
            OccurrenceSpec::All => true,
            OccurrenceSpec::Only(n) => occ == n,
            OccurrenceSpec::Range(a, b) => (a..=b).contains(&occ),
            OccurrenceSpec::From(n) => occ >= n,
        }
    }

    fn describe(&self) -> String {
        match *self {
            OccurrenceSpec::All => "all".to_owned(),
            OccurrenceSpec::Only(n) => format!("@{n}"),
            OccurrenceSpec::Range(a, b) => format!("@{a}-{b}"),
            OccurrenceSpec::From(n) => format!("@{n}+"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SkipRule {
    pub(crate) hash: String,
    pub(crate) spec: OccurrenceSpec,
}

fn parse_occurrence(raw: &str) -> Option<OccurrenceSpec> {
    let s = raw.trim();
    if let Some(prefix) = s.strip_suffix('+') {
        return prefix.parse::<u64>().ok().map(OccurrenceSpec::From);
    }
    if let Some((a, b)) = s.split_once('-').or_else(|| s.split_once("..")) {
        let a = a.parse::<u64>().ok()?;
        let b = b.parse::<u64>().ok()?;
        return (a <= b).then_some(OccurrenceSpec::Range(a, b));
    }
    s.parse::<u64>().ok().map(OccurrenceSpec::Only)
}

pub(crate) fn parse_skip_rules(value: &str, warn_invalid: bool) -> Vec<SkipRule> {
    let mut rules = Vec::new();
    for line in value.lines() {
        let line = line.split('#').next().unwrap_or("");
        for token in line.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';')) {
            if token.is_empty() {
                continue;
            }
            let (hash_part, spec) = match token.split_once('@') {
                Some((h, occ)) => match parse_occurrence(occ) {
                    Some(spec) => (h, spec),
                    None => {
                        if warn_invalid {
                            tracing::warn!(
                                token,
                                "VICTORY_SKIP_PIPELINES invalid @occurrence (expected @n, @a-b, or @n+)"
                            );
                        }
                        continue;
                    }
                },
                None => (token, OccurrenceSpec::All),
            };
            let Some(hash) = parse_hex_hash(hash_part) else {
                if warn_invalid {
                    tracing::warn!(
                        token,
                        "VICTORY_SKIP_PIPELINES expects 16- or 32-digit hex hashes (with optional @n)"
                    );
                }
                continue;
            };
            rules.push(SkipRule { hash, spec });
        }
    }
    rules
}

fn load_skip_rules(env_value: Option<&str>, file_path: Option<&std::ffi::OsStr>) -> Vec<SkipRule> {
    let mut rules = env_value
        .map(|v| parse_skip_rules(v, true))
        .unwrap_or_default();
    if let Some(path) = file_path.filter(|p| !p.is_empty()) {
        match std::fs::read_to_string(path) {
            Ok(contents) => rules.extend(parse_skip_rules(&contents, false)),
            Err(error) => {
                tracing::warn!(
                    path = %path.to_string_lossy(),
                    %error,
                    "could not read VICTORY_SKIP_PIPELINES_FILE"
                );
            }
        }
    }
    rules
}

/// Tracks per-frame occurrence counts for matched skip rules.
#[derive(Default)]
pub(crate) struct SkipTracker {
    frame: u64,
    counts: HashMap<String, u64>,
}

impl SkipTracker {
    /// Checks whether a draw/dispatch with `(pipeline_key, stage_hashes)` in
    /// `frame` should be skipped under `rules`. Advances per-frame counters
    /// once per call for any matching rule hash.
    pub(crate) fn check(
        &mut self,
        rules: &[SkipRule],
        pipeline_key: &str,
        stage_hashes: &[&str],
        frame: u64,
    ) -> Option<String> {
        if rules.is_empty() {
            return None;
        }
        // Check if any rule matches before taking/updating per-frame state.
        let any_match = rules
            .iter()
            .any(|r| hash_matches(&r.hash, pipeline_key, stage_hashes));
        if !any_match {
            return None;
        }
        if self.frame != frame {
            self.frame = frame;
            self.counts.clear();
        }
        // Collect unique matching rule hashes so multiple rules for the same
        // hash (e.g. `abcd@1,abcd@4`) share one per-frame occurrence counter.
        let mut matched_occs: Vec<(&str, u64)> = Vec::new();
        for rule in rules {
            if !hash_matches(&rule.hash, pipeline_key, stage_hashes) {
                continue;
            }
            let occ = match matched_occs.iter().find(|&&(h, _)| h == rule.hash.as_str()) {
                Some(&(_, occ)) => occ,
                None => {
                    let entry = self.counts.entry(rule.hash.clone()).or_insert(0);
                    let occ = *entry;
                    *entry += 1;
                    matched_occs.push((rule.hash.as_str(), occ));
                    occ
                }
            };
            if rule.spec.matches(occ) {
                return Some(match rule.spec {
                    OccurrenceSpec::All => format!("skipped shader/pipeline {}", rule.hash),
                    _ => format!(
                        "skipped shader/pipeline {} {} (occ {occ} frame {frame})",
                        rule.hash,
                        rule.spec.describe()
                    ),
                });
            }
        }
        None
    }
}

fn active_skip_rules() -> &'static [SkipRule] {
    static RULES: OnceLock<Vec<SkipRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let env_value = std::env::var("VICTORY_SKIP_PIPELINES").ok();
        let file_path =
            std::env::var_os("VICTORY_SKIP_PIPELINES_FILE").filter(|p| !p.is_empty());
        let rules = load_skip_rules(env_value.as_deref(), file_path.as_deref());
        if !rules.is_empty() {
            let summary: Vec<String> = rules
                .iter()
                .take(16)
                .map(|r| match r.spec {
                    OccurrenceSpec::All => r.hash.clone(),
                    _ => format!("{}{}", r.hash, r.spec.describe()),
                })
                .collect();
            tracing::info!(
                count = rules.len(),
                rules = ?summary,
                "VICTORY_SKIP_PIPELINES active (release bisect)"
            );
        }
        rules
    })
}

/// Checks `VICTORY_SKIP_PIPELINES` (and `_FILE`) for a draw/dispatch call.
/// Returns `Some(reason)` when the draw should be skipped.
pub(crate) fn check_skip(
    pipeline_key: &str,
    stage_hashes: &[&str],
    frame: u64,
) -> Option<String> {
    let rules = active_skip_rules();
    if rules.is_empty() {
        return None;
    }
    static TRACKER: Mutex<Option<SkipTracker>> = Mutex::new(None);
    let mut guard = TRACKER.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(SkipTracker::default)
        .check(rules, pipeline_key, stage_hashes, frame)
}

// ---------------------------------------------------------------------------
// 4. Scoped CULL_NONE (`VICTORY_CULL_NONE`, `VICTORY_CULL_NONE_ONLY`) and
//    winding flip (`VICTORY_FLIP_FRONT_FACE`)
// ---------------------------------------------------------------------------

/// Console `D3D12_PRIMITIVE_TOPOLOGY_TYPE` value for Xbox `RECTLIST`
/// (`DI_PT_RECTLIST`, lowered to triangles via `rect_list_gs` or CPU
/// `expand_rects`). Console hardware never face-culls rect lists.
pub(crate) const PSO_TOPOLOGY_RECTANGLES: i32 = 19;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CullNoneMode {
    /// Keep the title's `RasterizerState.CullMode` on every pipeline.
    Off,
    /// Force `D3D12_CULL_MODE_NONE` only on console `RECTLIST` graphics
    /// pipelines (`!is_mesh && pso_topology == 19`).
    RectList,
    /// Force `D3D12_CULL_MODE_NONE` on all graphics and mesh pipelines
    /// (legacy `VICTORY_CULL_NONE=1`).
    All,
}

impl CullNoneMode {
    pub(crate) fn applies_to(self, is_mesh: bool, pso_topology: i32) -> bool {
        match self {
            Self::Off => false,
            Self::RectList => !is_mesh && pso_topology == PSO_TOPOLOGY_RECTANGLES,
            Self::All => true,
        }
    }
}

/// Parses `VICTORY_CULL_NONE`. Returns `Err(trimmed)` on unrecognized tokens.
pub(crate) fn parse_cull_none_mode(raw: Option<&str>) -> Result<CullNoneMode, &str> {
    let Some(s) = raw.map(str::trim) else {
        return Ok(CullNoneMode::Off);
    };
    if s.is_empty()
        || s == "0"
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("none")
    {
        return Ok(CullNoneMode::Off);
    }
    if s.eq_ignore_ascii_case("rectlist")
        || s.eq_ignore_ascii_case("rect")
        || s.eq_ignore_ascii_case("rects")
    {
        return Ok(CullNoneMode::RectList);
    }
    if s == "1"
        || s.eq_ignore_ascii_case("all")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
    {
        return Ok(CullNoneMode::All);
    }
    Err(s)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CullNonePolicy {
    /// `VICTORY_CULL_NONE_ONLY` is unset/empty: defer to `VICTORY_CULL_NONE`.
    Default,
    /// `VICTORY_CULL_NONE_ONLY` is set: apply CULL_NONE exclusively to these
    /// 16- or 32-hex hashes (an empty set when `"none"` disables CULL_NONE for
    /// every pipeline regardless of `VICTORY_CULL_NONE`).
    Only(HashSet<String>),
}

pub(crate) fn parse_cull_none_only(raw: Option<&str>) -> CullNonePolicy {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return CullNonePolicy::Default;
    };
    if raw.eq_ignore_ascii_case("none") {
        return CullNonePolicy::Only(HashSet::new());
    }
    let mut set = HashSet::new();
    for token in raw.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';')) {
        if token.is_empty() {
            continue;
        }
        if let Some(h) = parse_hex_hash(token) {
            set.insert(h);
        } else {
            tracing::warn!(
                token,
                "VICTORY_CULL_NONE_ONLY expects 16- or 32-digit hex hashes (or 'none')"
            );
        }
    }
    CullNonePolicy::Only(set)
}

pub(crate) fn cull_none_applies_with(
    policy: &CullNonePolicy,
    global_cull_none: bool,
    pipeline_key: &str,
    stage_hashes: &[&str],
) -> bool {
    match policy {
        CullNonePolicy::Default => global_cull_none,
        CullNonePolicy::Only(set) => set
            .iter()
            .any(|h| hash_matches(h, pipeline_key, stage_hashes)),
    }
}

pub(crate) fn cull_none_only_policy() -> &'static CullNonePolicy {
    static POLICY: OnceLock<CullNonePolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let raw = std::env::var("VICTORY_CULL_NONE_ONLY").ok();
        let p = parse_cull_none_only(raw.as_deref());
        if let CullNonePolicy::Only(ref set) = p {
            let mut sorted: Vec<&str> = set.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            tracing::info!(
                count = sorted.len(),
                hashes = ?sorted,
                "VICTORY_CULL_NONE_ONLY active: forcing D3D12_CULL_MODE_NONE only on listed pipelines/shaders"
            );
        }
        p
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FlipFrontFacePolicy {
    /// Default: keep the title's `FrontCounterClockwise`.
    Off,
    /// Invert `FrontCounterClockwise` on every graphics and mesh pipeline.
    All,
    /// Invert `FrontCounterClockwise` only on mesh (`MS` / `MS+PS`) pipelines.
    Mesh,
    /// Invert `FrontCounterClockwise` only on vertex (`VS` / `VS+PS`) pipelines.
    Vertex,
    /// Invert `FrontCounterClockwise` only on listed 16- or 32-hex hashes.
    Only(HashSet<String>),
}

pub(crate) fn parse_flip_front_face(raw: Option<&str>) -> FlipFrontFacePolicy {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return FlipFrontFacePolicy::Off;
    };
    if s == "0"
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("none")
    {
        return FlipFrontFacePolicy::Off;
    }
    if s == "1"
        || s.eq_ignore_ascii_case("all")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("true")
    {
        return FlipFrontFacePolicy::All;
    }
    if s.eq_ignore_ascii_case("mesh") || s.eq_ignore_ascii_case("ms") {
        return FlipFrontFacePolicy::Mesh;
    }
    if s.eq_ignore_ascii_case("vertex") || s.eq_ignore_ascii_case("vs") {
        return FlipFrontFacePolicy::Vertex;
    }
    let mut set = HashSet::new();
    for token in s.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';')) {
        if token.is_empty() {
            continue;
        }
        if let Some(h) = parse_hex_hash(token) {
            set.insert(h);
        } else {
            tracing::warn!(
                token,
                "VICTORY_FLIP_FRONT_FACE expects 0|1|mesh|vertex or 16-/32-digit hex hashes"
            );
        }
    }
    if set.is_empty() {
        FlipFrontFacePolicy::Off
    } else {
        FlipFrontFacePolicy::Only(set)
    }
}

pub(crate) fn flip_front_face_applies_with(
    policy: &FlipFrontFacePolicy,
    is_mesh: bool,
    pipeline_key: &str,
    stage_hashes: &[&str],
) -> bool {
    match policy {
        FlipFrontFacePolicy::Off => false,
        FlipFrontFacePolicy::All => true,
        FlipFrontFacePolicy::Mesh => is_mesh,
        FlipFrontFacePolicy::Vertex => !is_mesh,
        FlipFrontFacePolicy::Only(set) => set
            .iter()
            .any(|h| hash_matches(h, pipeline_key, stage_hashes)),
    }
}

pub(crate) fn flip_front_face_policy() -> &'static FlipFrontFacePolicy {
    static POLICY: OnceLock<FlipFrontFacePolicy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let raw = std::env::var("VICTORY_FLIP_FRONT_FACE").ok();
        let p = parse_flip_front_face(raw.as_deref());
        if p != FlipFrontFacePolicy::Off {
            tracing::info!(
                policy = ?p,
                "VICTORY_FLIP_FRONT_FACE active: inverting FrontCounterClockwise on matching pipelines"
            );
        }
        p
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RasterOverrides {
    pub(crate) disable_cull: bool,
    pub(crate) flip_front_face: bool,
}

impl RasterOverrides {
    /// Appends pipeline-library cache-key suffixes so overridden PSOs never
    /// alias unmodified PSOs in `host-pipelines.bin`.
    pub(crate) fn append_cache_suffix(self, state: &mut String) {
        if self.disable_cull {
            state.push_str("+cull0");
        }
        if self.flip_front_face {
            state.push_str("+flipff");
        }
    }
}

pub(crate) fn resolve_raster_overrides(
    cull_mode: CullNoneMode,
    cull_only: &CullNonePolicy,
    flip_policy: &FlipFrontFacePolicy,
    is_mesh: bool,
    pso_topology: i32,
    pipeline_key: &str,
    stage_hashes: &[&str],
) -> RasterOverrides {
    let default_disable_cull = cull_mode.applies_to(is_mesh, pso_topology);
    let disable_cull =
        cull_none_applies_with(cull_only, default_disable_cull, pipeline_key, stage_hashes);
    let flip_front_face =
        flip_front_face_applies_with(flip_policy, is_mesh, pipeline_key, stage_hashes);
    RasterOverrides {
        disable_cull,
        flip_front_face,
    }
}

pub(crate) fn raster_overrides(
    cull_mode: CullNoneMode,
    is_mesh: bool,
    pso_topology: i32,
    pipeline_key: &str,
    stage_hashes: &[&str],
) -> RasterOverrides {
    resolve_raster_overrides(
        cull_mode,
        cull_none_only_policy(),
        flip_front_face_policy(),
        is_mesh,
        pso_topology,
        pipeline_key,
        stage_hashes,
    )
}

// ---------------------------------------------------------------------------
// 5. Shader DXIL override (`VICTORY_SHADER_OVERRIDE_DIR`)
// ---------------------------------------------------------------------------

/// Looks up an override DXIL file in `dir` for `(hash, stage)`.
/// Search priority:
/// 1. `<hash>.<stage>.dxil`
/// 2. `<hash>.dxil`
/// 3. `<hash>.<stage>`
/// 4. `<hash>`
pub(crate) fn load_shader_override_from_dir(
    dir: &Path,
    hash: &str,
    stage: &str,
) -> Option<(PathBuf, Vec<u8>)> {
    let hash = hash.to_ascii_lowercase();
    let candidates = [
        format!("{hash}.{stage}.dxil"),
        format!("{hash}.dxil"),
        format!("{hash}.{stage}"),
        hash,
    ];
    for name in candidates {
        let path = dir.join(&name);
        if !path.is_file() {
            continue;
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => return Some((path, bytes)),
            Ok(_) => {
                tracing::warn!(
                    path = %path.display(),
                    "VICTORY_SHADER_OVERRIDE_DIR: override file is empty; ignored"
                );
            }
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "VICTORY_SHADER_OVERRIDE_DIR: could not read override file; ignored"
                );
            }
        }
    }
    None
}

/// Checks `VICTORY_SHADER_OVERRIDE_DIR` for a replacement DXIL binary for
/// `(hash, stage)`. Returns `None` with zero filesystem I/O when unset.
pub(crate) fn load_shader_override(hash: &str, stage: &str) -> Option<(PathBuf, Vec<u8>)> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    let dir = DIR
        .get_or_init(|| {
            let raw = std::env::var_os("VICTORY_SHADER_OVERRIDE_DIR")?;
            if raw.is_empty() {
                return None;
            }
            let path = PathBuf::from(raw);
            if path.is_dir() {
                tracing::info!(
                    dir = %path.display(),
                    "VICTORY_SHADER_OVERRIDE_DIR active: loading matching DXIL overrides"
                );
                Some(path)
            } else {
                tracing::warn!(
                    dir = %path.display(),
                    "VICTORY_SHADER_OVERRIDE_DIR does not exist or is not a directory; ignored"
                );
                None
            }
        })
        .as_ref()?;
    load_shader_override_from_dir(dir, hash, stage)
}

// ---------------------------------------------------------------------------
// 5b. Release-enabled PSO SetName (`VICTORY_PSO_NAMES=1`)
// ---------------------------------------------------------------------------

/// Parses `VICTORY_PSO_NAMES` (`"1"` enables PSO `SetName` in release builds).
pub(crate) fn parse_pso_names(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| v == "1")
}

/// Formats a pipeline's debug/cardmeter label in the original
/// `[stage hash, ...]` form (for example `[compute 495c6013589afd60]`),
/// matching `vk-pipestats/summarize.py` and `cardmeter.rs`.
pub(crate) fn format_pso_name<'a>(
    stages: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> String {
    let mut out = String::from("[");
    for (i, (stage, hash)) in stages.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{stage} {hash}");
    }
    out.push(']');
    out
}

#[cfg(windows)]
pub(crate) fn pso_names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_pso_names(std::env::var("VICTORY_PSO_NAMES").ok().as_deref());
        if on {
            tracing::info!("VICTORY_PSO_NAMES=1 active: naming host PSOs via ID3D12Object::SetName");
        }
        on
    })
}

/// Names a host PSO when `VICTORY_PSO_NAMES=1` (release or diagnostics) or
/// `VICTORY_D3D12_DRED` (diagnostics) is enabled.
#[cfg(windows)]
pub(crate) fn name_pso(object: &impl windows::core::Interface, text: impl FnOnce() -> String) {
    if (pso_names_on() || crate::host::dred_on())
        && let Ok(object) = object.cast::<windows::Win32::Graphics::Direct3D12::ID3D12Object>()
    {
        // SAFETY: a plain `SetName` call on a live host PSO.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

// ---------------------------------------------------------------------------
// 6. Pipeline metadata & shot record types (platform-independent)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct StageMeta {
    pub(crate) stage: &'static str,
    pub(crate) hash: String,
    pub(crate) name: Option<String>,
    pub(crate) overridden: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RasterMeta {
    pub(crate) cull_mode: i32,
    pub(crate) effective_cull_mode: i32,
    pub(crate) front_ccw: bool,
    pub(crate) effective_front_ccw: bool,
    pub(crate) cull_none_applied: bool,
    pub(crate) front_face_flipped: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PipelineMeta {
    pub(crate) pipeline_hash: String,
    pub(crate) stages: Vec<StageMeta>,
    pub(crate) compute: bool,
    pub(crate) pso_topology: i32,
    pub(crate) rt_formats: Vec<i32>,
    pub(crate) dsv_format: i32,
    pub(crate) raster: Option<RasterMeta>,
}

#[derive(Debug, Clone)]
pub(crate) enum DirectArgs {
    Draw {
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    },
    DispatchMesh {
        groups_x: u32,
    },
    Dispatch {
        groups: [u32; 3],
    },
}

#[derive(Debug, Clone)]
pub(crate) struct IndirectArgs {
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) max: u32,
    pub(crate) args_va: u64,
    pub(crate) count_va: Option<u64>,
    /// `(slot_index, word_count)` into the shot frame's clamped-args readback slab.
    pub(crate) clamped_slot: Option<(u32, u8)>,
    /// Populated at save time from the readback slab.
    pub(crate) clamped_args: Option<Vec<u32>>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TargetInfo {
    pub(crate) resource: usize,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) format: i32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DepthInfo {
    pub(crate) resource: usize,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) format: i32,
    pub(crate) state: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct VbRange {
    pub(crate) slot: u32,
    pub(crate) va: u64,
    pub(crate) size: u32,
    pub(crate) stride: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct IbRange {
    pub(crate) va: u64,
    pub(crate) size: u32,
    pub(crate) format: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct UavRange {
    pub(crate) kind: &'static str,
    pub(crate) stage: &'static str,
    pub(crate) slot: u8,
    pub(crate) offset_dwords: u32,
    pub(crate) va: u64,
    pub(crate) size: u64,
    pub(crate) resource: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct DrawRecord {
    pub(crate) draw_index: u32,
    pub(crate) pipe_occ: u32,
    pub(crate) list: usize,
    pub(crate) thread: u32,
    pub(crate) op: &'static str,
    pub(crate) pipeline_hash: String,
    pub(crate) stages: Vec<StageMeta>,
    pub(crate) ia_topology: u32,
    pub(crate) pso_topology: i32,
    pub(crate) direct: Option<DirectArgs>,
    pub(crate) indirect: Option<IndirectArgs>,
    pub(crate) targets: Vec<TargetInfo>,
    pub(crate) pso_rt_formats: Vec<i32>,
    pub(crate) depth: Option<DepthInfo>,
    pub(crate) pso_dsv_format: i32,
    pub(crate) viewports: Vec<[f32; 6]>,
    pub(crate) scissors: Vec<[i32; 4]>,
    pub(crate) raster: Option<RasterMeta>,
    pub(crate) vertex_buffers: Vec<VbRange>,
    pub(crate) index_buffer: Option<IbRange>,
    pub(crate) uav_ranges: Vec<UavRange>,
    pub(crate) rt_snap: Option<String>,
}

pub(crate) fn cull_mode_name(mode: i32) -> &'static str {
    match mode {
        1 => "NONE",
        2 => "FRONT",
        3 => "BACK",
        _ => "UNKNOWN",
    }
}

pub(crate) fn pso_topology_name(topo: i32) -> &'static str {
    match topo {
        0 => "UNDEFINED",
        1 => "POINT",
        2 => "LINE",
        3 => "TRIANGLE",
        4 => "PATCH",
        19 => "RECTLIST",
        32 => "QUADLIST",
        _ => "OTHER",
    }
}

pub(crate) fn ia_topology_name(topo: u32) -> &'static str {
    match topo {
        0 => "UNDEFINED",
        1 => "POINTLIST",
        2 => "LINELIST",
        3 => "LINESTRIP",
        4 => "TRIANGLELIST",
        5 => "TRIANGLESTRIP",
        6 => "TRIANGLEFAN",
        10 => "LINELIST_ADJ",
        11 => "LINESTRIP_ADJ",
        12 => "TRIANGLELIST_ADJ",
        13 => "TRIANGLESTRIP_ADJ",
        19 => "RECTLIST",
        21 => "LINELOOP",
        32 => "QUADLIST",
        33 => "QUADSTRIP",
        _ => "OTHER",
    }
}

pub(crate) fn indirect_kind_name(kind: u32) -> &'static str {
    match kind {
        0 => "draw",
        1 => "indexed",
        2 => "dispatch",
        10 => "mesh",
        _ => "other",
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f32(out: &mut String, v: f32) {
    if v.is_finite() {
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

impl DrawRecord {
    /// Serializes this draw record as one compact JSON object line (`draws.jsonl`).
    pub(crate) fn to_json_line(&self) -> String {
        let mut s = String::with_capacity(512);
        let _ = write!(
            s,
            "{{\"draw_index\":{},\"pipe_occ\":{},\"op\":",
            self.draw_index, self.pipe_occ
        );
        push_json_str(&mut s, self.op);
        let _ = write!(
            s,
            ",\"list\":\"{:#x}\",\"thread\":{},\"pipeline_hash\":",
            self.list, self.thread
        );
        push_json_str(&mut s, &self.pipeline_hash);

        s.push_str(",\"stages\":[");
        for (i, st) in self.stages.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"stage\":");
            push_json_str(&mut s, st.stage);
            s.push_str(",\"hash\":");
            push_json_str(&mut s, &st.hash);
            s.push_str(",\"name\":");
            match &st.name {
                Some(n) => push_json_str(&mut s, n),
                None => s.push_str("null"),
            }
            let _ = write!(s, ",\"overridden\":{}}}", st.overridden);
        }
        s.push(']');

        let _ = write!(
            s,
            ",\"topology\":{{\"ia\":{},\"ia_name\":",
            self.ia_topology
        );
        push_json_str(&mut s, ia_topology_name(self.ia_topology));
        let _ = write!(s, ",\"pso\":{},\"pso_name\":", self.pso_topology);
        push_json_str(&mut s, pso_topology_name(self.pso_topology));
        s.push('}');

        s.push_str(",\"direct\":");
        match &self.direct {
            None => s.push_str("null"),
            Some(DirectArgs::Draw {
                vertices,
                instances,
                first,
                first_instance,
            }) => {
                let _ = write!(
                    s,
                    "{{\"vertices\":{vertices},\"instances\":{instances},\"first\":{first},\"first_instance\":{first_instance}}}"
                );
            }
            Some(DirectArgs::DrawIndexed {
                indices,
                instances,
                first,
                base,
                first_instance,
            }) => {
                let _ = write!(
                    s,
                    "{{\"indices\":{indices},\"instances\":{instances},\"first\":{first},\"base\":{base},\"first_instance\":{first_instance}}}"
                );
            }
            Some(DirectArgs::DispatchMesh { groups_x }) => {
                let _ = write!(s, "{{\"groups\":[{groups_x},1,1]}}");
            }
            Some(DirectArgs::Dispatch { groups: [x, y, z] }) => {
                let _ = write!(s, "{{\"groups\":[{x},{y},{z}]}}");
            }
        }

        s.push_str(",\"indirect\":");
        match &self.indirect {
            None => s.push_str("null"),
            Some(ind) => {
                let _ = write!(s, "{{\"kind\":{},\"kind_name\":", ind.kind);
                push_json_str(&mut s, indirect_kind_name(ind.kind));
                let _ = write!(
                    s,
                    ",\"stride\":{},\"max\":{},\"args_va\":\"{:#x}\",\"count_va\":",
                    ind.stride, ind.max, ind.args_va
                );
                match ind.count_va {
                    Some(va) => {
                        let _ = write!(s, "\"{va:#x}\"");
                    }
                    None => s.push_str("null"),
                }
                s.push_str(",\"clamped_args\":");
                match &ind.clamped_args {
                    None => s.push_str("null"),
                    Some(words) => {
                        s.push('[');
                        for (i, &w) in words.iter().enumerate() {
                            if i > 0 {
                                s.push(',');
                            }
                            let _ = write!(s, "{w}");
                        }
                        s.push(']');
                    }
                }
                s.push('}');
            }
        }

        s.push_str(",\"targets\":[");
        for (i, t) in self.targets.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"resource\":\"{:#x}\",\"width\":{},\"height\":{},\"format\":{}}}",
                t.resource, t.width, t.height, t.format
            );
        }
        s.push_str("],\"pso_rt_formats\":[");
        for (i, &f) in self.pso_rt_formats.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{f}");
        }
        s.push(']');

        s.push_str(",\"depth\":");
        match &self.depth {
            None => s.push_str("null"),
            Some(d) => {
                let _ = write!(
                    s,
                    "{{\"resource\":\"{:#x}\",\"width\":{},\"height\":{},\"format\":{},\"state\":",
                    d.resource, d.width, d.height, d.format
                );
                push_json_str(&mut s, d.state);
                s.push('}');
            }
        }
        let _ = write!(s, ",\"pso_dsv_format\":{}", self.pso_dsv_format);

        s.push_str(",\"viewports\":[");
        for (i, vp) in self.viewports.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('[');
            for (j, &v) in vp.iter().enumerate() {
                if j > 0 {
                    s.push(',');
                }
                push_json_f32(&mut s, v);
            }
            s.push(']');
        }
        s.push_str("],\"scissors\":[");
        for (i, sc) in self.scissors.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "[{},{},{},{}]", sc[0], sc[1], sc[2], sc[3]);
        }
        s.push(']');

        s.push_str(",\"raster\":");
        match &self.raster {
            None => s.push_str("null"),
            Some(r) => {
                let _ = write!(s, "{{\"cull_mode\":{},\"cull_name\":", r.cull_mode);
                push_json_str(&mut s, cull_mode_name(r.cull_mode));
                let _ = write!(
                    s,
                    ",\"effective_cull_mode\":{},\"effective_cull_name\":",
                    r.effective_cull_mode
                );
                push_json_str(&mut s, cull_mode_name(r.effective_cull_mode));
                let _ = write!(
                    s,
                    ",\"front_ccw\":{},\"effective_front_ccw\":{},\"cull_none_applied\":{},\"front_face_flipped\":{}}}",
                    r.front_ccw, r.effective_front_ccw, r.cull_none_applied, r.front_face_flipped
                );
            }
        }

        s.push_str(",\"vertex_buffers\":[");
        for (i, vb) in self.vertex_buffers.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(
                s,
                "{{\"slot\":{},\"va\":\"{:#x}\",\"size\":{},\"stride\":{}}}",
                vb.slot, vb.va, vb.size, vb.stride
            );
        }
        s.push_str("],\"index_buffer\":");
        match &self.index_buffer {
            None => s.push_str("null"),
            Some(ib) => {
                let _ = write!(
                    s,
                    "{{\"va\":\"{:#x}\",\"size\":{},\"format\":{}}}",
                    ib.va, ib.size, ib.format
                );
            }
        }

        s.push_str(",\"uav_ranges\":[");
        for (i, u) in self.uav_ranges.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"kind\":");
            push_json_str(&mut s, u.kind);
            s.push_str(",\"stage\":");
            push_json_str(&mut s, u.stage);
            let _ = write!(
                s,
                ",\"slot\":{},\"offset_dwords\":{},\"va\":\"{:#x}\",\"size\":{},\"resource\":\"{:#x}\"}}",
                u.slot, u.offset_dwords, u.va, u.size, u.resource
            );
        }
        s.push_str("],\"rt_snap\":");
        match &self.rt_snap {
            Some(name) => push_json_str(&mut s, name),
            None => s.push_str("null"),
        }
        s.push('}');
        s
    }

    /// Formats a human-readable single-line TSV summary for `events.txt`.
    pub(crate) fn to_event_line(&self) -> String {
        let mut stages = String::new();
        for (i, st) in self.stages.iter().enumerate() {
            if i > 0 {
                stages.push('+');
            }
            let _ = write!(stages, "{}:{}", st.stage, st.hash);
            if let Some(ref name) = st.name {
                let _ = write!(stages, "({name})");
            }
            if st.overridden {
                stages.push_str("[OVR]");
            }
        }
        let args = match (&self.direct, &self.indirect) {
            (_, Some(ind)) => format!(
                "ind={} max={} va={:#x} clamped={:?}",
                indirect_kind_name(ind.kind),
                ind.max,
                ind.args_va,
                ind.clamped_args
            ),
            (Some(DirectArgs::Draw { vertices, instances, .. }), None) => {
                format!("v={vertices}x{instances}")
            }
            (Some(DirectArgs::DrawIndexed { indices, instances, .. }), None) => {
                format!("i={indices}x{instances}")
            }
            (Some(DirectArgs::DispatchMesh { groups_x }), None) => format!("mg={groups_x}"),
            (Some(DirectArgs::Dispatch { groups: [x, y, z] }), None) => {
                format!("g={x}x{y}x{z}")
            }
            (None, None) => "-".to_owned(),
        };
        let raster = match &self.raster {
            Some(r) if r.front_face_flipped => format!(
                "cull={}->{} ccw={}->{} ovr={} flip=true",
                cull_mode_name(r.cull_mode),
                cull_mode_name(r.effective_cull_mode),
                r.front_ccw,
                r.effective_front_ccw,
                r.cull_none_applied
            ),
            Some(r) => format!(
                "cull={}->{} ccw={} ovr={}",
                cull_mode_name(r.cull_mode),
                cull_mode_name(r.effective_cull_mode),
                r.front_ccw,
                r.cull_none_applied
            ),
            None => "compute".to_owned(),
        };
        let vp = self.viewports.first().map_or_else(
            || "-".to_owned(),
            |v| format!("{:.0},{:.0},{:.0}x{:.0}", v[0], v[1], v[2], v[3]),
        );
        let sc = self.scissors.first().map_or_else(
            || "-".to_owned(),
            |r| format!("{},{},{},{}", r[0], r[1], r[2], r[3]),
        );
        let rts: Vec<String> = self
            .targets
            .iter()
            .map(|t| format!("{}x{}f{}", t.width, t.height, t.format))
            .collect();
        let dsv = self.depth.map_or_else(
            || format!("pso_f{}", self.pso_dsv_format),
            |d| format!("{}x{}f{}({})", d.width, d.height, d.format, d.state),
        );
        format!(
            "{}\t{:#x}\t{}\t{}@{}\t{}\t{}\t{}/{}\t{}\t{}\tvp={}\tsc={}\trts={:?}\tdsv={}\tvb={}\tuav={}",
            self.draw_index,
            self.list,
            self.thread,
            &self.pipeline_hash[..self.pipeline_hash.len().min(16)],
            self.pipe_occ,
            self.op,
            stages,
            ia_topology_name(self.ia_topology),
            pso_topology_name(self.pso_topology),
            args,
            raster,
            vp,
            sc,
            rts,
            dsv,
            self.vertex_buffers.len(),
            self.uav_ranges.len()
        )
    }
}

// ---------------------------------------------------------------------------
// 7. Shot trigger parsing (`VICTORY_SHOT_AT`) & targets config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ShotTrigger {
    /// Capture once process elapsed seconds reaches `secs`.
    Seconds(f64),
    /// Capture presented frame `frame` (prefix `f<N>`).
    Frame(u64),
    /// Capture `offset` frames after the first >=500-draw frame (prefix `w<N>`).
    WorldFrame(u64),
}

pub(crate) fn parse_shot_at(raw: &str) -> Vec<ShotTrigger> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some(rest) = t.strip_prefix('f').or_else(|| t.strip_prefix('F')) {
            if let Ok(n) = rest.parse::<u64>() {
                out.push(ShotTrigger::Frame(n));
            } else {
                tracing::warn!(token = t, "VICTORY_SHOT_AT: invalid frame trigger");
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix('w').or_else(|| t.strip_prefix('W')) {
            if let Ok(n) = rest.parse::<u64>() {
                out.push(ShotTrigger::WorldFrame(n));
            } else {
                tracing::warn!(token = t, "VICTORY_SHOT_AT: invalid world-frame trigger");
            }
            continue;
        }
        let num = t.strip_suffix('s').or_else(|| t.strip_suffix('S')).unwrap_or(t);
        if let Ok(secs) = num.parse::<f64>()
            && secs.is_finite()
            && secs >= 0.0
        {
            out.push(ShotTrigger::Seconds(secs));
        } else {
            tracing::warn!(
                token = t,
                "VICTORY_SHOT_AT expects <seconds>, f<frame>, or w<world_offset>"
            );
        }
    }
    out
}

/// Evaluates parsed `VICTORY_SHOT_AT` triggers, ensuring each fires at most once.
#[derive(Debug, Default)]
pub(crate) struct TriggerState {
    triggers: Vec<ShotTrigger>,
    fired: Vec<bool>,
}

impl TriggerState {
    pub(crate) fn new(triggers: Vec<ShotTrigger>) -> Self {
        let len = triggers.len();
        Self {
            triggers,
            fired: vec![false; len],
        }
    }

    pub(crate) fn check(
        &mut self,
        next_frame: u64,
        elapsed_secs: f64,
        world_frame: Option<u64>,
    ) -> Option<String> {
        for (i, trig) in self.triggers.iter().enumerate() {
            if self.fired[i] {
                continue;
            }
            let hit = match *trig {
                ShotTrigger::Seconds(secs) => elapsed_secs >= secs,
                ShotTrigger::Frame(target) => next_frame == target,
                ShotTrigger::WorldFrame(offset) => {
                    world_frame.is_some_and(|w| next_frame.checked_sub(w) == Some(offset))
                }
            };
            if hit {
                self.fired[i] = true;
                return Some(match *trig {
                    ShotTrigger::Seconds(secs) => {
                        format!("elapsed {elapsed_secs:.2}s >= {secs}s (VICTORY_SHOT_AT)")
                    }
                    ShotTrigger::Frame(target) => format!("frame f{target} (VICTORY_SHOT_AT)"),
                    ShotTrigger::WorldFrame(offset) => {
                        format!("world frame +{offset} (VICTORY_SHOT_AT)")
                    }
                });
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TargetsConfig {
    /// 0 = disabled, 1 = every colour-target draw, N = every Nth draw.
    pub(crate) every: u32,
    /// Hard cap on snapshots captured in one shot frame.
    pub(crate) max_snaps: u32,
    /// Maximum readback memory in MiB for snapshots.
    pub(crate) max_mb: u64,
}

pub(crate) fn parse_targets_config(
    raw_targets: Option<&str>,
    raw_max: Option<&str>,
    raw_mb: Option<&str>,
) -> TargetsConfig {
    let every = match raw_targets.map(str::trim) {
        None | Some("") | Some("0") | Some("false") | Some("off") => 0,
        Some("1") | Some("true") | Some("on") => 1,
        Some(other) => other.parse::<u32>().unwrap_or(0),
    };
    let max_snaps = raw_max
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(300)
        .min(1000);
    let max_mb = raw_mb
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(512);
    TargetsConfig {
        every,
        max_snaps,
        max_mb,
    }
}

// ---------------------------------------------------------------------------
// 8. Standalone PNG encoder & DXGI format decoder (works in release builds)
// ---------------------------------------------------------------------------

pub(crate) fn shows_format(format: i32) -> bool {
    matches!(format, 1..=2 | 9..=16 | 19..=65 | 87..=93)
}

fn half_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// Decodes DXGI format rows into 8-bit RGBA pixels for RT snapshots.
pub(crate) fn to_rgba(
    format: u32,
    w: usize,
    h: usize,
    pitch: usize,
    rows: &[u8],
) -> Option<Vec<u8>> {
    if w == 0 || h == 0 || rows.len() < pitch.saturating_mul(h.saturating_sub(1)) {
        return None;
    }
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| rows.get(y * pitch + x * n..y * pitch + (x + 1) * n);
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| {
        u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]))
    };
    if matches!(format, 27..=32) {
        for y in 0..h {
            for x in 0..w {
                let p = px(x, y, 4)?;
                out.extend([p[0], p[1], p[2], 255]);
            }
        }
        return Some(out);
    }
    if matches!(format, 87 | 88 | 90..=93) {
        for y in 0..h {
            for x in 0..w {
                let p = px(x, y, 4)?;
                out.extend([p[2], p[1], p[0], 255]);
            }
        }
        return Some(out);
    }
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        23..=25 | 89 => (
            4,
            Box::new(move |b| {
                let v = u32_at(b, 0);
                [
                    (v & 0x3ff) as f32,
                    ((v >> 10) & 0x3ff) as f32,
                    ((v >> 20) & 0x3ff) as f32,
                ]
            }),
        ),
        26 => (
            4,
            Box::new(move |b| {
                let v = u32_at(b, 0);
                [
                    small_float(v & 0x7ff, 6),
                    small_float((v >> 11) & 0x7ff, 6),
                    small_float(v >> 22, 5),
                ]
            }),
        ),
        9..=10 => (
            8,
            Box::new(move |b| {
                [
                    half_to_f32(u16_at(b, 0)),
                    half_to_f32(u16_at(b, 1)),
                    half_to_f32(u16_at(b, 2)),
                ]
            }),
        ),
        11..=14 => (
            8,
            Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i)))),
        ),
        33..=34 => (
            4,
            Box::new(move |b| [half_to_f32(u16_at(b, 0)), half_to_f32(u16_at(b, 1)), 0.0]),
        ),
        1..=2 => (
            16,
            Box::new(move |b| [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))),
        ),
        15..=16 => (
            8,
            Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0]),
        ),
        35..=38 => (
            4,
            Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0]),
        ),
        48..=52 => (
            2,
            Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0]),
        ),
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half_to_f32(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let mut values = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            values.push(decode(px(x, y, n)?));
        }
    }
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

fn png_chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    png.extend(crc32(&png[start..]).to_be_bytes());
}

/// Encodes `raw` (PNG scanlines: 1 filter byte + `3 * width` RGB bytes per row)
/// into an 8-bit RGB PNG.
pub(crate) fn png_rgb(width: u32, height: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    png_chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    png_chunk(&mut png, b"IDAT", idat);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

// ---------------------------------------------------------------------------
// 9. Windows runtime shot capture (release-enabled, opt-in)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod runtime {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    use super::*;
    use crate::object::This;

    const IDLE: u8 = 0;
    const RECORDING: u8 = 1;
    const PENDING: u8 = 2;
    const SAVING: u8 = 3;

    static PHASE: AtomicU8 = AtomicU8::new(IDLE);
    static SHOT_ID: AtomicU32 = AtomicU32::new(0);
    static SUBMITTED: AtomicU32 = AtomicU32::new(0);
    static WORLD: AtomicU64 = AtomicU64::new(u64::MAX);

    const MAX_DRAWS: usize = 200_000;
    const FRAME_LISTS_DEFAULT: u32 = 20;
    const RESERVE_MB: u64 = 700;
    const INDIRECT_SLAB_SLOTS: u32 = 16_384;
    const INDIRECT_SLAB_STRIDE: u64 = 32;
    const INDIRECT_SLAB_BYTES: u64 = INDIRECT_SLAB_SLOTS as u64 * INDIRECT_SLAB_STRIDE;

    fn number_env(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
    }

    fn frame_lists() -> u32 {
        static LISTS: OnceLock<u32> = OnceLock::new();
        *LISTS.get_or_init(|| {
            number_env("VICTORY_SHOT_LISTS", u64::from(FRAME_LISTS_DEFAULT))
                .min(u64::from(u32::MAX)) as u32
        })
    }

    fn closing() -> bool {
        SUBMITTED.load(Relaxed) >= frame_lists()
    }

    fn targets_cfg() -> TargetsConfig {
        static CFG: OnceLock<TargetsConfig> = OnceLock::new();
        *CFG.get_or_init(|| {
            let cfg = parse_targets_config(
                std::env::var("VICTORY_SHOT_TARGETS").ok().as_deref(),
                std::env::var("VICTORY_SHOT_TARGETS_MAX").ok().as_deref(),
                std::env::var("VICTORY_SHOT_MB").ok().as_deref(),
            );
            if cfg.every > 0 {
                tracing::info!(
                    every = cfg.every,
                    max_snaps = cfg.max_snaps,
                    max_mb = cfg.max_mb,
                    "VICTORY_SHOT_TARGETS active: capturing colour target 0 snapshots during shot frames"
                );
            }
            cfg
        })
    }

    fn free_ram_mb() -> u64 {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        // SAFETY: plain zeroed Win32 struct with `dwLength` initialized.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: valid mutable pointer to sized struct.
        unsafe { GlobalMemoryStatusEx(&mut m) };
        m.ullAvailPhys >> 20
    }

    fn shot_folder() -> Option<&'static PathBuf> {
        static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
        FOLDER
            .get_or_init(|| {
                let explicit = std::env::var_os("VICTORY_SHOT").filter(|v| !v.is_empty());
                let has_at = std::env::var_os("VICTORY_SHOT_AT").is_some_and(|v| !v.is_empty());
                let folder = match (explicit, has_at) {
                    (Some(v), _) => PathBuf::from(v),
                    (None, true) => PathBuf::from(r"Z:\out\shot"),
                    (None, false) => return None,
                };
                if let Err(e) = std::fs::create_dir_all(&folder) {
                    tracing::warn!(
                        error = %e,
                        folder = %folder.display(),
                        "drawdebug: could not create shot folder; frame shots disabled"
                    );
                    return None;
                }
                tracing::info!(
                    folder = %folder.display(),
                    at = ?std::env::var("VICTORY_SHOT_AT").ok(),
                    "drawdebug shot capture active (VICTORY_SHOT / VICTORY_SHOT_AT)"
                );
                Some(folder)
            })
            .as_ref()
    }

    fn triggers() -> &'static Mutex<TriggerState> {
        static TRIGGERS: OnceLock<Mutex<TriggerState>> = OnceLock::new();
        TRIGGERS.get_or_init(|| {
            let raw = std::env::var("VICTORY_SHOT_AT").unwrap_or_default();
            Mutex::new(TriggerState::new(parse_shot_at(&raw)))
        })
    }

    fn hhmmss() -> u32 {
        let s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() % 86_400) as u32;
        (s / 3600) * 10_000 + (s / 60 % 60) * 100 + s % 60
    }

    struct RtSnap {
        draw_index: u32,
        name: String,
        buffer: ID3D12Resource,
        footprint: D3D12_SUBRESOURCE_FOOTPRINT,
        bytes: u64,
        resource: usize,
        width: u64,
        height: u32,
        format: i32,
    }

    struct Shot {
        id: u32,
        frame: u64,
        elapsed_secs: f64,
        why: String,
        began: u32,
        presents: u32,
        /// Per-list membership for this shot (`true` = active in frame,
        /// `false` = already submitted).
        list_marks: HashMap<usize, bool>,
        /// Monotonic draw index assigned under `SHOT` lock (prevents duplicate
        /// indices when multiple title threads record lists concurrently).
        next_draw_index: u32,
        /// Per-pipeline occurrence count within this shot frame.
        pipe_counts: HashMap<String, u32>,
        draws: Vec<DrawRecord>,
        /// Single readback slab for indirect clamped args (16,384 × 32 B = 512 KiB).
        indirect_slab: Option<ID3D12Resource>,
        next_indirect_slot: u32,
        indirect_dropped: u32,
        /// Optional per-draw RT snapshots (`VICTORY_SHOT_TARGETS`).
        rt_draw_seen: u32,
        rt_snaps_reserved: u32,
        rt_snaps: Vec<RtSnap>,
        rt_snaps_skipped_cap: u32,
        rt_snaps_skipped_budget: u32,
        rt_bytes: u64,
        rt_budget: u64,
        stopped: Option<(std::time::Instant, u64)>,
    }

    // SAFETY: D3D12 resources are free-threaded and guarded by `SHOT` mutex.
    unsafe impl Send for Shot {}

    static SHOT: Mutex<Option<Shot>> = Mutex::new(None);

    /// Fast hot-path check: one relaxed atomic load.
    #[inline]
    pub(crate) fn recording() -> bool {
        PHASE.load(Relaxed) == RECORDING
    }

    /// Called when `lists` are submitted on a queue while `recording()` is true.
    pub(crate) fn note_submit(lists: &[This]) {
        if !recording() {
            return;
        }
        let mut addrs = Vec::with_capacity(lists.len());
        for &l in lists {
            if let Some(h) = crate::list::host_list(l) {
                addrs.push(std::ptr::from_ref(h) as usize);
            }
        }
        if addrs.is_empty() {
            return;
        }
        let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shot) = guard.as_mut() else { return };
        let id = SHOT_ID.load(Relaxed);
        if shot.id != id {
            return;
        }
        let mut newly_submitted = 0u32;
        for addr in addrs {
            if let Some(active) = shot.list_marks.get_mut(&addr)
                && *active
            {
                *active = false;
                newly_submitted += 1;
            }
        }
        if newly_submitted > 0 {
            SUBMITTED.fetch_add(newly_submitted, Relaxed);
        }
    }

    fn alloc_readback_buffer(device: &ID3D12Device, width: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buf: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 readback buffer creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buf,
                )
                .ok()?;
        }
        buf
    }

    fn check_trigger(folder: &Path, frame: u64, elapsed_secs: f64) -> Option<String> {
        let world = WORLD.load(Relaxed);
        let world_opt = (world != u64::MAX).then_some(world);
        {
            let mut trig = triggers().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(why) = trig.check(frame + 1, elapsed_secs, world_opt) {
                return Some(why);
            }
        }
        if frame.is_multiple_of(4) {
            let take = folder.join("take");
            if take.exists() {
                return match std::fs::remove_file(&take) {
                    Ok(()) => Some("manual trigger (`take` file)".to_owned()),
                    Err(e) => {
                        static ONCE: std::sync::Once = std::sync::Once::new();
                        ONCE.call_once(|| {
                            tracing::warn!(error = %e, "drawdebug: could not remove `take` file");
                        });
                        None
                    }
                };
            }
        }
        None
    }

    fn arm(frame: u64, elapsed_secs: f64, why: String) {
        let cfg = targets_cfg();
        let rt_budget_mb = if cfg.every > 0 {
            let free = free_ram_mb();
            (free.saturating_sub(RESERVE_MB) / 2).min(cfg.max_mb)
        } else {
            0
        };
        let indirect_slab = crate::host::host()
            .and_then(|h| alloc_readback_buffer(&h.device, INDIRECT_SLAB_BYTES));
        SUBMITTED.store(0, Relaxed);
        let id = SHOT_ID.fetch_add(1, Relaxed) + 1;
        tracing::info!(
            frame,
            elapsed_s = format_args!("{elapsed_secs:.2}"),
            why = %why,
            indirect_slab = indirect_slab.is_some(),
            rt_targets_every = cfg.every,
            rt_budget_mb,
            "drawdebug: recording shot frame"
        );
        *SHOT.lock().unwrap_or_else(|e| e.into_inner()) = Some(Shot {
            id,
            frame,
            elapsed_secs,
            why,
            began: hhmmss(),
            presents: 0,
            list_marks: HashMap::new(),
            next_draw_index: 0,
            pipe_counts: HashMap::new(),
            draws: Vec::with_capacity(8192),
            indirect_slab,
            next_indirect_slot: 0,
            indirect_dropped: 0,
            rt_draw_seen: 0,
            rt_snaps_reserved: 0,
            rt_snaps: Vec::new(),
            rt_snaps_skipped_cap: 0,
            rt_snaps_skipped_budget: 0,
            rt_bytes: 0,
            rt_budget: rt_budget_mb << 20,
            stopped: None,
        });
        PHASE.store(RECORDING, Relaxed);
    }

    /// Called at every `present_now` (release builds too).
    pub(crate) fn present(frame: u64, drawn: u64) {
        let Some(folder) = shot_folder() else { return };
        static LAST_DRAWN: AtomicU64 = AtomicU64::new(0);
        if drawn.saturating_sub(LAST_DRAWN.swap(drawn, Relaxed)) >= 500 {
            let _ = WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed);
        }
        let elapsed_secs = crate::host::now_ms() as f64 / 1000.0;
        match PHASE.load(Relaxed) {
            IDLE => {
                if let Some(why) = check_trigger(folder, frame, elapsed_secs) {
                    static TAKEN: AtomicU32 = AtomicU32::new(0);
                    let most = number_env("VICTORY_SHOT_MAX", 12);
                    if u64::from(TAKEN.fetch_add(1, Relaxed)) >= most {
                        tracing::warn!(most, "drawdebug: shot skipped (VICTORY_SHOT_MAX reached)");
                    } else {
                        arm(frame + 1, elapsed_secs, why);
                    }
                }
            }
            RECORDING => {
                let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
                let Some(s) = guard.as_mut() else {
                    PHASE.store(IDLE, Relaxed);
                    return;
                };
                s.presents += 1;
                let goes_on = !closing() && s.presents < 3;
                if !goes_on {
                    s.stopped = Some((std::time::Instant::now(), frame));
                    PHASE.store(PENDING, Relaxed);
                    tracing::info!(
                        frame,
                        draws = s.draws.len(),
                        indirect_slots = s.next_indirect_slot,
                        rt_snaps = s.rt_snaps.len(),
                        rt_mb = s.rt_bytes >> 20,
                        "drawdebug: shot frame recorded; waiting 2s + 8 frames before saving"
                    );
                }
            }
            PENDING => {
                let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
                let ready = guard.as_ref().and_then(|s| s.stopped).is_some_and(
                    |(when, stop_frame)| {
                        when.elapsed() >= std::time::Duration::from_secs(2)
                            && frame >= stop_frame + 8
                    },
                );
                if ready
                    && let Some(s) = guard.take()
                {
                    PHASE.store(SAVING, Relaxed);
                    let out_dir = folder.join(format!(
                        "shot-f{}-t{}s-{:06}",
                        s.frame, s.elapsed_secs as u64, s.began
                    ));
                    let spawned = std::thread::Builder::new()
                        .name("victory-shot".into())
                        .spawn(move || {
                            crate::framelog::keep_on_slow_cores("drawdebug shot");
                            save(s, &out_dir);
                            PHASE.store(IDLE, Relaxed);
                        });
                    if let Err(e) = spawned {
                        tracing::warn!(error = %e, "drawdebug: failed to spawn save thread");
                        PHASE.store(IDLE, Relaxed);
                    }
                }
            }
            _ => {}
        }
    }

    /// Context passed from `draw.rs` when `recording()` is true.
    pub(crate) struct CaptureInput<'a> {
        pub(crate) list: &'a crate::host::HostList,
        pub(crate) op: &'static str,
        pub(crate) meta: &'a PipelineMeta,
        pub(crate) ia_topology: u32,
        pub(crate) direct: Option<DirectArgs>,
        pub(crate) indirect: Option<IndirectCapture<'a>>,
        pub(crate) targets: &'a [usize],
        pub(crate) depth: usize,
        pub(crate) depth_state: &'static str,
        pub(crate) viewports: &'a [D3D12_VIEWPORT],
        pub(crate) scissors: &'a [windows::Win32::Foundation::RECT],
        pub(crate) vertex_buffers: Vec<VbRange>,
        pub(crate) index_buffer: Option<IbRange>,
        pub(crate) uav_ranges: Vec<UavRange>,
    }

    pub(crate) struct IndirectCapture<'a> {
        pub(crate) kind: u32,
        pub(crate) stride: u32,
        pub(crate) max: u32,
        pub(crate) args_va: u64,
        pub(crate) count_va: Option<u64>,
        pub(crate) bounded: &'a ID3D12Resource,
        pub(crate) offset: u64,
        pub(crate) is_spread: bool,
    }

    /// Records one draw/dispatch/indirect command during an active shot frame,
    /// copying clamped indirect arguments (if indirect) and optional colour
    /// target 0 snapshot (if `VICTORY_SHOT_TARGETS` is active).
    pub(crate) fn record_draw(input: CaptureInput<'_>) {
        if !recording() {
            return;
        }
        let list_addr = std::ptr::from_ref(input.list) as usize;
        // SAFETY: plain Win32 query.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };

        // Step 1: check frame ownership & reserve draw_index / indirect slot / RT snap slot.
        let (draw_index, pipe_occ, indirect_copy, wants_rt_snap) = {
            let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
            let Some(shot) = guard.as_mut() else { return };
            if shot.stopped.is_some() || shot.next_draw_index as usize >= MAX_DRAWS {
                return;
            }
            // Mark the list active in this shot frame. Unlike `shot.rs`, we do
            // not drop new lists mid-frame once `SUBMITTED >= 20`: GTA VI submits
            // ~210 lists per world frame, so dropping after 20 would omit G-buffer
            // and lighting passes. Instead we record every draw until `present_now`
            // ends the frame once `SUBMITTED >= frame_lists()`.
            shot.list_marks.insert(list_addr, true);
            let draw_index = shot.next_draw_index;
            shot.next_draw_index += 1;
            let occ_entry = shot
                .pipe_counts
                .entry(input.meta.pipeline_hash.clone())
                .or_insert(0);
            let pipe_occ = *occ_entry;
            *occ_entry += 1;

            let indirect_copy = if let Some(ref ind) = input.indirect {
                if let Some(ref slab) = shot.indirect_slab {
                    if shot.next_indirect_slot < INDIRECT_SLAB_SLOTS {
                        let slot = shot.next_indirect_slot;
                        shot.next_indirect_slot += 1;
                        let words: u8 = match ind.kind {
                            0 => 4,
                            1 => 5,
                            2 => if ind.is_spread { 5 } else { 3 },
                            10 => 3,
                            _ => 4,
                        };
                        Some((slab.clone(), slot, words))
                    } else {
                        shot.indirect_dropped += 1;
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let cfg = targets_cfg();
            let wants_rt = cfg.every > 0
                && !input.meta.compute
                && input.targets.first().copied().unwrap_or(0) != 0;
            let take_rt = if wants_rt {
                let seen = shot.rt_draw_seen;
                shot.rt_draw_seen += 1;
                if seen.is_multiple_of(cfg.every) {
                    if shot.rt_snaps_reserved >= cfg.max_snaps {
                        shot.rt_snaps_skipped_cap += 1;
                        false
                    } else {
                        shot.rt_snaps_reserved += 1;
                        true
                    }
                } else {
                    false
                }
            } else {
                false
            };

            (draw_index, pipe_occ, indirect_copy, take_rt)
        };

        // Step 2: collect bound RT / depth descriptions (outside `SHOT` lock).
        let mut rt0_copy: Option<std::sync::Arc<crate::resource::HostTexture>> = None;
        let mut targets = Vec::with_capacity(input.targets.len());
        for (i, &t) in input.targets.iter().enumerate() {
            if t == 0 {
                continue;
            }
            if let Some(copy) = crate::resource::host_copy(t as This) {
                // SAFETY: live D3D12 resource.
                let d = unsafe { copy.texture.GetDesc() };
                targets.push(TargetInfo {
                    resource: t,
                    width: d.Width,
                    height: d.Height,
                    format: d.Format.0,
                });
                if i == 0 && wants_rt_snap {
                    rt0_copy = Some(copy);
                }
            }
        }
        let depth = (input.depth != 0)
            .then(|| crate::resource::host_copy(input.depth as This))
            .flatten()
            .map(|copy| {
                // SAFETY: live D3D12 resource.
                let d = unsafe { copy.texture.GetDesc() };
                DepthInfo {
                    resource: input.depth,
                    width: d.Width,
                    height: d.Height,
                    format: d.Format.0,
                    state: input.depth_state,
                }
            });

        // Step 3: record GPU copy of clamped indirect arguments into the shot's readback slab.
        let mut clamped_slot = None;
        if let (Some(ind), Some((slab, slot, words))) = (&input.indirect, indirect_copy) {
            // SAFETY: live D3D12 buffer.
            let width = unsafe { ind.bounded.GetDesc() }.Width;
            let avail = width.saturating_sub(ind.offset);
            let copy_bytes = (u64::from(words) * 4).min(avail);
            if copy_bytes >= 4 {
                let dst_off = u64::from(slot) * INDIRECT_SLAB_STRIDE;
                // SAFETY: open command list; `bounded` is in `INDIRECT_ARGUMENT`,
                // `slab` is in `COPY_DEST` (readback heap) and kept alive on the list.
                unsafe {
                    input.list.list.ResourceBarrier(&[crate::host::transition(
                        ind.bounded,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    input.list.list.CopyBufferRegion(
                        &slab,
                        dst_off,
                        ind.bounded,
                        ind.offset,
                        copy_bytes,
                    );
                    input.list.list.ResourceBarrier(&[crate::host::transition(
                        ind.bounded,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    )]);
                }
                input.list.keep(&slab);
                clamped_slot = Some((slot, (copy_bytes / 4) as u8));
            }
        }

        // Step 4: optional per-draw colour target 0 readback snapshot.
        let mut rt_snap_entry: Option<RtSnap> = None;
        let mut rt_snap_name: Option<String> = None;
        if let Some(copy) = rt0_copy
            && let Some(host) = crate::host::host()
        {
            let texture = &copy.texture;
            // SAFETY: live D3D12 texture.
            let d = unsafe { texture.GetDesc() };
            if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && d.SampleDesc.Count == 1
                && shows_format(d.Format.0)
            {
                let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let mut total = 0u64;
                // SAFETY: live device and valid subresource 0.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &d,
                        0,
                        1,
                        0,
                        Some(&mut footprint),
                        None,
                        None,
                        Some(&mut total),
                    );
                }
                let budget_ok = total > 0 && {
                    let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(shot) = guard.as_mut() {
                        if shot.rt_bytes + total <= shot.rt_budget {
                            shot.rt_bytes += total;
                            true
                        } else {
                            shot.rt_snaps_skipped_budget += 1;
                            false
                        }
                    } else {
                        false
                    }
                };
                if budget_ok && let Some(buffer) = alloc_readback_buffer(&host.device, total) {
                    // SAFETY: open list; `texture` was transitioned to `RENDER_TARGET`
                    // by `prepare_for`, and we restore it back to `RENDER_TARGET`.
                    unsafe {
                        input.list.list.ResourceBarrier(&[crate::host::transition(
                            texture,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                                PlacedFootprint: footprint,
                            },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        };
                        input.list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        input.list.list.ResourceBarrier(&[crate::host::transition(
                            texture,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                        )]);
                    }
                    input.list.keep(texture);
                    input.list.keep(&buffer);
                    let name = format!(
                        "snap-d{draw_index:05}-rt0-{}x{}-f{}.png",
                        d.Width, d.Height, d.Format.0
                    );
                    rt_snap_name = Some(name.clone());
                    rt_snap_entry = Some(RtSnap {
                        draw_index,
                        name,
                        buffer,
                        footprint: footprint.Footprint,
                        bytes: total,
                        resource: input.targets[0],
                        width: d.Width,
                        height: d.Height,
                        format: d.Format.0,
                    });
                }
            }
        }

        let record = DrawRecord {
            draw_index,
            pipe_occ,
            list: list_addr,
            thread,
            op: input.op,
            pipeline_hash: input.meta.pipeline_hash.clone(),
            stages: input.meta.stages.clone(),
            ia_topology: input.ia_topology,
            pso_topology: input.meta.pso_topology,
            direct: input.direct,
            indirect: input.indirect.map(|ind| IndirectArgs {
                kind: ind.kind,
                stride: ind.stride,
                max: ind.max,
                args_va: ind.args_va,
                count_va: ind.count_va,
                clamped_slot,
                clamped_args: None,
            }),
            targets,
            pso_rt_formats: input.meta.rt_formats.clone(),
            depth,
            pso_dsv_format: input.meta.dsv_format,
            viewports: input
                .viewports
                .iter()
                .map(|v| {
                    [
                        v.TopLeftX,
                        v.TopLeftY,
                        v.Width,
                        v.Height,
                        v.MinDepth,
                        v.MaxDepth,
                    ]
                })
                .collect(),
            scissors: input
                .scissors
                .iter()
                .map(|r| [r.left, r.top, r.right, r.bottom])
                .collect(),
            raster: input.meta.raster,
            vertex_buffers: input.vertex_buffers,
            index_buffer: input.index_buffer,
            uav_ranges: input.uav_ranges,
            rt_snap: rt_snap_name,
        };

        let mut guard = SHOT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(shot) = guard.as_mut() {
            shot.draws.push(record);
            if let Some(snap) = rt_snap_entry {
                shot.rt_snaps.push(snap);
            } else if wants_rt_snap {
                shot.rt_snaps_reserved = shot.rt_snaps_reserved.saturating_sub(1);
            }
        }
    }

    fn save(mut shot: Shot, to: &Path) {
        let started = std::time::Instant::now();
        if let Err(e) = std::fs::create_dir_all(to) {
            tracing::warn!(error = %e, folder = %to.display(), "drawdebug: shot folder creation failed");
            return;
        }

        // 1. Read back clamped indirect args from the single readback slab.
        let mut indirect_readback_ok = 0u32;
        if let Some(ref slab) = shot.indirect_slab
            && shot.next_indirect_slot > 0
        {
            let mut ptr = std::ptr::null_mut();
            // SAFETY: all lists of the shot frame completed >2s and >=8 frames ago.
            let mapped = unsafe { slab.Map(0, None, Some(&mut ptr)).is_ok() && !ptr.is_null() };
            if mapped {
                // SAFETY: slab has `INDIRECT_SLAB_BYTES` mapped bytes.
                let bytes = unsafe {
                    std::slice::from_raw_parts(ptr.cast::<u8>(), INDIRECT_SLAB_BYTES as usize)
                };
                for rec in &mut shot.draws {
                    if let Some(ref mut ind) = rec.indirect
                        && let Some((slot, words)) = ind.clamped_slot
                    {
                        let base = slot as usize * INDIRECT_SLAB_STRIDE as usize;
                        let n = usize::from(words).min(8);
                        if base + n * 4 <= bytes.len() {
                            let mut vals = Vec::with_capacity(n);
                            for k in 0..n {
                                let off = base + k * 4;
                                vals.push(u32::from_le_bytes([
                                    bytes[off],
                                    bytes[off + 1],
                                    bytes[off + 2],
                                    bytes[off + 3],
                                ]));
                            }
                            ind.clamped_args = Some(vals);
                            indirect_readback_ok += 1;
                        }
                    }
                }
                // SAFETY: matches successful `Map` above.
                unsafe { slab.Unmap(0, None) };
            }
        }

        // Sort by `draw_index` (threads can finish `record_draw` slightly out of order).
        shot.draws.sort_unstable_by_key(|d| d.draw_index);

        // 2. Write `draws.jsonl` and `events.txt`.
        let mut jsonl = String::with_capacity(shot.draws.len() * 384);
        let mut events = String::with_capacity(shot.draws.len() * 192);
        events.push_str(
            "draw_index\tlist\tthread\tpipe@occ\top\tstages\ttopology\targs\traster\tviewport\tscissor\ttargets\tdepth\tvbs\tuavs\n",
        );
        for rec in &shot.draws {
            jsonl.push_str(&rec.to_json_line());
            jsonl.push('\n');
            events.push_str(&rec.to_event_line());
            events.push('\n');
        }
        if let Err(e) = std::fs::write(to.join("draws.jsonl"), &jsonl) {
            tracing::warn!(error = %e, folder = %to.display(), "drawdebug: failed to write draws.jsonl");
        }
        if let Err(e) = std::fs::write(to.join("events.txt"), &events) {
            tracing::warn!(error = %e, folder = %to.display(), "drawdebug: failed to write events.txt");
        }

        // 3. Optional per-draw RT snapshots (`VICTORY_SHOT_TARGETS`).
        let full = std::env::var_os("VICTORY_SHOT_FULL").is_some_and(|v| v == "1");
        let (mut snaps_saved, mut snaps_failed) = (0u32, 0u32);
        if !shot.rt_snaps.is_empty() {
            let mut snaps_tsv = String::from(
                "draw_index\tresource\tfile\twidth\theight\tformat\tnot_black_percent\tmean_rgb\n",
            );
            for snap in shot.rt_snaps {
                let f = snap.footprint;
                let mut data = std::ptr::null_mut();
                // SAFETY: readback completed >2s and >=8 frames ago.
                let rgba = unsafe {
                    if snap.buffer.Map(0, None, Some(&mut data)).is_err() || data.is_null() {
                        None
                    } else {
                        let rows =
                            std::slice::from_raw_parts(data.cast::<u8>(), snap.bytes as usize);
                        let rgba = to_rgba(
                            f.Format.0 as u32,
                            f.Width as usize,
                            f.Height as usize,
                            f.RowPitch as usize,
                            rows,
                        );
                        snap.buffer.Unmap(0, None);
                        rgba
                    }
                };
                let Some(rgba) = rgba else {
                    snaps_failed += 1;
                    continue;
                };
                let step = if full {
                    1
                } else {
                    (f.Width.max(f.Height) as usize).div_ceil(1280).max(1)
                };
                let (w, h) = (
                    (f.Width as usize).div_ceil(step),
                    (f.Height as usize).div_ceil(step),
                );
                let mut raw = Vec::with_capacity((w * 3 + 1) * h);
                let (mut lit, mut sum) = (0u64, [0u64; 3]);
                for y in 0..h {
                    raw.push(0);
                    for x in 0..w {
                        let p = &rgba[((y * step) * f.Width as usize + x * step) * 4..][..3];
                        raw.extend_from_slice(p);
                        lit += u64::from(p.iter().any(|&c| c > 8));
                        for (s, &c) in sum.iter_mut().zip(p) {
                            *s += u64::from(c);
                        }
                    }
                }
                let n = (w * h).max(1) as u64;
                if std::fs::write(to.join(&snap.name), png_rgb(w as u32, h as u32, &raw)).is_ok() {
                    snaps_saved += 1;
                    let _ = writeln!(
                        snaps_tsv,
                        "{}\t{:#x}\t{}\t{}\t{}\t{}\t{:.1}\t{},{},{}",
                        snap.draw_index,
                        snap.resource,
                        snap.name,
                        snap.width,
                        snap.height,
                        snap.format,
                        lit as f64 * 100.0 / n as f64,
                        sum[0] / n,
                        sum[1] / n,
                        sum[2] / n
                    );
                } else {
                    snaps_failed += 1;
                }
            }
            let _ = std::fs::write(to.join("snaps.txt"), snaps_tsv);
        }

        // 4. Write `info.txt` and `done`.
        let indirect_total = shot.draws.iter().filter(|d| d.indirect.is_some()).count();
        let mesh_total = shot
            .draws
            .iter()
            .filter(|d| d.op == "indirect_mesh" || d.op == "dispatch_mesh")
            .count();
        let compute_total = shot
            .draws
            .iter()
            .filter(|d| d.op == "dispatch" || d.op == "indirect_dispatch")
            .count();
        let save_secs = started.elapsed().as_secs_f64();
        let info = format!(
            "frame\t{}\nelapsed_secs\t{:.2}\nwhy\t{}\npresents\t{}\ndraws_total\t{}\nmesh_draws\t{}\ncompute_dispatches\t{}\n\
             indirect_total\t{indirect_total}\nindirect_clamped_readback\t{indirect_readback_ok}\nindirect_readback_dropped\t{}\n\
             rt_snaps_saved\t{snaps_saved}\nrt_snaps_failed\t{snaps_failed}\nrt_snaps_skipped_cap\t{}\nrt_snaps_skipped_budget\t{}\n\
             rt_readback_mb\t{}\nsave_secs\t{save_secs:.3}\n",
            shot.frame,
            shot.elapsed_secs,
            shot.why,
            shot.presents,
            shot.draws.len(),
            mesh_total,
            compute_total,
            shot.indirect_dropped,
            shot.rt_snaps_skipped_cap,
            shot.rt_snaps_skipped_budget,
            shot.rt_bytes >> 20,
        );
        let _ = std::fs::write(to.join("info.txt"), info);
        let _ = std::fs::write(to.join("done"), "");
        tracing::info!(
            folder = %to.display(),
            frame = shot.frame,
            draws = shot.draws.len(),
            indirect_readback = indirect_readback_ok,
            rt_snaps = snaps_saved,
            save_secs = format_args!("{save_secs:.2}"),
            "drawdebug: shot frame saved"
        );
    }
}

#[cfg(windows)]
pub(crate) use runtime::{CaptureInput, IndirectCapture, note_submit, present, record_draw, recording};

// ---------------------------------------------------------------------------
// 10. Host-runnable unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_name_extracts_shader_names_and_skips_sv_semantics() {
        let mut bytes = b"\x00\x01DXBC..xCS_ignored".to_vec();
        bytes.extend_from_slice(b"\x00CS_PedStandardSkinning_9a1b\x00PS_Other\x00");
        assert_eq!(program_name(&bytes), Some("CS_PedStandardSkinning_9a1b"));
        assert_eq!(
            program_name(b"\x00SV_Position\x00SV_Target0\x00MS_VS_Transform_1a\x00"),
            Some("MS_VS_Transform_1a")
        );
        assert_eq!(program_name(b"\x00AB_x\x00"), None);
        assert_eq!(program_name(b""), None);
    }

    #[test]
    fn skip_rules_parse_all_occurrence_forms_and_bisect_per_frame() {
        let rules = parse_skip_rules(
            "# comment\n0123456789ABCDEF@1, deadbeefcafebabe@2-3; aabbccddeeff0011@4+ 00112233445566778899aabbccddeeff invalid@1 0123456789abcdef@bad",
            false,
        );
        assert_eq!(rules.len(), 4);
        assert_eq!(
            rules[0],
            SkipRule {
                hash: "0123456789abcdef".into(),
                spec: OccurrenceSpec::Only(1)
            }
        );
        assert_eq!(
            rules[1],
            SkipRule {
                hash: "deadbeefcafebabe".into(),
                spec: OccurrenceSpec::Range(2, 3)
            }
        );
        assert_eq!(
            rules[2],
            SkipRule {
                hash: "aabbccddeeff0011".into(),
                spec: OccurrenceSpec::From(4)
            }
        );
        assert_eq!(
            rules[3],
            SkipRule {
                hash: "00112233445566778899aabbccddeeff".into(),
                spec: OccurrenceSpec::All
            }
        );

        let mut tracker = SkipTracker::default();
        let stages = ["0123456789abcdef"];
        // Frame 10: occ 0 runs, occ 1 skipped, occ 2 runs.
        assert!(tracker.check(&rules, "ffffffffffffffffffffffffffffffff", &stages, 10).is_none());
        assert!(tracker.check(&rules, "ffffffffffffffffffffffffffffffff", &stages, 10).is_some());
        assert!(tracker.check(&rules, "ffffffffffffffffffffffffffffffff", &stages, 10).is_none());
        // Frame 11 resets the per-frame counter: occ 0 runs, occ 1 skipped again.
        assert!(tracker.check(&rules, "ffffffffffffffffffffffffffffffff", &stages, 11).is_none());
        assert!(tracker.check(&rules, "ffffffffffffffffffffffffffffffff", &stages, 11).is_some());
        // Full 32-hex pipeline hash matches All.
        assert!(
            tracker
                .check(&rules, "00112233445566778899aabbccddeeff", &["1111111111111111"], 11)
                .is_some()
        );
    }

    #[test]
    fn skip_rules_with_multiple_occurrences_on_same_hash_share_counter() {
        let rules = parse_skip_rules("0123456789abcdef@0,0123456789abcdef@2", false);
        let mut tracker = SkipTracker::default();
        let stages = ["0123456789abcdef"];
        assert!(tracker.check(&rules, "0123456789abcdef0000000000000000", &stages, 5).is_some());
        assert!(tracker.check(&rules, "0123456789abcdef0000000000000000", &stages, 5).is_none());
        assert!(tracker.check(&rules, "0123456789abcdef0000000000000000", &stages, 5).is_some());
        assert!(tracker.check(&rules, "0123456789abcdef0000000000000000", &stages, 5).is_none());
    }

    #[test]
    fn cull_none_only_overrides_global_flag() {
        assert!(cull_none_applies_with(
            &parse_cull_none_only(None),
            true,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &["bbbbbbbbbbbbbbbb"]
        ));
        assert!(!cull_none_applies_with(
            &parse_cull_none_only(Some("none")),
            true,
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            &["bbbbbbbbbbbbbbbb"]
        ));
        let policy = parse_cull_none_only(Some("0123456789abcdef,fedcba98765432100123456789abcdef"));
        // Matches stage hash even when global cull_none is false.
        assert!(cull_none_applies_with(
            &policy,
            false,
            "11111111111111112222222222222222",
            &["0123456789abcdef"]
        ));
        // Matches 16-hex prefix of pipeline key.
        assert!(cull_none_applies_with(
            &policy,
            false,
            "0123456789abcdef9999999999999999",
            &["aaaaaaaaaaaaaaaa"]
        ));
        // Matches full 32-hex pipeline key.
        assert!(cull_none_applies_with(
            &policy,
            false,
            "fedcba98765432100123456789abcdef",
            &["aaaaaaaaaaaaaaaa"]
        ));
        // Unlisted pipeline gets CULL_NONE disabled even if global cull_none=true.
        assert!(!cull_none_applies_with(
            &policy,
            true,
            "11111111111111112222222222222222",
            &["aaaaaaaaaaaaaaaa"]
        ));
    }

    #[test]
    fn cull_none_mode_parses_off_rectlist_and_all() {
        assert_eq!(parse_cull_none_mode(None), Ok(CullNoneMode::Off));
        assert_eq!(parse_cull_none_mode(Some("")), Ok(CullNoneMode::Off));
        assert_eq!(parse_cull_none_mode(Some("0")), Ok(CullNoneMode::Off));
        assert_eq!(parse_cull_none_mode(Some("off")), Ok(CullNoneMode::Off));
        assert_eq!(parse_cull_none_mode(Some("none")), Ok(CullNoneMode::Off));
        assert_eq!(parse_cull_none_mode(Some("false")), Ok(CullNoneMode::Off));

        assert_eq!(parse_cull_none_mode(Some("rectlist")), Ok(CullNoneMode::RectList));
        assert_eq!(parse_cull_none_mode(Some(" RECTLIST ")), Ok(CullNoneMode::RectList));
        assert_eq!(parse_cull_none_mode(Some("rect")), Ok(CullNoneMode::RectList));
        assert_eq!(parse_cull_none_mode(Some("rects")), Ok(CullNoneMode::RectList));

        assert_eq!(parse_cull_none_mode(Some("1")), Ok(CullNoneMode::All));
        assert_eq!(parse_cull_none_mode(Some("all")), Ok(CullNoneMode::All));
        assert_eq!(parse_cull_none_mode(Some("true")), Ok(CullNoneMode::All));
        assert_eq!(parse_cull_none_mode(Some("on")), Ok(CullNoneMode::All));

        assert_eq!(parse_cull_none_mode(Some("rectilst")), Err("rectilst"));
    }

    #[test]
    fn cull_none_mode_scopes_rectlist_only_to_non_mesh_topology_19() {
        const TRIANGLE: i32 = 3;
        const QUADS: i32 = 32;
        assert!(!CullNoneMode::Off.applies_to(false, PSO_TOPOLOGY_RECTANGLES));
        assert!(!CullNoneMode::Off.applies_to(false, TRIANGLE));
        assert!(!CullNoneMode::Off.applies_to(true, TRIANGLE));

        // RectList applies exclusively to non-mesh RECTLIST (topology 19) PSOs.
        assert!(CullNoneMode::RectList.applies_to(false, PSO_TOPOLOGY_RECTANGLES));
        assert!(!CullNoneMode::RectList.applies_to(true, PSO_TOPOLOGY_RECTANGLES));
        assert!(!CullNoneMode::RectList.applies_to(false, TRIANGLE));
        assert!(!CullNoneMode::RectList.applies_to(true, TRIANGLE));
        assert!(!CullNoneMode::RectList.applies_to(false, QUADS));

        // Legacy All applies to every graphics and mesh PSO.
        assert!(CullNoneMode::All.applies_to(false, PSO_TOPOLOGY_RECTANGLES));
        assert!(CullNoneMode::All.applies_to(false, TRIANGLE));
        assert!(CullNoneMode::All.applies_to(true, TRIANGLE));
    }

    #[test]
    fn flip_front_face_and_raster_overrides_resolve_independently() {
        assert_eq!(parse_flip_front_face(None), FlipFrontFacePolicy::Off);
        assert_eq!(parse_flip_front_face(Some("0")), FlipFrontFacePolicy::Off);
        assert_eq!(parse_flip_front_face(Some("off")), FlipFrontFacePolicy::Off);
        assert_eq!(parse_flip_front_face(Some("1")), FlipFrontFacePolicy::All);
        assert_eq!(parse_flip_front_face(Some("mesh")), FlipFrontFacePolicy::Mesh);
        assert_eq!(parse_flip_front_face(Some("vertex")), FlipFrontFacePolicy::Vertex);
        assert_eq!(parse_flip_front_face(Some("not-a-hash")), FlipFrontFacePolicy::Off);

        let flip_hashes = parse_flip_front_face(Some("0123456789abcdef"));
        let p_rect = "ad4724939f988a4e209fcf3e24eef61b";
        let p_mesh = "0123456789abcdef9999999999999999";

        // VICTORY_CULL_NONE=rectlist + VICTORY_FLIP_FRONT_FACE=0:
        // RECTLIST gets disable_cull=true; MS TRIANGLE gets disable_cull=false.
        let rect_ov = resolve_raster_overrides(
            CullNoneMode::RectList,
            &CullNonePolicy::Default,
            &FlipFrontFacePolicy::Off,
            false,
            PSO_TOPOLOGY_RECTANGLES,
            p_rect,
            &["58d926085fca4999"],
        );
        assert_eq!(
            rect_ov,
            RasterOverrides {
                disable_cull: true,
                flip_front_face: false,
            }
        );
        let mesh_ov = resolve_raster_overrides(
            CullNoneMode::RectList,
            &CullNonePolicy::Default,
            &FlipFrontFacePolicy::Off,
            true,
            3,
            p_mesh,
            &["ef5409053e14aa82"],
        );
        assert_eq!(
            mesh_ov,
            RasterOverrides {
                disable_cull: false,
                flip_front_face: false,
            }
        );

        // VICTORY_CULL_NONE_ONLY overrides VICTORY_CULL_NONE=rectlist while
        // VICTORY_FLIP_FRONT_FACE acts independently on its own target set.
        let only_none = parse_cull_none_only(Some("none"));
        assert_eq!(
            resolve_raster_overrides(
                CullNoneMode::RectList,
                &only_none,
                &FlipFrontFacePolicy::Mesh,
                false,
                PSO_TOPOLOGY_RECTANGLES,
                p_rect,
                &["58d926085fca4999"],
            ),
            RasterOverrides {
                disable_cull: false,
                flip_front_face: false,
            }
        );
        let both_ov = resolve_raster_overrides(
            CullNoneMode::All,
            &CullNonePolicy::Default,
            &flip_hashes,
            true,
            3,
            p_mesh,
            &["ef5409053e14aa82"],
        );
        assert_eq!(
            both_ov,
            RasterOverrides {
                disable_cull: true,
                flip_front_face: true,
            }
        );

        // Cache key suffixes differentiate every override combination.
        let mut s_plain = "state".to_owned();
        mesh_ov.append_cache_suffix(&mut s_plain);
        assert_eq!(s_plain, "state");

        let mut s_cull = "state".to_owned();
        rect_ov.append_cache_suffix(&mut s_cull);
        assert_eq!(s_cull, "state+cull0");

        let mut s_flip = "state".to_owned();
        RasterOverrides {
            disable_cull: false,
            flip_front_face: true,
        }
        .append_cache_suffix(&mut s_flip);
        assert_eq!(s_flip, "state+flipff");

        let mut s_both = "state".to_owned();
        both_ov.append_cache_suffix(&mut s_both);
        assert_eq!(s_both, "state+cull0+flipff");
    }

    #[test]
    fn shader_override_loader_prefers_stage_specific_dxil() {
        let dir = tempfile::tempdir().unwrap();
        let h = "0123456789abcdef";
        assert!(load_shader_override_from_dir(dir.path(), h, "pixel").is_none());

        // Bare hash fallback.
        std::fs::write(dir.path().join(h), b"bare").unwrap();
        let (_, bytes) = load_shader_override_from_dir(dir.path(), h, "pixel").unwrap();
        assert_eq!(bytes, b"bare");

        // `<hash>.dxil` takes priority over bare hash.
        std::fs::write(dir.path().join(format!("{h}.dxil")), b"dxil").unwrap();
        let (_, bytes) = load_shader_override_from_dir(dir.path(), h, "pixel").unwrap();
        assert_eq!(bytes, b"dxil");

        // `<hash>.<stage>.dxil` takes highest priority.
        std::fs::write(dir.path().join(format!("{h}.pixel.dxil")), b"stage-dxil").unwrap();
        let (_, bytes) = load_shader_override_from_dir(dir.path(), h, "pixel").unwrap();
        assert_eq!(bytes, b"stage-dxil");
        // Another stage falls back to `<hash>.dxil`.
        let (_, bytes) = load_shader_override_from_dir(dir.path(), h, "mesh").unwrap();
        assert_eq!(bytes, b"dxil");
    }

    #[test]
    fn shot_at_parses_seconds_frames_and_world_offsets_and_fires_once() {
        let trigs = parse_shot_at("60, 82.5s, f1500, w20, bogus");
        assert_eq!(
            trigs,
            vec![
                ShotTrigger::Seconds(60.0),
                ShotTrigger::Seconds(82.5),
                ShotTrigger::Frame(1500),
                ShotTrigger::WorldFrame(20),
            ]
        );
        let mut state = TriggerState::new(trigs);
        assert!(state.check(100, 10.0, None).is_none());
        assert!(state.check(1000, 60.1, Some(990)).unwrap().contains("60s"));
        // Already fired 60s; doesn't re-fire at 61s.
        assert!(state.check(1001, 61.0, Some(990)).is_none());
        // World offset +20 (990 + 20 = 1010) fires.
        assert!(state.check(1010, 65.0, Some(990)).unwrap().contains("+20"));
        // Exact frame f1500 fires.
        assert!(state.check(1500, 75.0, Some(990)).unwrap().contains("f1500"));
        // Second time trigger 82.5s fires.
        assert!(state.check(1600, 83.0, Some(990)).unwrap().contains("82.5s"));
        assert!(state.check(1601, 90.0, Some(990)).is_none());
    }

    #[test]
    fn targets_config_parses_stride_and_caps() {
        assert_eq!(parse_targets_config(None, None, None).every, 0);
        assert_eq!(parse_targets_config(Some("0"), None, None).every, 0);
        let c1 = parse_targets_config(Some("1"), None, None);
        assert_eq!((c1.every, c1.max_snaps, c1.max_mb), (1, 300, 512));
        let c2 = parse_targets_config(Some("10"), Some("5000"), Some("256"));
        assert_eq!((c2.every, c2.max_snaps, c2.max_mb), (10, 1000, 256));
    }

    #[test]
    fn draw_record_serializes_valid_json_and_event_line() {
        let rec = DrawRecord {
            draw_index: 7,
            pipe_occ: 2,
            list: 0x1234_5678,
            thread: 99,
            op: "indirect_mesh",
            pipeline_hash: "a1b2c3d4e5f60718901234567890abcd".into(),
            stages: vec![
                StageMeta {
                    stage: "mesh",
                    hash: "1111222233334444".into(),
                    name: Some("MS_PedStandard_1a".into()),
                    overridden: false,
                },
                StageMeta {
                    stage: "pixel",
                    hash: "5555666677778888".into(),
                    name: Some("PS_DeferredPed\"Q\"".into()),
                    overridden: true,
                },
            ],
            ia_topology: 4,
            pso_topology: 3,
            direct: None,
            indirect: Some(IndirectArgs {
                kind: 10,
                stride: 12,
                max: 1,
                args_va: 0xdead_beef,
                count_va: None,
                clamped_slot: Some((3, 3)),
                clamped_args: Some(vec![12, 1, 1]),
            }),
            targets: vec![TargetInfo {
                resource: 0xabc0,
                width: 960,
                height: 540,
                format: 28,
            }],
            pso_rt_formats: vec![28],
            depth: Some(DepthInfo {
                resource: 0xdef0,
                width: 960,
                height: 540,
                format: 45,
                state: "write",
            }),
            pso_dsv_format: 45,
            viewports: vec![[0.0, 0.0, 960.0, 540.0, 0.0, f32::NAN]],
            scissors: vec![[10, 20, 400, 300]],
            raster: Some(RasterMeta {
                cull_mode: 3,
                effective_cull_mode: 1,
                front_ccw: true,
                effective_front_ccw: true,
                cull_none_applied: true,
                front_face_flipped: false,
            }),
            vertex_buffers: vec![VbRange {
                slot: 0,
                va: 0x1000,
                size: 256,
                stride: 32,
            }],
            index_buffer: Some(IbRange {
                va: 0x2000,
                size: 128,
                format: 57,
            }),
            uav_ranges: vec![UavRange {
                kind: "root",
                stage: "mesh",
                slot: 2,
                offset_dwords: 0,
                va: 0x3000,
                size: 4096,
                resource: 0,
            }],
            rt_snap: Some("snap-d00007-rt0-960x540-f28.png".into()),
        };
        let line = rec.to_json_line();
        assert!(line.contains("\"draw_index\":7"));
        assert!(line.contains("\"pipe_occ\":2"));
        assert!(line.contains("\"name\":\"PS_DeferredPed\\\"Q\\\"\""));
        assert!(line.contains("\"clamped_args\":[12,1,1]"));
        assert!(line.contains("\"cull_none_applied\":true"));
        assert!(line.contains("[0,0,960,540,0,null]"));
        assert!(line.contains("\"rt_snap\":\"snap-d00007-rt0-960x540-f28.png\""));

        let ev = rec.to_event_line();
        assert!(ev.contains("MS_PedStandard_1a"));
        assert!(ev.contains("[OVR]"));
        assert!(ev.contains("clamped=Some([12, 1, 1])"));
        assert!(ev.contains("cull=BACK->NONE"));
    }

    #[test]
    fn png_and_rgba_decode_work_in_release_builds() {
        assert!(shows_format(28));
        assert!(shows_format(10));
        assert!(!shows_format(71));
        assert_eq!(to_rgba(87, 1, 1, 4, &[10, 20, 30, 255]), Some(vec![30, 20, 10, 255]));
        assert_eq!(to_rgba(71, 1, 1, 16, &[0; 16]), None);
        let png = png_rgb(1, 1, &[0, 255, 128, 64]);
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert!(png.ends_with(b"IEND\xaeB`\x82"));
    }

    #[test]
    fn pso_names_parsing_and_formatting_match_pipestats() {
        assert!(!parse_pso_names(None));
        assert!(!parse_pso_names(Some("")));
        assert!(!parse_pso_names(Some("0")));
        assert!(parse_pso_names(Some("1")));
        assert!(parse_pso_names(Some(" 1 ")));
        assert_eq!(
            format_pso_name([("compute", "495c6013589afd60")]),
            "[compute 495c6013589afd60]"
        );
        assert_eq!(
            format_pso_name([
                ("mesh", "1111222233334444"),
                ("pixel", "5555666677778888"),
            ]),
            "[mesh 1111222233334444, pixel 5555666677778888]"
        );
    }
}
