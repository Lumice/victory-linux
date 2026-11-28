//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use crate::pipeline_wait::{WaitRule, normal_worker_count, warm_worker_count};

/// Parses `VICTORY_WARM_BLOCK_SECS=<N>` (seconds). Unset, empty, `"0"`, or
/// invalid values disable blocking boot warm-up.
pub(crate) fn parse_warm_block_secs(value: Option<&str>) -> Option<u64> {
    let raw = value?.trim();
    if raw.is_empty() || raw == "0" {
        return None;
    }
    match raw.parse::<u64>() {
        Ok(0) => None,
        Ok(secs) => Some(secs),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "VICTORY_WARM_BLOCK_SECS expects a non-negative integer (seconds); disabled"
            );
            None
        }
    }
}

/// Default duration of the post-boot `EARLY` worker cap when
/// `VICTORY_WARM_AFTER_WORKERS` is set without `VICTORY_WARM_AFTER_SECS`.
const DEFAULT_WARM_AFTER_SECS: u64 = 20;

/// Default for `VICTORY_WARM_STALL_SECS`: how long the blocking boot
/// warm-up waits once only in-flight pipelines are left and none of them has
/// finished. The slowest compile seen is 3.4 s; a driver compile that never
/// returns (CS_Prop_BatchNoCull `fdd56d97a806bcca` on NVIDIA, 2026-11-28:
/// every next13 boot waited the whole 120 s for it) must not hold the boot.
const DEFAULT_WARM_STALL_SECS: u64 = 10;

/// Parses `VICTORY_WARM_STALL_SECS=<N>` (seconds): once nothing is left to
/// start and no pipeline has finished for this long, the boot warm-up stops
/// waiting for the ones still in flight (they keep compiling in the
/// background). Unset, empty or invalid uses [`DEFAULT_WARM_STALL_SECS`];
/// `"0"` waits for them up to `VICTORY_WARM_BLOCK_SECS` as before.
fn parse_warm_stall_secs(value: Option<&str>) -> Duration {
    let default = Duration::from_secs(DEFAULT_WARM_STALL_SECS);
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return default;
    };
    match raw.parse::<u64>() {
        Ok(secs) => Duration::from_secs(secs),
        Err(_) => {
            tracing::warn!(
                value = raw,
                default_secs = DEFAULT_WARM_STALL_SECS,
                "VICTORY_WARM_STALL_SECS expects a non-negative integer (seconds); using the default"
            );
            default
        }
    }
}

/// Parses `VICTORY_WARM_DROP_ON_TIMEOUT`: on by default (`true`); `"0"` keeps
/// un-started boot warm-up pipelines queued in the background as before.
fn parse_warm_drop_on_timeout(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Parses `VICTORY_WARM_AFTER_WORKERS=<N>`: optional cap on concurrent `EARLY`
/// prewarm workers for the first [`parse_warm_after_secs`] seconds after title
/// start (`0` pauses `EARLY` completely during that window while `REQUESTED`
/// draws still use all normal workers). Unset or empty disables the cap.
fn parse_warm_after_workers(value: Option<&str>) -> Option<usize> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    match raw.parse::<usize>() {
        Ok(workers) => Some(workers),
        Err(_) => {
            tracing::warn!(
                value = raw,
                "VICTORY_WARM_AFTER_WORKERS expects a non-negative integer; disabled"
            );
            None
        }
    }
}

/// Parses `VICTORY_WARM_AFTER_SECS=<N>` (seconds) for the post-boot `EARLY`
/// worker cap. Unset/empty defaults to [`DEFAULT_WARM_AFTER_SECS`]; `"0"`
/// disables the cap.
fn parse_warm_after_secs(value: Option<&str>) -> Duration {
    let Some(raw) = value.map(str::trim).filter(|s| !s.is_empty()) else {
        return Duration::from_secs(DEFAULT_WARM_AFTER_SECS);
    };
    match raw.parse::<u64>() {
        Ok(secs) => Duration::from_secs(secs),
        Err(_) => {
            tracing::warn!(
                value = raw,
                default_secs = DEFAULT_WARM_AFTER_SECS,
                "VICTORY_WARM_AFTER_SECS expects a non-negative integer (seconds); using default"
            );
            Duration::from_secs(DEFAULT_WARM_AFTER_SECS)
        }
    }
}

fn logical_processors() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get())
}

/// Inserts valid 16-hex shader container hashes (`Shader::hash`) from `value`
/// into `set`, stripping `#` comments and splitting on whitespace, `,`, or `;`.
/// Returns how many unique hashes were parsed from `value` itself.
fn collect_deny_hashes(value: &str, set: &mut HashSet<String>, warn_invalid: bool) -> usize {
    let mut local = HashSet::new();
    for line in value.lines() {
        let line = line.split('#').next().unwrap_or("");
        for token in line.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';')) {
            if token.is_empty() {
                continue;
            }
            if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
                local.insert(token.to_ascii_lowercase());
            } else if warn_invalid {
                tracing::warn!(
                    hash = token,
                    "VICTORY_DENY_PIPELINES expects 16-digit shader hashes"
                );
            }
        }
    }
    let count = local.len();
    set.extend(local);
    count
}

/// Parses 16-hex shader container hashes (`Shader::hash`) for
/// `VICTORY_DENY_PIPELINES`.
#[cfg(test)]
fn parse_deny_hashes(value: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    collect_deny_hashes(value, &mut set, true);
    set
}

/// Loads and merges hashes from `VICTORY_DENY_PIPELINES` and an optional
/// `VICTORY_DENY_PIPELINES_FILE` path into one deduplicated set, returning
/// `(merged_set, from_env, from_file)`.
fn load_deny_set(
    env_value: Option<&str>,
    file_path: Option<&std::ffi::OsStr>,
) -> (HashSet<String>, usize, usize) {
    let mut set = HashSet::new();
    let from_env = env_value.map_or(0, |v| collect_deny_hashes(v, &mut set, true));
    let from_file = match file_path.filter(|p| !p.is_empty()) {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(contents) => collect_deny_hashes(&contents, &mut set, false),
            Err(error) => {
                tracing::warn!(
                    path = %path.to_string_lossy(),
                    %error,
                    "could not read VICTORY_DENY_PIPELINES_FILE"
                );
                0
            }
        },
        None => 0,
    };
    (set, from_env, from_file)
}

fn match_denied<'a>(shaders: &'a [Arc<Shader>], list: &HashSet<String>) -> Option<&'a str> {
    if list.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|s| list.contains(&s.hash))
        .map(|s| s.hash.as_str())
}

/// `VICTORY_DENY_PIPELINES=<16-hex shader hash>,...` and/or
/// `VICTORY_DENY_PIPELINES_FILE=<path>` (both off unless set):
/// release-build deny set matching any stage's 16-hex shader container hash
/// (`Shader::hash`, as logged in `"first bind"` / `"shader translated"`).
/// Matching pipelines are never queued, translated, or compiled; draws and
/// dispatches needing them are dropped and counted in `DROPS` as
/// `"denied shader <hash>"`.
fn denied(shaders: &[Arc<Shader>]) -> Option<&str> {
    static LIST: OnceLock<HashSet<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let env_value = std::env::var("VICTORY_DENY_PIPELINES").ok();
        let file_path = std::env::var_os("VICTORY_DENY_PIPELINES_FILE").filter(|p| !p.is_empty());
        let (list, from_env, from_file) =
            load_deny_set(env_value.as_deref(), file_path.as_deref());
        if let Some(ref path) = file_path {
            tracing::info!(
                count = list.len(),
                from_env,
                from_file,
                file = %path.to_string_lossy(),
                "pipeline deny list active (VICTORY_DENY_PIPELINES / _FILE)"
            );
        } else if !list.is_empty() {
            let mut sorted: Vec<&str> = list.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            if sorted.len() <= 16 {
                tracing::info!(
                    count = sorted.len(),
                    hashes = ?sorted,
                    "pipeline deny list active (VICTORY_DENY_PIPELINES)"
                );
            } else {
                tracing::info!(
                    count = sorted.len(),
                    "pipeline deny list active (VICTORY_DENY_PIPELINES)"
                );
            }
        }
        list
    });
    match_denied(shaders, list)
}

/// `VICTORY_LEAVE_OUT=<16-hex shader hash>,...` (opt-in, default empty):
/// release-build shader leave-out list (after foxhound `672442b7`), e.g.
/// `02384a60fda6f2d0` (`CS_DefragHeap_ComputeRelocations`) and
/// `731a39171b568298` (`CS_IndirectApplyDiffusionInScattering_HeatHaze`).
fn left_out_list(shaders: &[Arc<Shader>]) -> Option<&str> {
    static LIST: OnceLock<HashSet<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        let raw = std::env::var("VICTORY_LEAVE_OUT").unwrap_or_default();
        let set = super::parse_leave_out(&raw);
        if !set.is_empty() {
            let mut sorted: Vec<&str> = set.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            tracing::info!(
                count = sorted.len(),
                hashes = ?sorted,
                "pipeline leave-out list active (VICTORY_LEAVE_OUT)"
            );
        }
        set
    });
    super::match_leave_out(shaders, list)
}

enum SkipReason<'a> {
    Denied(&'a str),
    LeftOut(&'a str),
    RtSkin,
}

fn skip_reason(shaders: &[Arc<Shader>]) -> Option<SkipReason<'_>> {
    if let Some(hash) = denied(shaders) {
        return Some(SkipReason::Denied(hash));
    }
    if let Some(hash) = left_out_list(shaders) {
        return Some(SkipReason::LeftOut(hash));
    }
    if super::skip_rt_skin_enabled() && super::is_rt_skin_shaders(shaders) {
        return Some(SkipReason::RtSkin);
    }
    None
}

/// If `p` is denied, listed in `VICTORY_LEAVE_OUT`, or a skipped RT skinning
/// pass (`VICTORY_SKIP_RT_SKIN=1`), resolves it to `None` once (logging once)
/// without queueing, translating, or compiling it.
fn deny_if_listed(p: &Pending) -> bool {
    let Some(reason) = skip_reason(&p.shaders) else {
        return false;
    };
    let first = {
        let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
        p.made.set(None).is_ok()
    };
    if first {
        match reason {
            SkipReason::Denied(hash) => tracing::warn!(
                hash,
                key = %p.key,
                shaders = ?p.shaders,
                "pipeline not built: its shader is in VICTORY_DENY_PIPELINES"
            ),
            SkipReason::LeftOut(hash) => tracing::info!(
                hash,
                key = %p.key,
                shaders = ?p.shaders,
                "pipeline not built: its shader is in VICTORY_LEAVE_OUT"
            ),
            SkipReason::RtSkin => tracing::info!(
                key = %p.key,
                shaders = ?p.shaders,
                "pipeline not built: RT skinning pass left out without BVH (VICTORY_SKIP_RT_SKIN=1)"
            ),
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    true
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// Serializes `claim_seq` transitions with `made.set(...)` so an abandoned
    /// worker cannot publish a stale result after passing the claim check.
    publish_lock: Mutex<()>,
    /// Monotonic claim sequence identifying the active worker attempt.
    claim_seq: AtomicU64,
    /// When a worker claimed it ([`crate::host::now_us`]); 0 until then.
    claimed_us: AtomicU64,
    /// Number of abandoned claims recovered so far (`>= 1` stops requeueing).
    abandoned_count: AtomicU8,
    /// Whether this pipeline is currently counted in [`WAITING`].
    in_waiting: AtomicBool,
    /// What draws have waited for it so far ([`wait_once`]).
    waited_us: AtomicU64,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// Whether at least one draw has succeeded with this pipeline (used by
    /// [`WaitRule::TargetFirstWrite`]).
    drawn: AtomicBool,
    /// Whether this pipeline was queued speculatively at create time under
    /// `VICTORY_PIPELINE_EARLY_COMPUTE` (for `early_cs` completion accounting).
    speculative_queued: AtomicBool,
    /// Cached static cold-start wait rule (`Compute`, `GraphicsWrite`,
    /// `BakeFallback`, or `GraphicsPlain`), computed lazily before translation.
    class: OnceLock<WaitRule>,
    /// A per-material ray-tracing resolve (`*:CS_RaytracingResolve`) with
    /// `VICTORY_RESOLVE_NO_WAIT=1`: while it is being made its dispatches are
    /// dropped at once, never waited for, and it is made in a line of its own
    /// ([`Queue::resolves`]). There are about a thousand of these programs
    /// and the driver takes seconds for one (fxceless 52dfd12e: 279 ms frames
    /// while some were being made, 54 ms after).
    no_wait: bool,
    #[cfg(test)]
    test_attempts: AtomicU8,
    #[cfg(test)]
    make_hook: Option<Arc<dyn Fn(u8) + Send + Sync>>,
    #[cfg(test)]
    before_publish_hook: Option<Arc<dyn Fn(Option<u64>, bool) + Send + Sync>>,
}

/// Time in microseconds before a `MAKING` claim is treated as abandoned.
const ABANDONED_US: u64 = 120_000_000;

/// Test override for [`abandoned_threshold_us`] (`0` disables override).
#[cfg(test)]
static TEST_ABANDONED_US: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
static TEST_DRAINED_HOOK: Mutex<Option<Arc<dyn Fn() + Send + Sync>>> = Mutex::new(None);

fn abandoned_threshold_us() -> u64 {
    #[cfg(test)]
    {
        let override_us = TEST_ABANDONED_US.load(Ordering::Relaxed);
        if override_us > 0 {
            return override_us;
        }
    }
    ABANDONED_US
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

fn pending_key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

fn same_pipeline(p: &Pending, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    if p.shaders.len() != shaders.len() {
        return false;
    }
    if !p
        .shaders
        .iter()
        .zip(shaders)
        .all(|(a, b)| a.stage == b.stage && Arc::ptr_eq(a, b))
    {
        return false;
    }
    match (p.graphics.as_deref(), graphics) {
        (None, None) => true,
        (Some(a), Some(b)) => a.describe() == b.describe(),
        _ => false,
    }
}

/// Pipelines already queued or compiled during boot warm-up, indexed by
/// [`Pending::key`] so when the title later creates the same pipeline state we
/// reuse the warmed [`Pending`] instead of compiling or queueing it again.
static BOOT_WARMED: Mutex<Option<HashMap<String, Vec<Arc<Pending>>>>> = Mutex::new(None);

fn register_boot_warmed(batch: &[Arc<Pending>]) {
    let mut map = BOOT_WARMED.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    for p in batch {
        let entries = map.entry(p.key.clone()).or_default();
        if !entries
            .iter()
            .any(|existing| same_pipeline(existing, &p.shaders, p.graphics.as_deref()))
        {
            entries.push(p.clone());
        }
    }
}

/// Compute pipelines created during this run, deduplicated by [`Pending::key`]
/// so cold speculative precompile and duplicate compute pipeline creations
/// share one [`Pending`] without compiling the same compute shader twice.
static COMPUTE_BY_KEY: Mutex<Option<HashMap<String, Vec<Arc<Pending>>>>> = Mutex::new(None);

/// Returns an existing boot-warmed (or deduplicated compute) [`Pending`]
/// matching `(shaders, graphics)` if one exists, otherwise allocates a new one.
pub(crate) fn pending(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Box<GraphicsState>>,
) -> Arc<Pending> {
    if !shaders.is_empty() {
        let key = pending_key(&shaders, graphics.as_deref());
        {
            let map = BOOT_WARMED.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.as_ref().and_then(|m| m.get(&key)).and_then(|list| {
                list.iter()
                    .find(|p| same_pipeline(p, &shaders, graphics.as_deref()))
                    .cloned()
            }) {
                return existing;
            }
        }
        if graphics.is_none() && shaders.len() == 1 && shaders[0].stage == "compute" {
            let mut map = COMPUTE_BY_KEY.lock().unwrap_or_else(|e| e.into_inner());
            let entries = map.get_or_insert_with(HashMap::new).entry(key).or_default();
            if let Some(existing) = entries
                .iter()
                .find(|p| same_pipeline(p, &shaders, None))
                .cloned()
            {
                return existing;
            }
            let fresh = Arc::new(Pending::new(shaders, None));
            entries.push(fresh.clone());
            return fresh;
        }
    }
    Arc::new(Pending::new(shaders, graphics))
}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let key = pending_key(&shaders, graphics.as_deref());
        let no_wait = resolve_no_wait() && graphics.is_none() && named(&shaders, b"CS_RaytracingResolve");
        let mut p = Self::plain(shaders, graphics, key);
        p.no_wait = no_wait;
        p
    }

    fn plain(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>, key: String) -> Pending {
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            publish_lock: Mutex::new(()),
            claim_seq: AtomicU64::new(0),
            claimed_us: AtomicU64::new(0),
            abandoned_count: AtomicU8::new(0),
            in_waiting: AtomicBool::new(false),
            waited_us: AtomicU64::new(0),
            key,
            used: AtomicBool::new(false),
            drawn: AtomicBool::new(false),
            speculative_queued: AtomicBool::new(false),
            class: OnceLock::new(),
            no_wait: false,
            #[cfg(test)]
            test_attempts: AtomicU8::new(0),
            #[cfg(test)]
            make_hook: None,
            #[cfg(test)]
            before_publish_hook: None,
        }
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Returns the already-built host pipeline without queueing or waiting.
    pub(crate) fn peek(&self) -> Option<&HostPipeline> {
        self.made.get()?.as_ref()
    }

    pub(crate) fn is_made(&self) -> bool {
        self.made.get().is_some()
    }

    pub(crate) fn is_used(&self) -> bool {
        self.used.load(Ordering::Relaxed)
    }

    pub(crate) fn was_drawn(&self) -> bool {
        self.drawn.load(Ordering::Relaxed)
    }

    pub(crate) fn mark_drawn(&self) {
        if !self.drawn.load(Ordering::Relaxed) {
            self.drawn.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn queue_state_is_at_least_urgent(&self) -> bool {
        self.queue_state.load(Ordering::Relaxed) >= URGENT
    }

    /// Returns this pipeline's static cold-start wait rule without waiting
    /// for DXIL translation or host PSO compilation.
    pub(crate) fn class(&self) -> WaitRule {
        *self.class.get_or_init(|| {
            if self.shaders.iter().any(|s| s.stage == "compute") {
                return WaitRule::Compute;
            }
            let stages: Vec<(&str, &str, crate::segment_hazard::WriteFlags)> = self
                .shaders
                .iter()
                .map(|s| (s.stage, s.hash.as_str(), s.static_writes()))
                .collect();
            crate::pipeline_wait::classify_pipeline_stages(&stages)
        })
    }

    #[cfg(test)]
    pub(crate) fn shaders(&self) -> &[Arc<Shader>] {
        &self.shaders
    }

    fn make(&self) {
        self.make_for(None);
    }

    fn make_for(&self, expected_seq: Option<u64>) {
        // Build outside `OnceLock` so a replacement worker after an abandoned
        // claim does not block on the stuck initializer inside `get_or_init`.
        if self.made.get().is_none() {
            #[cfg(test)]
            if let Some(hook) = &self.make_hook {
                let attempt = self.test_attempts.fetch_add(1, Ordering::AcqRel);
                hook(attempt);
            }
            if self.made.get().is_none() {
                let built = if let Some(reason) = skip_reason(&self.shaders) {
                    match reason {
                        SkipReason::Denied(hash) => tracing::warn!(
                            hash,
                            key = %self.key,
                            shaders = ?self.shaders,
                            "pipeline not built: its shader is in VICTORY_DENY_PIPELINES"
                        ),
                        SkipReason::LeftOut(hash) => tracing::info!(
                            hash,
                            key = %self.key,
                            shaders = ?self.shaders,
                            "pipeline not built: its shader is in VICTORY_LEAVE_OUT"
                        ),
                        SkipReason::RtSkin => tracing::info!(
                            key = %self.key,
                            shaders = ?self.shaders,
                            "pipeline not built: RT skinning pass left out without BVH (VICTORY_SKIP_RT_SKIN=1)"
                        ),
                    }
                    None
                } else {
                    HostPipeline::new(&self.shaders, self.graphics.as_deref())
                };
                #[cfg(test)]
                if let Some(hook) = &self.before_publish_hook {
                    hook(expected_seq, built.is_some());
                }
                // Serialize `claim_seq` checks with `made.set(...)` under `publish_lock`
                // so a timed-out worker cannot pass the check right before an abandon
                // and overwrite a retry's slot with `None`.
                let _pub_guard = self.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                if expected_seq.is_none_or(|seq| {
                    built.is_some() || self.claim_seq.load(Ordering::Acquire) == seq
                }) {
                    let _ = self.made.set(built);
                }
            }
        }
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }

    /// Claimed longer ago than any compile takes (`ABANDONED_US`): the worker
    /// that took it is gone. Above two minutes: prewarming 2,500 pipelines
    /// keeps eight workers busy for minutes, and one of them may sit claimed
    /// that long under load (the slowest compile seen is 3.4 s).
    fn abandoned_at(&self, now_us: u64) -> Option<u64> {
        let claimed = self.claimed_us.load(Ordering::Relaxed);
        (claimed != 0 && now_us.saturating_sub(claimed) > abandoned_threshold_us())
            .then_some(claimed)
    }

    fn abandoned(&self) -> bool {
        self.abandoned_at(crate::host::now_us()).is_some()
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// The hashes of the shaders `p` is made of (victory-nv-lite 2c4b6f5d).
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// not translate, else "denied shader <hash>", "refused" or "being made";
/// `None` if it has one.
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            if let Some(reason) = skip_reason(&p.shaders) {
                return Some(match reason {
                    SkipReason::Denied(hash) => format!("denied shader {hash}"),
                    SkipReason::LeftOut(hash) => format!("left out shader {hash} (VICTORY_LEAVE_OUT)"),
                    SkipReason::RtSkin => "RT skinning without BVH (VICTORY_SKIP_RT_SKIN=1)".into(),
                });
            }
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

const MAX_EXTRA_WORKERS: usize = 24;
static NEXT_CLAIM_SEQ: AtomicU64 = AtomicU64::new(0);
static TARGET_WORKERS: AtomicUsize = AtomicUsize::new(0);
static LIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static TOTAL_WORKERS: AtomicUsize = AtomicUsize::new(0);
static NEXT_WORKER_ID: AtomicUsize = AtomicUsize::new(0);
static LOGGED_POOL_EXHAUSTED: AtomicBool = AtomicBool::new(false);
static BOOT_WARM_ACTIVE: AtomicBool = AtomicBool::new(false);
static URGENT_WAITERS: AtomicUsize = AtomicUsize::new(0);

enum AbandonOutcome {
    Requeued,
    DroppedSpeculative { hit_zero_waiting: bool },
    ResolvedNone { hit_zero_waiting: bool },
}

fn abandon_under_queue(
    queue: &mut Queue,
    p: &Arc<Pending>,
    claimed: u64,
    expect_seq: Option<u64>,
    mut is_speculative: bool,
) -> Option<AbandonOutcome> {
    let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
    if p.made.get().is_some()
        || p.queue_state.load(Ordering::Relaxed) != MAKING
        || p.claimed_us.load(Ordering::Relaxed) != claimed
    {
        return None;
    }
    if let Some(seq) = expect_seq {
        if p.claim_seq.load(Ordering::Relaxed) != seq {
            return None;
        }
    } else {
        let current_seq = p.claim_seq.load(Ordering::Relaxed);
        if let Some(pos) = queue.in_flight.iter().position(|e| e.seq == current_seq) {
            let entry = queue.in_flight.swap_remove(pos);
            is_speculative |= entry.is_speculative;
            let prev_live = LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev_live > 0);
            if entry.is_early
                && queue.early_cap.is_some()
                && (!queue.early.is_empty() || !queue.speculative.is_empty())
            {
                AVAILABLE.notify_one();
            }
        }
    }
    if is_speculative && !p.used.load(Ordering::Relaxed) {
        // Unused cold speculative compute hung past the timeout: return to
        // NOT_QUEUED with abandoned_count=1 so it never auto-requeues unless
        // the title actually requests it later.
        p.abandoned_count.fetch_add(1, Ordering::AcqRel);
        p.claimed_us.store(0, Ordering::Relaxed);
        p.claim_seq.store(0, Ordering::Relaxed);
        p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        p.speculative_queued.store(false, Ordering::Relaxed);
        let hit_zero_waiting = p.in_waiting.swap(false, Ordering::Relaxed)
            && WAITING.fetch_sub(1, Ordering::Relaxed) == 1;
        return Some(AbandonOutcome::DroppedSpeculative { hit_zero_waiting });
    }
    if p.abandoned_count.fetch_add(1, Ordering::AcqRel) == 0 {
        p.claimed_us.store(0, Ordering::Relaxed);
        p.claim_seq.store(0, Ordering::Relaxed);
        p.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        if queue.push(p, REQUESTED).is_some() {
            if !p.in_waiting.swap(true, Ordering::Relaxed) {
                PEAK.fetch_max(
                    WAITING.fetch_add(1, Ordering::Relaxed) + 1,
                    Ordering::Relaxed,
                );
            }
            AVAILABLE.notify_one();
            Some(AbandonOutcome::Requeued)
        } else {
            None
        }
    } else {
        // Replacement attempt also timed out: cap retries and resolve `None`
        // so frames drop draws instead of stalling indefinitely.
        p.claimed_us.store(0, Ordering::Relaxed);
        p.claim_seq.store(0, Ordering::Relaxed);
        let _ = p.made.set(None);
        let hit_zero_waiting = p.in_waiting.swap(false, Ordering::Relaxed)
            && WAITING.fetch_sub(1, Ordering::Relaxed) == 1;
        Some(AbandonOutcome::ResolvedNone { hit_zero_waiting })
    }
}

/// Atomically reserves an active slot in `LIVE_WORKERS` while strictly `< TARGET_WORKERS`.
fn try_reserve_live_worker() -> bool {
    let target = TARGET_WORKERS.load(Ordering::Acquire);
    let mut cur = LIVE_WORKERS.load(Ordering::Acquire);
    while cur < target {
        match LIVE_WORKERS.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                LOGGED_POOL_EXHAUSTED.store(false, Ordering::Relaxed);
                return true;
            }
            Err(observed) => cur = observed,
        }
    }
    false
}

/// Atomically retires one active slot in `LIVE_WORKERS` while strictly `> TARGET_WORKERS`.
fn try_retire_surplus_worker() -> bool {
    let target = TARGET_WORKERS.load(Ordering::Acquire);
    let mut cur = LIVE_WORKERS.load(Ordering::Acquire);
    while cur > target {
        match LIVE_WORKERS.compare_exchange_weak(
            cur,
            cur - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
    false
}

/// Adjusts `TARGET_WORKERS` between `normal_worker_count` and
/// `VICTORY_PIPELINE_URGENT_WORKERS` while urgent queues or waiters are active.
/// Returns `true` when the target increased (caller should call
/// [`ensure_worker_capacity`] outside the `QUEUE` lock).
fn update_worker_target_under_queue(queue: &Queue) -> bool {
    if BOOT_WARM_ACTIVE.load(Ordering::Acquire) || TARGET_WORKERS.load(Ordering::Acquire) == 0 {
        return false;
    }
    let procs = logical_processors();
    let Some(urgent_w) = crate::pipeline_wait::urgent_worker_count(procs) else {
        return false;
    };
    let normal = normal_worker_count(procs);
    let need_boost = URGENT_WAITERS.load(Ordering::Acquire) > 0
        || queue
            .urgent
            .iter()
            .any(|p| p.queue_state.load(Ordering::Relaxed) == URGENT);
    let desired = if need_boost { urgent_w.max(normal) } else { normal };
    let prev = TARGET_WORKERS.swap(desired, Ordering::AcqRel);
    if desired > prev {
        crate::pipeline_wait::record_worker_boost(desired as u64);
        AVAILABLE.notify_all();
        true
    } else if desired < prev {
        AVAILABLE.notify_all();
        false
    } else {
        false
    }
}

/// RAII guard tracking an active `wait_critical` thread for dynamic `URGENT`
/// worker boosting.
struct UrgentWaiterGuard;

impl UrgentWaiterGuard {
    fn enter() -> Self {
        URGENT_WAITERS.fetch_add(1, Ordering::AcqRel);
        let need_spawn = {
            let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            update_worker_target_under_queue(&queue)
        };
        if need_spawn {
            ensure_worker_capacity();
            AVAILABLE.notify_all();
        }
        Self
    }
}

impl Drop for UrgentWaiterGuard {
    fn drop(&mut self) {
        URGENT_WAITERS.fetch_sub(1, Ordering::AcqRel);
        let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let _ = update_worker_target_under_queue(&queue);
    }
}

/// Temporarily raises `TARGET_WORKERS` during boot warm-up and restores the
/// normal count on drop so surplus workers retire cleanly.
struct WorkerBoost {
    normal: usize,
    restored: bool,
}

impl WorkerBoost {
    fn enter(normal: usize, warm: usize) -> Self {
        BOOT_WARM_ACTIVE.store(true, Ordering::Release);
        if warm > normal {
            TARGET_WORKERS.store(warm, Ordering::Release);
            ensure_worker_capacity();
        }
        Self {
            normal,
            restored: false,
        }
    }

    /// Restores `TARGET_WORKERS` while the caller already holds `QUEUE`.
    fn restore_under_queue(&mut self, queue: &mut Queue) {
        if !self.restored {
            self.restored = true;
            BOOT_WARM_ACTIVE.store(false, Ordering::Release);
            TARGET_WORKERS.store(self.normal, Ordering::Release);
            let _ = update_worker_target_under_queue(queue);
            AVAILABLE.notify_all();
        }
    }
}

impl Drop for WorkerBoost {
    fn drop(&mut self) {
        if !self.restored {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            self.restore_under_queue(&mut queue);
        }
    }
}

/// Atomically reserves a slot in `TOTAL_WORKERS` while strictly `< max_total`.
fn try_reserve_total_worker(max_total: usize) -> bool {
    let mut cur = TOTAL_WORKERS.load(Ordering::Acquire);
    while cur < max_total {
        match TOTAL_WORKERS.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return true,
            Err(observed) => cur = observed,
        }
    }
    false
}

/// Ensures up to `TARGET_WORKERS` non-abandoned worker threads exist while
/// keeping total threads bounded by `TARGET_WORKERS + MAX_EXTRA_WORKERS`.
fn ensure_worker_capacity() {
    let target = TARGET_WORKERS.load(Ordering::Acquire);
    let max_total = target + MAX_EXTRA_WORKERS;
    while LIVE_WORKERS.load(Ordering::Acquire) < target
        && TOTAL_WORKERS.load(Ordering::Acquire) < max_total
    {
        if !spawn_worker_one(true) {
            break;
        }
    }
}

/// When every live worker slot AND the replacement-thread cap are occupied by
/// permanently stuck builds, no worker remains to drain `requested`/`early`; fail
/// queued jobs cleanly to `None` so frames drop draws instead of stranding.
fn fail_queued_if_pool_exhausted() -> usize {
    if !workers() || LIVE_WORKERS.load(Ordering::Acquire) > 0 {
        return 0;
    }
    ensure_worker_capacity();
    if LIVE_WORKERS.load(Ordering::Acquire) > 0 {
        return 0;
    }
    let mut resolved = 0usize;
    let mut hit_zero = false;
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if LIVE_WORKERS.load(Ordering::Acquire) > 0 || !queue.in_flight.is_empty() {
            return 0;
        }
        for cand in std::mem::take(&mut queue.urgent)
            .into_iter()
            .chain(std::mem::take(&mut queue.requested))
            .chain(std::mem::take(&mut queue.early))
            .chain(std::mem::take(&mut queue.speculative))
        {
            {
                let _pub_guard = cand.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                if cand.made.get().is_none() {
                    cand.queue_state.store(MAKING, Ordering::Relaxed);
                    cand.claimed_us.store(0, Ordering::Relaxed);
                    cand.claim_seq.store(0, Ordering::Relaxed);
                    let _ = cand.made.set(None);
                    resolved += 1;
                }
            }
            if cand.in_waiting.swap(false, Ordering::Relaxed)
                && WAITING.fetch_sub(1, Ordering::Relaxed) == 1
            {
                hit_zero = true;
            }
        }
    }
    if resolved == 0 {
        return 0;
    }
    {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    LOGGED_POOL_EXHAUSTED.store(true, Ordering::Relaxed);
    tracing::error!(
        count = resolved,
        total_workers = TOTAL_WORKERS.load(Ordering::Acquire),
        "pipeline worker pool exhausted at replacement cap; resolved queued jobs to none"
    );
    if hit_zero {
        drained();
    }
    resolved
}

/// Scans every active `in_flight` worker claim and retires any worker whose claim
/// exceeded [`abandoned_threshold_us`] (even if its `Pending` was completed on another
/// thread such as `now()`), requeuing/failing pending jobs once and spawning replacement
/// workers so hung builds cannot exhaust the pool.
fn sweep_abandoned(now_us: u64) -> usize {
    if !workers() {
        return 0;
    }
    let threshold = abandoned_threshold_us();
    let mut requeued = Vec::new();
    let mut dropped_speculative = Vec::new();
    let mut resolved = Vec::new();
    let mut hit_zero_waiting = false;
    let mut retired = 0usize;
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let mut idx = 0;
        while idx < queue.in_flight.len() {
            let (cand, seq, worker_claimed_us, was_early, was_speculative) = {
                let e = &queue.in_flight[idx];
                (
                    e.pending.clone(),
                    e.seq,
                    e.claimed_us,
                    e.is_early,
                    e.is_speculative,
                )
            };
            if now_us.saturating_sub(worker_claimed_us) <= threshold {
                idx += 1;
                continue;
            }
            queue.in_flight.swap_remove(idx);
            let prev_live = LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev_live > 0);
            retired += 1;
            if was_early
                && queue.early_cap.is_some()
                && (!queue.early.is_empty() || !queue.speculative.is_empty())
            {
                AVAILABLE.notify_one();
            }
            if cand.made.get().is_none() && cand.claim_seq.load(Ordering::Relaxed) == seq {
                match abandon_under_queue(
                    &mut queue,
                    &cand,
                    worker_claimed_us,
                    Some(seq),
                    was_speculative,
                ) {
                    Some(AbandonOutcome::Requeued) => requeued.push(cand),
                    Some(AbandonOutcome::DroppedSpeculative { hit_zero_waiting: hit }) => {
                        hit_zero_waiting |= hit;
                        dropped_speculative.push(cand);
                    }
                    Some(AbandonOutcome::ResolvedNone { hit_zero_waiting: hit }) => {
                        hit_zero_waiting |= hit;
                        resolved.push(cand);
                    }
                    None => {}
                }
            }
        }
    }
    if !resolved.is_empty() {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
    for cand in &resolved {
        tracing::error!(
            key = %cand.key,
            "a pipeline hung two workers past the timeout; answered none"
        );
    }
    for cand in &requeued {
        tracing::warn!(
            key = %cand.key,
            "a pipeline claimed by a worker that never answered is queued again"
        );
    }
    if !dropped_speculative.is_empty() {
        crate::pipeline_wait::record_early_cs_dropped(dropped_speculative.len() as u64);
        for cand in &dropped_speculative {
            tracing::warn!(
                key = %cand.key,
                "a cold speculative compute pipeline hung a worker past the timeout; dropped until requested"
            );
        }
    }
    if retired > 0 || !requeued.is_empty() || !resolved.is_empty() || !dropped_speculative.is_empty() {
        ensure_worker_capacity();
    }
    let cap_resolved = fail_queued_if_pool_exhausted();
    if hit_zero_waiting && cap_resolved == 0 {
        drained();
    }
    requeued.len() + resolved.len() + dropped_speculative.len() + cap_resolved
}

/// Requeues a `MAKING` claim older than [`abandoned_threshold_us`] at most once so
/// frames stop stalling on a dead or hung worker without consuming all workers
/// on a deterministic hang.
fn recover_abandoned(p: &Arc<Pending>, now_us: u64) -> bool {
    if p.made.get().is_some() {
        return false;
    }
    let Some(claimed) = p.abandoned_at(now_us) else {
        return false;
    };
    if !workers() {
        if p.claimed_us
            .compare_exchange(
                claimed,
                crate::host::now_us(),
                Ordering::AcqRel,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            if p.abandoned_count.fetch_add(1, Ordering::AcqRel) == 0 {
                p.make();
                return true;
            }
            {
                let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                let _ = p.made.set(None);
            }
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        return false;
    }
    let outcome = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        abandon_under_queue(&mut queue, p, claimed, None, false)
    };
    ensure_worker_capacity();
    let cap_resolved = fail_queued_if_pool_exhausted();
    match outcome {
        Some(AbandonOutcome::ResolvedNone { hit_zero_waiting }) => {
            {
                let (lock, done) = &DONE;
                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                done.notify_all();
            }
            if hit_zero_waiting && cap_resolved == 0 {
                drained();
            }
            tracing::error!(
                key = %p.key,
                "a pipeline hung two workers past the timeout; answered none"
            );
            false
        }
        Some(AbandonOutcome::DroppedSpeculative { hit_zero_waiting }) => {
            crate::pipeline_wait::record_early_cs_dropped(1);
            if hit_zero_waiting && cap_resolved == 0 {
                drained();
            }
            tracing::warn!(
                key = %p.key,
                "a cold speculative compute pipeline hung a worker past the timeout; dropped until requested"
            );
            false
        }
        Some(AbandonOutcome::Requeued) => {
            tracing::warn!(
                key = %p.key,
                "a pipeline claimed by a worker that never answered is queued again"
            );
            true
        }
        None => false,
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use using its static [`WaitRule`].
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    ready_with_rule(p, p.class())
}

/// The host pipeline if it is made (or is made within the applicable budget),
/// applying the effective [`WaitRule`] (`Compute`, `GraphicsWrite`,
/// `TargetOffscreen`, `TargetFirstWrite`, `BakeFallback`, or `GraphicsPlain`).
pub(crate) fn ready_with_rule(p: &Arc<Pending>, rule: WaitRule) -> Option<&HostPipeline> {
    if deny_if_listed(p) {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        if !p.shaders.is_empty() {
            super::warm_store::note(&p.key, &p.shaders, p.graphics.as_deref());
        }
    }
    if p.made.get().is_none() {
        let plan = crate::pipeline_wait::decide_wait_plan(
            rule,
            crate::pipeline_wait::compute_wait_budget(),
        );
        let priority = if plan.priority_bump && !p.no_wait { URGENT } else { REQUESTED };
        let _ = start(p, priority);
        if p.no_wait {
            // Dropped while being made (`VICTORY_RESOLVE_NO_WAIT=1`).
            let n = NOT_WAITED.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_power_of_two() {
                tracing::info!(
                    n,
                    being_made = WAITING.load(Ordering::Relaxed),
                    "ray-tracing resolves dropped while their pipeline is being made, not waited for (VICTORY_RESOLVE_NO_WAIT=1)"
                );
            }
        } else if let Some(budget) = plan.per_pipeline_wait {
            wait_critical(p, rule, budget);
        } else {
            wait(p, crate::frame::current(), rule);
        }
    }
    // Recover stalled workers (either this pipeline's own claim or other active
    // claims occupying the worker pool) so unrelated work still drains.
    if p.made.get().is_none() {
        let now_us = crate::host::now_us();
        if p.abandoned() {
            recover_abandoned(p, now_us);
        }
        sweep_abandoned(now_us);
    }
    p.made.get()?.as_ref()
}

/// Non-blocking urgent promotion at `SetPipelineState` bind time so workers
/// start compiling critical pipelines before the first dispatch/draw waits.
pub(crate) fn start_urgent_nowait(p: &Arc<Pending>) {
    if p.made.get().is_some()
        || p.queue_state.load(Ordering::Relaxed) >= URGENT
        || deny_if_listed(p)
    {
        return;
    }
    if start(p, URGENT) {
        crate::pipeline_wait::record_bind_bump();
    }
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if deny_if_listed(p) {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

static SPECULATIVE_COUNT: AtomicUsize = AtomicUsize::new(0);
static SPECULATIVE_WORLD_FRAMES: AtomicU64 = AtomicU64::new(0);
static SPECULATIVE_STOPPED: AtomicBool = AtomicBool::new(false);
const SPECULATIVE_WORLD_FRAME_DRAWS: u64 = 500;
const SPECULATIVE_STOP_AFTER_WORLD_FRAMES: u64 = 3;

/// At the title's creation of a pipeline:
/// 1. Starts it at `EARLY` if an earlier run drew/dispatched with it (`wanted_early`).
/// 2. Otherwise, on a cold cache (`initial_early_count < 64`) with
///    `VICTORY_PIPELINE_EARLY_COMPUTE` enabled, speculatively queues eligible
///    compute pipelines into the lowest-priority `SPECULATIVE` tier during
///    loading (without recording them in `early-pipelines.txt` or `warm_store`
///    until actually used).
pub(crate) fn early(p: &Arc<Pending>, is_builder: bool, walk_held: bool) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        if p.made.get().is_some() || p.queue_state.load(Ordering::Relaxed) >= EARLY {
            return;
        }
        super::warm_store::note(&p.key, &p.shaders, p.graphics.as_deref());
        if deny_if_listed(p) {
            return;
        }
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        let _ = start(p, EARLY);
        return;
    }
    let Some(cap) = crate::pipeline_wait::early_compute_cap() else {
        return;
    };
    if SPECULATIVE_STOPPED.load(Ordering::Relaxed)
        || p.graphics.is_some()
        || p.shaders.len() != 1
        || p.shaders[0].stage != "compute"
        || p.made.get().is_some()
        || p.queue_state.load(Ordering::Relaxed) >= SPECULATIVE
        || (is_builder && !super::builder_allowed())
        || walk_held
        || super::library::initial_early_count() >= crate::pipeline_wait::COLD_EARLY_LIST_MAX
        || !p.shaders[0].has_dxil_part()
        || deny_if_listed(p)
    {
        return;
    }
    let mut cur = SPECULATIVE_COUNT.load(Ordering::Relaxed);
    loop {
        if cur >= cap {
            return;
        }
        match SPECULATIVE_COUNT.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(obs) => cur = obs,
        }
    }
    if !start(p, SPECULATIVE) {
        SPECULATIVE_COUNT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Drops un-started `SPECULATIVE` entries from `queue.speculative`, returning
/// them to `NOT_QUEUED` once world rendering has started so unused speculative
/// compiles do not burn CPU during gameplay.
fn drop_unstarted_speculative(queue: &mut Queue) -> usize {
    let mut dropped = 0usize;
    while let Some(p) = queue.speculative.pop_front() {
        if p.made.get().is_none()
            && p.queue_state
                .compare_exchange(SPECULATIVE, NOT_QUEUED, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            p.speculative_queued.store(false, Ordering::Relaxed);
            if p.in_waiting.swap(false, Ordering::Relaxed)
                && WAITING.fetch_sub(1, Ordering::Relaxed) == 1
            {
                PEAK.store(0, Ordering::Relaxed);
            }
            dropped += 1;
        }
    }
    dropped
}

/// Called once per presented frame; stops cold speculative compute precompile
/// and drops remaining un-started `SPECULATIVE` jobs after 3 world frames
/// (`>= 500` draws each) have presented.
pub(crate) fn note_frame_presented(draws_this_frame: u64) {
    if SPECULATIVE_STOPPED.load(Ordering::Relaxed)
        || crate::pipeline_wait::early_compute_cap().is_none()
        || draws_this_frame < SPECULATIVE_WORLD_FRAME_DRAWS
    {
        return;
    }
    let wf = SPECULATIVE_WORLD_FRAMES.fetch_add(1, Ordering::AcqRel) + 1;
    if wf >= SPECULATIVE_STOP_AFTER_WORLD_FRAMES
        && !SPECULATIVE_STOPPED.swap(true, Ordering::AcqRel)
    {
        let dropped = {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            drop_unstarted_speculative(&mut queue)
        };
        if dropped > 0 {
            crate::pipeline_wait::record_early_cs_dropped(dropped as u64);
            tracing::info!(
                dropped,
                world_frames = wf,
                "stopped cold speculative compute precompile after world frames presented"
            );
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WarmOptions {
    timeout: Duration,
    progress_every: Duration,
    drop_on_timeout: bool,
    after_early_workers: Option<usize>,
    after_early_window: Duration,
    /// Stop waiting once only in-flight pipelines are left and none has
    /// finished for this long (`Duration::ZERO` = wait up to `timeout`).
    stall: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WarmSummary {
    total: usize,
    made: u64,
    loaded: u64,
    denied: usize,
    failed: usize,
    remaining: usize,
    dropped: usize,
    in_flight: usize,
    timed_out: bool,
    /// Released early by `stall`: only in-flight pipelines were left and
    /// none of them finished in time.
    stalled: bool,
}

/// Drops un-started `EARLY` entries from `queue.early` on warm-up timeout,
/// returning them to `NOT_QUEUED` so they do not saturate workers during title
/// startup and will be queued on demand when the title later asks.
fn drop_unstarted_early(queue: &mut Queue) -> usize {
    let mut dropped = 0usize;
    while let Some(p) = queue.early.pop_front() {
        if p.made.get().is_none()
            && p.queue_state
                .compare_exchange(EARLY, NOT_QUEUED, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            if p.in_waiting.swap(false, Ordering::Relaxed)
                && WAITING.fetch_sub(1, Ordering::Relaxed) == 1
            {
                PEAK.store(0, Ordering::Relaxed);
            }
            dropped += 1;
        }
    }
    dropped
}

/// Arms the post-boot `EARLY` worker cap under `queue` if configured and
/// narrower than `normal` workers; returns `(capped_workers, window_secs)`
/// when armed.
fn arm_early_cap_under_queue(
    queue: &mut Queue,
    after_workers: Option<usize>,
    window: Duration,
    normal: usize,
) -> Option<(usize, u64)> {
    let max_workers = after_workers?;
    if window.is_zero() || max_workers >= normal {
        return None;
    }
    queue.early_cap = Some(EarlyCap {
        max_workers,
        until: Instant::now() + window,
    });
    AVAILABLE.notify_all();
    Some((max_workers, window.as_secs()))
}

fn arm_early_cap_if_configured(after_workers: Option<usize>, window: Duration, normal: usize) {
    let Some(max_workers) = after_workers else {
        return;
    };
    if window.is_zero() || max_workers >= normal {
        return;
    }
    let armed = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        arm_early_cap_under_queue(&mut queue, Some(max_workers), window, normal)
    };
    if let Some((early_workers, window_secs)) = armed {
        tracing::info!(
            early_workers,
            normal_workers = normal,
            window_secs,
            "post-boot early pipeline worker cap active (VICTORY_WARM_AFTER_WORKERS)"
        );
    }
}

/// Hands `batch` to the compile workers with boosted concurrency and blocks
/// until every pipeline resolves or `opts.timeout` elapses, whichever comes
/// first. On timeout, un-started `EARLY` entries are dropped by default so the
/// title starts without a warm-up backlog competing for CPU during init
/// (already in-flight items finish naturally; dropped items build on demand
/// when the title asks).
fn warm_batch(batch: Vec<Arc<Pending>>, listed: usize, opts: WarmOptions) -> WarmSummary {
    let total = batch.len();
    let procs = logical_processors();
    let normal = normal_worker_count(procs);
    let warm = warm_worker_count(procs);
    let pool_ok = workers();
    let mut boost = pool_ok.then(|| WorkerBoost::enter(normal, warm));
    let active_workers = if pool_ok {
        LIVE_WORKERS.load(Ordering::Acquire).max(normal)
    } else {
        1
    };

    let made0 = super::library::MADE.load(Ordering::Relaxed);
    let loaded0 = super::library::LOADED.load(Ordering::Relaxed);

    tracing::info!(
        pipelines = total,
        listed,
        timeout_secs = opts.timeout.as_secs(),
        stall_secs = opts.stall.as_secs(),
        workers = active_workers,
        normal_workers = normal,
        drop_on_timeout = opts.drop_on_timeout,
        "boot pipeline warm-up starting"
    );

    let started = Instant::now();
    if pool_ok {
        for p in &batch {
            if deny_if_listed(p) {
                continue;
            }
            if p.made.get().is_none() && p.queue_state.load(Ordering::Relaxed) < EARLY {
                super::library::EARLY.fetch_add(1, Ordering::Relaxed);
                start(p, EARLY);
            }
        }
    } else {
        // Fallback if spawning worker threads failed: compile inline up to timeout.
        for p in &batch {
            if started.elapsed() >= opts.timeout {
                break;
            }
            if deny_if_listed(p) {
                continue;
            }
            if p.made.get().is_none() {
                super::library::EARLY.fetch_add(1, Ordering::Relaxed);
                p.make();
            }
        }
    }

    // Resolved count and when it last changed, for the stall check.
    let resolved_now = || batch.iter().filter(|p| p.made.get().is_some()).count();
    let mut stalled = false;
    let mut last_resolved = 0usize;
    let mut last_resolved_at = started;

    let snapshot = || -> (u64, u64, usize, usize, usize, usize) {
        let mut denied_n = 0usize;
        let mut resolved = 0usize;
        let mut succeeded = 0usize;
        let mut in_flight = 0usize;
        for p in &batch {
            match p.made.get() {
                None => {
                    if p.queue_state.load(Ordering::Relaxed) == MAKING {
                        in_flight += 1;
                    }
                }
                Some(Some(_)) => {
                    resolved += 1;
                    succeeded += 1;
                }
                Some(None) => {
                    resolved += 1;
                    if skip_reason(&p.shaders).is_some() {
                        denied_n += 1;
                    }
                }
            }
        }
        let failed = resolved.saturating_sub(succeeded).saturating_sub(denied_n);
        let remaining = total.saturating_sub(resolved);
        let made = super::library::MADE
            .load(Ordering::Relaxed)
            .saturating_sub(made0);
        let loaded = super::library::LOADED
            .load(Ordering::Relaxed)
            .saturating_sub(loaded0);
        (made, loaded, denied_n, failed, remaining, in_flight)
    };

    let mut last_progress = started;
    let mut last_sweep = started;
    let mut next_unresolved = 0usize;
    let sweep_every =
        Duration::from_micros(abandoned_threshold_us().min(500_000) / 2).max(Duration::from_millis(20));
    if pool_ok {
        loop {
            while next_unresolved < total && batch[next_unresolved].made.get().is_some() {
                next_unresolved += 1;
            }
            if next_unresolved >= total || started.elapsed() >= opts.timeout {
                break;
            }
            if last_progress.elapsed() >= opts.progress_every {
                last_progress = Instant::now();
                let (made, loaded, denied_n, failed, remaining, _) = snapshot();
                tracing::info!(
                    elapsed_s = format_args!("{:.1}", started.elapsed().as_secs_f64()),
                    made,
                    loaded,
                    denied = denied_n,
                    failed,
                    remaining,
                    total,
                    "boot pipeline warm-up progress"
                );
            }
            if last_sweep.elapsed() >= sweep_every {
                last_sweep = Instant::now();
                // Recover any pipeline that hangs past `ABANDONED_US` identically
                // to in-game recovery so a hung shader cannot stall warm-up forever.
                let _ = sweep_abandoned(crate::host::now_us());
                if !opts.stall.is_zero() {
                    let resolved = resolved_now();
                    if resolved != last_resolved {
                        last_resolved = resolved;
                        last_resolved_at = Instant::now();
                    } else if last_resolved_at.elapsed() >= opts.stall
                        && only_in_flight_left(&batch)
                    {
                        stalled = true;
                        log_stalled(&batch, last_resolved_at.elapsed());
                        break;
                    }
                }
                continue;
            }
            let rest = opts.timeout.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            let until_sweep = sweep_every.saturating_sub(last_sweep.elapsed());
            let until_progress = opts.progress_every.saturating_sub(last_progress.elapsed());
            let step = rest.min(until_sweep).min(until_progress).max(Duration::from_millis(1));
            let (lock, done) = &DONE;
            let held = lock.lock().unwrap_or_else(|e| e.into_inner());
            if batch[next_unresolved].made.get().is_none() {
                let _ = done
                    .wait_timeout(held, step)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    // Atomically drop un-started warm-up entries (on timeout), arm any post-boot
    // EARLY worker cap, and restore the normal worker count before starting the title.
    let mut dropped = 0usize;
    let mut capped_early = None;
    if pool_ok {
        let timed_out_now = next_unresolved < total;
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if timed_out_now && opts.drop_on_timeout {
            dropped = drop_unstarted_early(&mut queue);
        }
        capped_early = arm_early_cap_under_queue(
            &mut queue,
            opts.after_early_workers,
            opts.after_early_window,
            normal,
        );
        if let Some(b) = boost.as_mut() {
            b.restore_under_queue(&mut queue);
        }
    }
    drop(boost);

    if dropped > 0 {
        let _ = super::library::EARLY.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
            Some(v.saturating_sub(dropped as u64))
        });
    }

    let (made, loaded, denied_n, failed, remaining, in_flight) = snapshot();
    let timed_out = remaining > 0 && !stalled;
    if !pool_ok && timed_out && opts.drop_on_timeout {
        dropped = remaining;
    }
    let deferred_queued = remaining.saturating_sub(dropped).saturating_sub(in_flight);
    let elapsed = started.elapsed();
    tracing::info!(
        elapsed_s = format_args!("{:.2}", elapsed.as_secs_f64()),
        timed_out,
        total,
        made,
        loaded,
        denied = denied_n,
        failed,
        remaining,
        dropped,
        in_flight,
        deferred_queued,
        stalled,
        workers = normal,
        after_early_workers = ?capped_early.map(|(w, _)| w),
        after_early_secs = ?capped_early.map(|(_, s)| s),
        "boot pipeline warm-up finished"
    );
    if dropped > 0 {
        tracing::info!(
            dropped,
            in_flight,
            "boot pipeline warm-up timed out; dropped un-started early pipelines to build on demand"
        );
    } else if deferred_queued > 0 {
        tracing::info!(
            deferred_queued,
            in_flight,
            "boot pipeline warm-up timed out; leaving remaining early pipelines queued (VICTORY_WARM_DROP_ON_TIMEOUT=0)"
        );
    }
    if let Some((early_workers, window_secs)) = capped_early {
        tracing::info!(
            early_workers,
            normal_workers = normal,
            window_secs,
            "post-boot early pipeline worker cap active (VICTORY_WARM_AFTER_WORKERS)"
        );
    }

    WarmSummary {
        total,
        made,
        loaded,
        denied: denied_n,
        failed,
        remaining,
        dropped,
        in_flight,
        timed_out,
        stalled,
    }
}

/// Whether every unresolved pipeline in `batch` is claimed by a worker
/// (`MAKING`): nothing is left to start, so waiting only waits on them.
fn only_in_flight_left(batch: &[Arc<Pending>]) -> bool {
    batch
        .iter()
        .filter(|p| p.made.get().is_none())
        .all(|p| p.queue_state.load(Ordering::Relaxed) == MAKING)
}

/// Logs each pipeline the boot warm-up stops waiting for (`stall`).
fn log_stalled(batch: &[Arc<Pending>], idle: Duration) {
    let now_us = crate::host::now_us();
    for p in batch.iter().filter(|p| p.made.get().is_none()) {
        let claimed = p.claimed_us.load(Ordering::Relaxed);
        let making_s = if claimed == 0 {
            0.0
        } else {
            now_us.saturating_sub(claimed) as f64 / 1e6
        };
        tracing::warn!(
            key = %p.key,
            shaders = ?p.shaders,
            making_s = format_args!("{making_s:.1}"),
            idle_s = format_args!("{:.1}", idle.as_secs_f64()),
            "boot pipeline warm-up stopped waiting for a pipeline that does not finish (VICTORY_WARM_STALL_SECS); it keeps building in the background"
        );
    }
}

/// Blocking boot pipeline warm-up (`VICTORY_WARM_BLOCK_SECS=<N>`): called
/// before the title's main thread spawns so early pipelines load/compile at
/// full CPU before the title, its watchdog, or intro movies start.
pub(crate) fn warm_boot() {
    let after_workers =
        parse_warm_after_workers(std::env::var("VICTORY_WARM_AFTER_WORKERS").ok().as_deref());
    let after_window =
        parse_warm_after_secs(std::env::var("VICTORY_WARM_AFTER_SECS").ok().as_deref());
    let drop_on_timeout = parse_warm_drop_on_timeout(
        std::env::var("VICTORY_WARM_DROP_ON_TIMEOUT").ok().as_deref(),
    );
    let stall = parse_warm_stall_secs(std::env::var("VICTORY_WARM_STALL_SECS").ok().as_deref());
    let normal = normal_worker_count(logical_processors());

    let Some(secs) =
        parse_warm_block_secs(std::env::var("VICTORY_WARM_BLOCK_SECS").ok().as_deref())
    else {
        arm_early_cap_if_configured(after_workers, after_window, normal);
        return;
    };
    let Some(dir) = super::library::cache_dir() else {
        tracing::info!(
            timeout_secs = secs,
            "boot pipeline warm-up skipped: no pipeline cache directory configured"
        );
        arm_early_cap_if_configured(after_workers, after_window, normal);
        return;
    };
    let early_keys = super::library::early_keys();
    if early_keys.is_empty() {
        tracing::info!(
            timeout_secs = secs,
            "boot pipeline warm-up skipped: early pipeline list is empty"
        );
        arm_early_cap_if_configured(after_workers, after_window, normal);
        return;
    }
    let loaded = super::warm_store::load_for_keys(dir, &early_keys);
    if loaded.pipelines.is_empty() {
        tracing::info!(
            listed = early_keys.len(),
            timeout_secs = secs,
            skipped_incomplete = loaded.skipped,
            "boot pipeline warm-up skipped: no saved pipeline descriptors on disk yet (early-descs.bin will be populated during this run for the next launch)"
        );
        arm_early_cap_if_configured(after_workers, after_window, normal);
        return;
    }
    if loaded.skipped > 0 {
        tracing::warn!(
            skipped = loaded.skipped,
            loaded = loaded.pipelines.len(),
            "boot pipeline warm-up skipped incomplete or mismatched descriptor records"
        );
    }
    if crate::host::host().is_none() {
        tracing::warn!("boot pipeline warm-up skipped: no host D3D12 device");
        arm_early_cap_if_configured(after_workers, after_window, normal);
        return;
    }
    // Probe host view heap limit before any worker translates a shader so the
    // shader-cache fingerprint matches the live title run.
    crate::descriptor::host::probe_view_limit();
    let _ = super::library::preload();

    register_boot_warmed(&loaded.pipelines);
    let summary = warm_batch(
        loaded.pipelines,
        early_keys.len(),
        WarmOptions {
            timeout: Duration::from_secs(secs),
            progress_every: Duration::from_secs(3),
            drop_on_timeout,
            after_early_workers: after_workers,
            after_early_window: after_window,
            stall,
        },
    );
    if summary.made > 0 {
        super::library::save(true);
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Whether one pipeline is waited for at most one budget over the whole
/// run, not one budget every frame (on by default; `VICTORY_PIPELINE_WAIT_ONCE=0`
/// waits as before). A pipeline whose make takes longer than the budget --
/// a driver compile of tens of seconds, or one that never ends -- otherwise
/// costs the whole budget in every frame a draw asks for it (measured
/// 11/26: 428.6 of a 527 ms world frame, 0 made in the window). After its
/// budget its draws are dropped until it is made, as with any pipeline past
/// the frame's budget. Ported from trustno1-coder/VIctory-NVIDIA (fxceless
/// issue #1181).
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

/// Bounded per-pipeline wait for critical pipelines (`Compute`, `GraphicsWrite`,
/// `TargetOffscreen`, `TargetFirstWrite`, `BakeFallback`) under
/// `VICTORY_PIPELINE_WAIT_COMPUTE=<ms>`, subject to any active per-frame
/// wall-clock cap (`VICTORY_PIPELINE_WAIT_FRAME_MS`) and temporarily boosting
/// workers (`VICTORY_PIPELINE_URGENT_WORKERS`) while waiting.
fn wait_critical(p: &Arc<Pending>, rule: WaitRule, budget: Duration) {
    if p.made.get().is_some() {
        return;
    }
    let per_pipeline_left = crate::pipeline_wait::remaining_per_pipeline_wait(
        budget,
        p.waited_us.load(Ordering::Relaxed),
        wait_once(),
    );
    if per_pipeline_left.is_zero() {
        return;
    }
    let frame = crate::frame::current();
    let frame_budget = crate::pipeline_wait::frame_wait_allowance(
        frame,
        crate::host::now_us(),
        rule,
        per_pipeline_left,
    );
    if frame_budget.allowed.is_zero() {
        if frame_budget.frame_capped {
            crate::pipeline_wait::record_frame_capped(rule);
        }
        return;
    }
    let left = frame_budget.allowed;
    let _urgent_guard = UrgentWaiterGuard::enter();
    let started = Instant::now();
    let mut last_sweep = started;
    let sweep_every = Duration::from_millis(500);
    loop {
        if p.made.get().is_some() {
            break;
        }
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        if last_sweep.elapsed() >= sweep_every {
            last_sweep = Instant::now();
            let now_us = crate::host::now_us();
            if p.abandoned_at(now_us).is_some() {
                recover_abandoned(p, now_us);
            }
            sweep_abandoned(now_us);
            if p.made.get().is_some() {
                break;
            }
        }
        let slice = rest.min(sweep_every).max(Duration::from_millis(1));
        let (lock, done) = &DONE;
        let held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_none() {
            let _ = done
                .wait_timeout(held, slice)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    drop(_urgent_guard);
    let elapsed = started.elapsed();
    let waited = elapsed.min(left);
    crate::pipeline_wait::frame_wait_finished(frame, frame_budget.from_bake_reserve, waited);
    let outcome = match p.made.get() {
        Some(Some(_)) => crate::pipeline_wait::WaitOutcome::Hit,
        Some(None) => crate::pipeline_wait::WaitOutcome::ResolvedNone,
        None => {
            if wait_once() {
                p.waited_us
                    .fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
            }
            if frame_budget.frame_capped {
                crate::pipeline_wait::record_frame_capped(rule);
            } else {
                static NAMED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
                let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
                let named = named.get_or_insert_with(Default::default);
                if named.len() < 64 && named.insert(Arc::as_ptr(p) as usize) {
                    let stages: Vec<String> = p
                        .shaders
                        .iter()
                        .map(|s| format!("{} {} {}", s.stage, s.hash, s.program_name().unwrap_or("?")))
                        .collect();
                    tracing::warn!(
                        ?stages,
                        rule = rule.label(),
                        graphics = p.graphics.is_some(),
                        waited = format_args!("{waited:?}"),
                        "a critical pipeline timed out waiting under VICTORY_PIPELINE_WAIT_COMPUTE"
                    );
                }
            }
            crate::pipeline_wait::WaitOutcome::TimedOut
        }
    };
    let elapsed_us = elapsed.as_micros() as u64;
    crate::pipeline_wait::record_wait(rule, elapsed_us, outcome);
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, elapsed_us);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, elapsed_us);
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64, rule: WaitRule) {
    if p.made.get().is_some() {
        return;
    }
    let budget = wait_budget();
    if budget.is_zero() {
        return;
    }
    // What is left of this pipeline's own budget ([`wait_once`]).
    let own = if wait_once() {
        let own = budget.saturating_sub(Duration::from_micros(p.waited_us.load(Ordering::Relaxed)));
        if own.is_zero() {
            return;
        }
        own
    } else {
        Duration::MAX
    };
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let shared = shared_budget();
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1).min(own);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let elapsed = started.elapsed();
    let waited = elapsed.min(left);
    let outcome = match p.made.get() {
        Some(Some(_)) => crate::pipeline_wait::WaitOutcome::Hit,
        Some(None) => crate::pipeline_wait::WaitOutcome::ResolvedNone,
        None => crate::pipeline_wait::WaitOutcome::TimedOut,
    };
    if wait_once() && p.made.get().is_none() {
        p.waited_us
            .fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    }
    if p.made.get().is_none() {
        // A pipeline the frame's budget ran out on: name it once, so a
        // permanent "being made" can be told from a slow compile.
        static NAMED: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
        let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        if named.len() < 64 && named.insert(p as *const Pending as usize) {
            let stages: Vec<String> = p
                .shaders
                .iter()
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            tracing::warn!(
                ?stages,
                graphics = p.graphics.is_some(),
                waited = format_args!("{waited:?}"),
                "a pipeline the frame's budget ran out on is still being made"
            );
        }
    }
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    let elapsed_us = elapsed.as_micros() as u64;
    crate::pipeline_wait::record_wait(rule, elapsed_us, outcome);
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, elapsed_us);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::PipelineWaitUs, elapsed_us);
}

const NOT_QUEUED: u8 = 0;
const SPECULATIVE: u8 = 1;
const EARLY: u8 = 2;
const REQUESTED: u8 = 3;
const URGENT: u8 = 4;
const MAKING: u8 = 5;

#[derive(Clone, Copy)]
struct EarlyCap {
    max_workers: usize,
    until: Instant,
}

enum PopResult {
    Job(Arc<Pending>, u64),
    EarlyCapped(Duration),
    Empty,
}

struct InFlight {
    pending: Arc<Pending>,
    seq: u64,
    claimed_us: u64,
    is_early: bool,
    is_speculative: bool,
}

/// `VICTORY_RESOLVE_NO_WAIT=1` (off unless set; after fxceless 52dfd12e):
/// per-material ray-tracing resolves are not waited for and are made in a
/// line of their own behind the pipelines draws ask for ([`Pending::no_wait`]).
fn resolve_no_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RESOLVE_NO_WAIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ray-tracing resolves are not waited for and queue in a line of their own (VICTORY_RESOLVE_NO_WAIT=1)");
        }
        on
    })
}

/// Dispatches dropped because their resolve was still being made
/// ([`Pending::no_wait`]), since the start.
static NOT_WAITED: AtomicU64 = AtomicU64::new(0);

/// How many workers may make ray-tracing resolves at once: all but a quarter
/// of the live ones, which stay free for the pipelines draws ask for.
fn resolve_limit() -> usize {
    let workers = LIVE_WORKERS.load(Ordering::Acquire).max(1);
    (workers - workers / 4).max(1)
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

struct Queue {
    speculative: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    urgent: VecDeque<Arc<Pending>>,
    /// Requested ray-tracing resolves ([`Pending::no_wait`]): hundreds at
    /// once and seconds each. In the line of requested pipelines every other
    /// pipeline a draw asked for stood behind them (fxceless 52dfd12e). At
    /// most [`resolve_limit`] are made at once.
    resolves: VecDeque<Arc<Pending>>,
    in_flight: Vec<InFlight>,
    early_cap: Option<EarlyCap>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            speculative: VecDeque::new(),
            early: VecDeque::new(),
            requested: VecDeque::new(),
            urgent: VecDeque::new(),
            resolves: VecDeque::new(),
            in_flight: Vec::new(),
            early_cap: None,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at lower priority.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        match priority {
            URGENT => self.urgent.push_back(p.clone()),
            REQUESTED if p.no_wait => self.resolves.push_back(p.clone()),
            REQUESTED => self.requested.push_back(p.clone()),
            EARLY => self.early.push_back(p.clone()),
            _ => self.speculative.push_back(p.clone()),
        }
        Some(prev == NOT_QUEUED)
    }

    fn claim(
        &mut self,
        p: Arc<Pending>,
        is_early: bool,
        is_speculative: bool,
    ) -> (Arc<Pending>, u64) {
        let seq = NEXT_CLAIM_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let claimed_at = crate::host::now_us().max(1);
        {
            let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.claim_seq.store(seq, Ordering::Release);
            p.claimed_us.store(claimed_at, Ordering::Release);
        }
        self.in_flight.push(InFlight {
            pending: p.clone(),
            seq,
            claimed_us: claimed_at,
            is_early,
            is_speculative,
        });
        (p, seq)
    }

    fn pop_at(&mut self, now: Instant) -> PopResult {
        while self
            .urgent
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != URGENT)
        {
            self.urgent.pop_front();
        }
        if let Some(p) = self.urgent.pop_front() {
            let (p, seq) = self.claim(p, false, false);
            return PopResult::Job(p, seq);
        }
        while self
            .requested
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != REQUESTED)
        {
            self.requested.pop_front();
        }
        if let Some(p) = self.requested.pop_front() {
            let (p, seq) = self.claim(p, false, false);
            return PopResult::Job(p, seq);
        }
        while self
            .resolves
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != REQUESTED)
        {
            self.resolves.pop_front();
        }
        if !self.resolves.is_empty()
            && self.in_flight.iter().filter(|e| e.pending.no_wait).count() < resolve_limit()
            && let Some(p) = self.resolves.pop_front()
        {
            let (p, seq) = self.claim(p, false, false);
            return PopResult::Job(p, seq);
        }
        // Discard early and speculative entries that were already promoted, dropped, or claimed.
        while self
            .early
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != EARLY)
        {
            self.early.pop_front();
        }
        while self
            .speculative
            .front()
            .is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != SPECULATIVE)
        {
            self.speculative.pop_front();
        }
        if self.early.is_empty() && self.speculative.is_empty() {
            return PopResult::Empty;
        }
        if let Some(cap) = self.early_cap {
            if now < cap.until {
                let in_flight_early = self.in_flight.iter().filter(|e| e.is_early).count();
                if in_flight_early >= cap.max_workers {
                    return PopResult::EarlyCapped(cap.until.saturating_duration_since(now));
                }
            } else {
                self.early_cap = None;
                AVAILABLE.notify_all();
            }
        }
        if let Some(p) = self.early.pop_front() {
            let (p, seq) = self.claim(p, true, false);
            return PopResult::Job(p, seq);
        }
        let p = self.speculative.pop_front().expect("checked non-empty above");
        let (p, seq) = self.claim(p, true, true);
        PopResult::Job(p, seq)
    }

    #[cfg(test)]
    fn pop(&mut self) -> Option<(Arc<Pending>, u64)> {
        match self.pop_at(Instant::now()) {
            PopResult::Job(p, seq) => Some((p, seq)),
            PopResult::EarlyCapped(_) | PopResult::Empty => None,
        }
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
/// Returns `true` if `p` was newly queued or promoted to `priority`.
fn start(p: &Arc<Pending>, priority: u8) -> bool {
    if p.made.get().is_some() || p.queue_state.load(Ordering::Relaxed) >= priority {
        return false;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.claimed_us.store(crate::host::now_us(), Ordering::Relaxed);
            p.make();
            return true;
        }
        return false;
    }
    if LIVE_WORKERS.load(Ordering::Acquire) == 0 {
        let _ = sweep_abandoned(crate::host::now_us());
        ensure_worker_capacity();
    }
    let mut hit_zero = false;
    let mut changed = false;
    let mut need_spawn = false;
    let resolved_capped = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            return false;
        }
        if LIVE_WORKERS.load(Ordering::Acquire) == 0 && queue.in_flight.is_empty() {
            {
                let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                if p.made.get().is_some() {
                    return false;
                }
                p.queue_state.store(MAKING, Ordering::Relaxed);
                p.claimed_us.store(0, Ordering::Relaxed);
                p.claim_seq.store(0, Ordering::Relaxed);
                let _ = p.made.set(None);
            }
            if p.in_waiting.swap(false, Ordering::Relaxed)
                && WAITING.fetch_sub(1, Ordering::Relaxed) == 1
            {
                hit_zero = true;
            }
            true
        } else {
            if let Some(new) = queue.push(p, priority) {
                changed = true;
                if priority == URGENT {
                    crate::pipeline_wait::record_priority_bump();
                    need_spawn = update_worker_target_under_queue(&queue);
                } else if priority == SPECULATIVE && new {
                    p.speculative_queued.store(true, Ordering::Relaxed);
                    crate::pipeline_wait::record_early_cs_queued();
                }
                if new && !p.in_waiting.swap(true, Ordering::Relaxed) {
                    PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
                }
                AVAILABLE.notify_one();
            }
            false
        }
    };
    if need_spawn {
        ensure_worker_capacity();
        AVAILABLE.notify_all();
    }
    if resolved_capped {
        {
            let (lock, done) = &DONE;
            let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
            done.notify_all();
        }
        if !LOGGED_POOL_EXHAUSTED.swap(true, Ordering::Relaxed) {
            tracing::error!(
                key = %p.key,
                total_workers = TOTAL_WORKERS.load(Ordering::Acquire),
                "pipeline worker pool exhausted at replacement cap; answering queued jobs none"
            );
        }
        if hit_zero {
            drained();
        }
    }
    changed
}

fn next(prev_seq: Option<u64>) -> Option<(Arc<Pending>, u64)> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(seq) = prev_seq {
        if let Some(pos) = queue.in_flight.iter().position(|e| e.seq == seq) {
            let entry = queue.in_flight.swap_remove(pos);
            if entry.is_early
                && queue.early_cap.is_some()
                && (!queue.early.is_empty() || !queue.speculative.is_empty())
            {
                AVAILABLE.notify_one();
            }
        } else if !try_reserve_live_worker() {
            // Previous claim was abandoned while this thread was stalled and no open
            // capacity slot remains; retire this surplus worker cleanly.
            TOTAL_WORKERS.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
    }
    loop {
        let _ = update_worker_target_under_queue(&queue);
        if try_retire_surplus_worker() {
            TOTAL_WORKERS.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
        match queue.pop_at(Instant::now()) {
            PopResult::Job(p, seq) => return Some((p, seq)),
            PopResult::EarlyCapped(wait_for) => {
                queue = AVAILABLE
                    .wait_timeout(queue, wait_for)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            PopResult::Empty => {
                queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

/// The stack of a thread that makes host pipelines. Under Proton the
/// driver's side of D3D12 (vkd3d-proton) turns each shader into SPIR-V in its
/// own Windows code, on the asking thread, and for the title's largest
/// shaders that can go deeper than a thread's usual 1-2 MiB: the thread ends
/// on a stack overflow with no word (Wine ends it), and its pipelines stay
/// "being made" for good (SlaktarnVI, six of them on 2026-11-26, RADV).
/// Address space only: what is committed is what a compile reaches.
pub(crate) const PIPELINE_STACK: usize = 64 << 20;

fn spawn_worker_one(check_cap: bool) -> bool {
    if !try_reserve_live_worker() {
        return false;
    }
    crate::pipeline_wait::record_peak_workers(LIVE_WORKERS.load(Ordering::Relaxed) as u64);
    let max_total = TARGET_WORKERS.load(Ordering::Acquire) + MAX_EXTRA_WORKERS;
    if check_cap {
        if !try_reserve_total_worker(max_total) {
            LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
            return false;
        }
    } else {
        TOTAL_WORKERS.fetch_add(1, Ordering::AcqRel);
    }
    let id = NEXT_WORKER_ID.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name(format!("victory-pipelines-{id}"))
        .stack_size(PIPELINE_STACK)
        .spawn(|| {
            // Below the title's own threads (loading, recording).
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let mut prev_seq = None;
            loop {
                // A panic anywhere in an iteration used to end the
                // worker for good: its pipeline stayed "being made"
                // and every frame after waited its whole budget on it
                // (11/26: four workers gone, four computes, 437 of
                // 583 ms a frame waited). The pipeline is answered
                // "none" instead, so draws drop as for a refusal.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let Some((job, seq)) = next(prev_seq.take()) else {
                        return false;
                    };
                    prev_seq = Some(seq);
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        job.make_for(Some(seq))
                    }));
                    if let Err(e) = &made {
                        let why = e
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| e.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        tracing::error!(
                            why,
                            key = %job.key,
                            "a pipeline worker panicked; the pipeline is answered none"
                        );
                        #[cfg(test)]
                        if let Some(hook) = &job.before_publish_hook {
                            hook(Some(seq), false);
                        }
                        let published = {
                            let _pub_guard =
                                job.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                            job.claim_seq.load(Ordering::Acquire) == seq
                                && job.made.set(None).is_ok()
                        };
                        if published {
                            if job.speculative_queued.swap(false, Ordering::Relaxed) {
                                crate::pipeline_wait::record_early_cs_done();
                            }
                            {
                                let (lock, done) = &DONE;
                                let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
                                done.notify_all();
                            }
                            if job.in_waiting.swap(false, Ordering::Relaxed) {
                                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                                    drained();
                                } else {
                                    super::library::save(false);
                                }
                            }
                        }
                    } else {
                        let resolved_here = {
                            let _pub_guard =
                                job.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                            job.made.get().is_some()
                                && (job.claim_seq.load(Ordering::Acquire) == seq
                                    || job.made.get().is_some_and(Option::is_some))
                        };
                        if resolved_here {
                            if job.speculative_queued.swap(false, Ordering::Relaxed) {
                                crate::pipeline_wait::record_early_cs_done();
                            }
                            if job.in_waiting.swap(false, Ordering::Relaxed) {
                                if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                                    drained();
                                } else {
                                    super::library::save(false);
                                }
                            } else {
                                super::library::save(false);
                            }
                        }
                    }
                    true
                }));
                match outcome {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        let why = e
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| e.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        tracing::error!(why, "a pipeline worker survived a panicking iteration");
                    }
                }
            }
        });
    if let Err(e) = spawned {
        LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
        TOTAL_WORKERS.fetch_sub(1, Ordering::AcqRel);
        tracing::warn!(error = %e, "no pipeline worker");
        false
    } else {
        true
    }
}

/// Starts the workers (half the logical processors, 2 to 8) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = normal_worker_count(logical_processors());
        TARGET_WORKERS.store(workers, Ordering::Release);
        tracing::info!(workers, "host pipeline workers");
        for _ in 0..workers {
            if spawn_worker_one(false) {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    #[cfg(test)]
    if let Some(hook) = TEST_DRAINED_HOOK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        hook();
    }
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
        let totals = crate::pipeline_wait::totals();
        if totals.any_cold_activity() {
            tracing::info!(
                "{}",
                crate::pipeline_wait::format_totals_line(
                    &totals,
                    crate::pipeline_wait::policy_summary()
                )
            );
        }
    }
    super::warm_store::flush(true);
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_POOL_LOCK: Mutex<()> = Mutex::new(());

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &requested));
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &earlier));
        assert!(queue.pop().is_none());
    }

    #[test]
    fn abandoned_making_claim_is_requeued_once_and_completed() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut p = Pending::new(Vec::new(), None);
        p.key = "abandoned-making-claim-test".to_owned();
        p.queue_state.store(MAKING, Ordering::Relaxed);
        p.claimed_us.store(100, Ordering::Relaxed);
        let p = Arc::new(p);

        // Exactly at the threshold: still within the allowed window.
        assert!(p.abandoned_at(100 + ABANDONED_US).is_none());
        assert!(!recover_abandoned(&p, 100 + ABANDONED_US));

        // Past the threshold: requeued once, concurrent second call is a no-op.
        assert!(p.abandoned_at(100 + ABANDONED_US + 1).is_some());
        assert!(recover_abandoned(&p, 100 + ABANDONED_US + 1));
        assert!(!recover_abandoned(&p, 100 + ABANDONED_US + 1));

        let started = Instant::now();
        while (p.made.get().is_none() || p.in_waiting.load(Ordering::Relaxed))
            && started.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
        assert!(!p.in_waiting.load(Ordering::Relaxed));
    }

    #[test]
    fn stuck_initializer_does_not_block_replacement_or_other_jobs() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let active = Arc::new(AtomicUsize::new(0));
        let entered0 = Arc::new(AtomicBool::new(false));
        let gate1 = Arc::new((Mutex::new(false), Condvar::new()));

        let mut p1 = Pending::new(Vec::new(), None);
        p1.key = "stuck-init-test-1".to_owned();
        p1.make_hook = Some({
            let active = active.clone();
            let entered0 = entered0.clone();
            let gate = gate1.clone();
            Arc::new(move |attempt| {
                if attempt == 0 {
                    active.fetch_add(1, Ordering::AcqRel);
                    entered0.store(true, Ordering::Release);
                    let (lock, cv) = &*gate;
                    let mut release = lock.lock().unwrap();
                    let deadline = Instant::now();
                    while !*release && deadline.elapsed() < Duration::from_secs(10) {
                        release = cv.wait_timeout(release, Duration::from_secs(1)).unwrap().0;
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                }
            })
        });
        let p1 = Arc::new(p1);
        start(&p1, REQUESTED);

        let started = Instant::now();
        while (!entered0.load(Ordering::Acquire) || p1.claimed_us.load(Ordering::Acquire) == 0)
            && started.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        assert!(entered0.load(Ordering::Acquire));

        let c0 = p1.claimed_us.load(Ordering::Acquire);
        assert!(recover_abandoned(&p1, c0 + ABANDONED_US + 1));

        // While worker 0 is STILL blocked on attempt 0, the replacement worker
        // resolves `p1` without blocking on OnceLock AND another job finishes.
        let other = Arc::new(Pending::new(Vec::new(), None));
        start(&other, REQUESTED);
        let wait_start = Instant::now();
        while (p1.made.get().is_none() || other.made.get().is_none())
            && wait_start.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        assert!(matches!(p1.made.get(), Some(None)));
        assert!(matches!(other.made.get(), Some(None)));
        assert!(p1.test_attempts.load(Ordering::Acquire) >= 2);

        *gate1.0.lock().unwrap() = true;
        gate1.1.notify_all();
        while active.load(Ordering::Acquire) > 0 && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }

        // Second abandonment caps retries and resolves `None` without spawning a 3rd attempt.
        let entered_both = Arc::new([AtomicBool::new(false), AtomicBool::new(false)]);
        let gate2 = Arc::new((Mutex::new(false), Condvar::new()));
        let mut p2 = Pending::new(Vec::new(), None);
        p2.key = "stuck-init-test-2".to_owned();
        p2.make_hook = Some({
            let active = active.clone();
            let entered_both = entered_both.clone();
            let gate = gate2.clone();
            Arc::new(move |attempt| {
                active.fetch_add(1, Ordering::AcqRel);
                if let Some(flag) = entered_both.get(usize::from(attempt)) {
                    flag.store(true, Ordering::Release);
                }
                let (lock, cv) = &*gate;
                let mut release = lock.lock().unwrap();
                let deadline = Instant::now();
                while !*release && deadline.elapsed() < Duration::from_secs(10) {
                    release = cv.wait_timeout(release, Duration::from_secs(1)).unwrap().0;
                }
                active.fetch_sub(1, Ordering::AcqRel);
            })
        });
        let p2 = Arc::new(p2);
        start(&p2, REQUESTED);
        while (!entered_both[0].load(Ordering::Acquire)
            || p2.claimed_us.load(Ordering::Acquire) == 0)
            && started.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        let c0 = p2.claimed_us.load(Ordering::Acquire);
        assert!(recover_abandoned(&p2, c0 + ABANDONED_US + 1));

        while (!entered_both[1].load(Ordering::Acquire)
            || p2.claimed_us.load(Ordering::Acquire) == 0)
            && started.elapsed() < Duration::from_secs(10)
        {
            std::thread::yield_now();
        }
        let c1 = p2.claimed_us.load(Ordering::Acquire);
        assert!(!recover_abandoned(&p2, c1 + ABANDONED_US + 1));
        assert!(matches!(p2.made.get(), Some(None)));
        assert!(!p2.in_waiting.load(Ordering::Relaxed));
        assert_eq!(p2.test_attempts.load(Ordering::Acquire), 2);

        *gate2.0.lock().unwrap() = true;
        gate2.1.notify_all();
        while active.load(Ordering::Acquire) > 0 && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
    }

    #[test]
    fn deny_hashes_accepts_full_16_hex_hashes_only() {
        assert!(parse_deny_hashes(" , ").is_empty());
        let parsed = parse_deny_hashes(
            " FDD56D97A806BCCA, a1b20bc47e3c9597, e8c962358d862e3f, 559d9f0184e15fe3, \
             fdd56d97a806bcca, short1234, d48e9d846f068fb47c251acb6478bd42, zzzzzzzzzzzzzzzz",
        );
        let mut sorted: Vec<&str> = parsed.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            [
                "559d9f0184e15fe3",
                "a1b20bc47e3c9597",
                "e8c962358d862e3f",
                "fdd56d97a806bcca",
            ]
        );

        let container = b"deny-test-shader";
        let sh = super::super::shader("compute", container);
        assert_eq!(match_denied(std::slice::from_ref(&sh), &parsed), None);
        let list = parse_deny_hashes(&sh.hash.to_ascii_uppercase());
        assert_eq!(match_denied(std::slice::from_ref(&sh), &list), Some(sh.hash.as_str()));
    }

    #[test]
    fn deny_file_merges_and_deduplicates_with_env() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("deny.txt");
        std::fs::write(
            &file,
            "# CS_RaytracingResolve list\r\n\
             002f8eb4802deb36\r\n\
             FDD56D97A806BCCA # duplicate of env\n\
             008f3e09ac72b1e0, 009411de14bdaf7c\n\
             not_a_hash 1234\n",
        )
        .expect("write deny file");

        let (set, from_env, from_file) = load_deny_set(
            Some("fdd56d97a806bcca,a1b20bc47e3c9597"),
            Some(file.as_os_str()),
        );
        assert_eq!(from_env, 2);
        assert_eq!(from_file, 4);
        assert_eq!(set.len(), 5, "overlapping hash must deduplicate cleanly");
        assert!(set.contains("fdd56d97a806bcca"));
        assert!(set.contains("a1b20bc47e3c9597"));
        assert!(set.contains("002f8eb4802deb36"));
        assert!(set.contains("008f3e09ac72b1e0"));
        assert!(set.contains("009411de14bdaf7c"));

        let missing = dir.path().join("does-not-exist.txt");
        let (fallback, from_env, from_file) =
            load_deny_set(Some("a1b20bc47e3c9597"), Some(missing.as_os_str()));
        assert_eq!(from_env, 1);
        assert_eq!(from_file, 0);
        assert_eq!(fallback.len(), 1);
        assert!(fallback.contains("a1b20bc47e3c9597"));
    }

    #[test]
    fn full_pool_stalls_recover_and_complete_unrelated_job() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gate_pool = Arc::new((Mutex::new(false), Condvar::new()));
        let active_hooks = Arc::new(AtomicUsize::new(0));

        struct Reset {
            gate_pool: Arc<(Mutex<bool>, Condvar)>,
            active: Arc<AtomicUsize>,
        }
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_ABANDONED_US.store(0, Ordering::Release);
                *self.gate_pool.0.lock().unwrap() = true;
                self.gate_pool.1.notify_all();
                let start = Instant::now();
                while self.active.load(Ordering::Acquire) > 0 && start.elapsed() < Duration::from_secs(10) {
                    std::thread::yield_now();
                }
            }
        }
        let _reset = Reset {
            gate_pool: gate_pool.clone(),
            active: active_hooks.clone(),
        };

        TEST_ABANDONED_US.store(50_000, Ordering::Release);
        assert!(workers(), "worker pool must start");
        let n_workers = TARGET_WORKERS.load(Ordering::Acquire);
        assert!(n_workers >= 2);

        let entered_pool = Arc::new(AtomicUsize::new(0));
        let hung_jobs: Vec<Arc<Pending>> = (0..n_workers + 2)
            .map(|i| {
                let mut p = Pending::new(Vec::new(), None);
                p.key = format!("full-pool-stall-{i}");
                p.make_hook = Some({
                    let active = active_hooks.clone();
                    let entered = entered_pool.clone();
                    let gate = gate_pool.clone();
                    Arc::new(move |attempt| {
                        if attempt == 0 {
                            entered.fetch_add(1, Ordering::AcqRel);
                        }
                        active.fetch_add(1, Ordering::AcqRel);
                        let (lock, cv) = &*gate;
                        let mut release = lock.lock().unwrap();
                        let waited = Instant::now();
                        while !*release && waited.elapsed() < Duration::from_secs(10) {
                            release = cv.wait_timeout(release, Duration::from_secs(1)).unwrap().0;
                        }
                        active.fetch_sub(1, Ordering::AcqRel);
                    })
                });
                let p = Arc::new(p);
                start(&p, EARLY);
                p
            })
            .collect();

        let wait_enter = Instant::now();
        while entered_pool.load(Ordering::Acquire) < n_workers
            && wait_enter.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert!(entered_pool.load(Ordering::Acquire) >= n_workers);

        let mut unrelated_raw = Pending::new(Vec::new(), None);
        unrelated_raw.key = "unrelated-job".to_owned();
        unrelated_raw.make_hook = Some(Arc::new(|_| {}));
        let unrelated = Arc::new(unrelated_raw);
        start(&unrelated, REQUESTED);

        let started = Instant::now();
        while (!matches!(unrelated.made.get(), Some(None))
            || hung_jobs.iter().any(|p| !matches!(p.made.get(), Some(None))))
            && started.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(20));
            sweep_abandoned(crate::host::now_us());
        }
        assert!(!*gate_pool.0.lock().unwrap());
        assert!(matches!(unrelated.made.get(), Some(None)));
        assert_eq!(unrelated.test_attempts.load(Ordering::Acquire), 1);
        for p in &hung_jobs {
            assert!(matches!(p.made.get(), Some(None)));
            assert!(p.test_attempts.load(Ordering::Acquire) <= 2);
        }
    }

    #[test]
    fn parse_warm_block_secs_handles_off_valid_and_invalid() {
        assert_eq!(parse_warm_block_secs(None), None);
        assert_eq!(parse_warm_block_secs(Some("")), None);
        assert_eq!(parse_warm_block_secs(Some("   ")), None);
        assert_eq!(parse_warm_block_secs(Some("0")), None);
        assert_eq!(parse_warm_block_secs(Some(" 0 ")), None);
        assert_eq!(parse_warm_block_secs(Some("-5")), None);
        assert_eq!(parse_warm_block_secs(Some("abc")), None);
        assert_eq!(parse_warm_block_secs(Some("1")), Some(1));
        assert_eq!(parse_warm_block_secs(Some(" 120 ")), Some(120));
    }

    #[test]
    fn worker_counts_boost_for_boot_warm_and_clamp() {
        assert_eq!((normal_worker_count(4), warm_worker_count(4)), (2, 2));
        assert_eq!((normal_worker_count(8), warm_worker_count(8)), (4, 6));
        assert_eq!((normal_worker_count(12), warm_worker_count(12)), (6, 10));
        assert_eq!((normal_worker_count(16), warm_worker_count(16)), (8, 12));
        assert_eq!((normal_worker_count(32), warm_worker_count(32)), (8, 12));
    }

    #[test]
    fn parse_warm_after_and_drop_options() {
        assert!(parse_warm_drop_on_timeout(None));
        assert!(parse_warm_drop_on_timeout(Some("")));
        assert!(parse_warm_drop_on_timeout(Some("1")));
        assert!(!parse_warm_drop_on_timeout(Some("0")));
        assert!(!parse_warm_drop_on_timeout(Some(" 0 ")));

        assert_eq!(parse_warm_after_workers(None), None);
        assert_eq!(parse_warm_after_workers(Some("")), None);
        assert_eq!(parse_warm_after_workers(Some("   ")), None);
        assert_eq!(parse_warm_after_workers(Some("0")), Some(0));
        assert_eq!(parse_warm_after_workers(Some(" 2 ")), Some(2));
        assert_eq!(parse_warm_after_workers(Some("-1")), None);
        assert_eq!(parse_warm_after_workers(Some("abc")), None);

        let default_win = Duration::from_secs(DEFAULT_WARM_AFTER_SECS);
        assert_eq!(parse_warm_after_secs(None), default_win);
        assert_eq!(parse_warm_after_secs(Some("")), default_win);
        assert_eq!(parse_warm_after_secs(Some("0")), Duration::ZERO);
        assert_eq!(parse_warm_after_secs(Some(" 15 ")), Duration::from_secs(15));
        assert_eq!(parse_warm_after_secs(Some("-3")), default_win);
        assert_eq!(parse_warm_after_secs(Some("bad")), default_win);
    }

    #[test]
    fn warm_batch_blocks_until_done_respects_timeout_abandons_hang_and_reuses_pending() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let base_opts = |timeout: Duration| WarmOptions {
            timeout,
            progress_every: Duration::from_secs(1),
            drop_on_timeout: true,
            after_early_workers: None,
            after_early_window: Duration::ZERO,
            stall: Duration::ZERO,
        };

        // 1. Happy path: completes before timeout and retires boosted workers.
        let fast: Vec<Arc<Pending>> = (0..6)
            .map(|i| {
                let mut p = Pending::new(Vec::new(), None);
                p.key = format!("boot-warm-fast-{i:026}");
                p.make_hook = Some(Arc::new(|_| {}));
                Arc::new(p)
            })
            .collect();
        let summary = warm_batch(fast.clone(), fast.len(), base_opts(Duration::from_secs(5)));
        assert!(!summary.timed_out);
        assert_eq!(summary.total, 6);
        assert_eq!(summary.remaining, 0);
        assert_eq!(summary.dropped, 0);
        assert_eq!(summary.in_flight, 0);
        assert_eq!(summary.failed, 6);
        let normal = normal_worker_count(logical_processors());
        let settle = Instant::now();
        while LIVE_WORKERS.load(Ordering::Acquire) > normal
            && settle.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(LIVE_WORKERS.load(Ordering::Acquire), normal);

        // 2. Timeout path: returns at timeout with remaining > 0; already in-flight
        //    item finishes in the background.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let mut slow = Pending::new(Vec::new(), None);
        slow.key = "boot-warm-timeout-test-000000001".to_owned();
        slow.make_hook = Some({
            let gate = gate.clone();
            Arc::new(move |_| {
                let (lock, cv) = &*gate;
                let mut open = lock.lock().unwrap();
                let began = Instant::now();
                while !*open && began.elapsed() < Duration::from_secs(10) {
                    open = cv.wait_timeout(open, Duration::from_millis(100)).unwrap().0;
                }
            })
        });
        let slow = Arc::new(slow);
        let summary = warm_batch(vec![slow.clone()], 1, base_opts(Duration::from_millis(150)));
        assert!(summary.timed_out);
        assert_eq!(summary.remaining, 1);
        assert_eq!(summary.in_flight, 1);
        assert_eq!(summary.dropped, 0);
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let wait_bg = Instant::now();
        while slow.made.get().is_none() && wait_bg.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(slow.made.get(), Some(None)));

        // 3. Hung pipeline during warm-up is abandoned twice and resolves before timeout.
        let hang_gate = Arc::new((Mutex::new(false), Condvar::new()));
        struct ResetHang(Arc<(Mutex<bool>, Condvar)>);
        impl Drop for ResetHang {
            fn drop(&mut self) {
                TEST_ABANDONED_US.store(0, Ordering::Release);
                *self.0.0.lock().unwrap() = true;
                self.0.1.notify_all();
            }
        }
        let _reset = ResetHang(hang_gate.clone());
        TEST_ABANDONED_US.store(50_000, Ordering::Release);
        let mut hung = Pending::new(Vec::new(), None);
        hung.key = "boot-warm-hung-test-000000000001".to_owned();
        hung.make_hook = Some({
            let gate = hang_gate.clone();
            Arc::new(move |_| {
                let (lock, cv) = &*gate;
                let mut open = lock.lock().unwrap();
                let began = Instant::now();
                while !*open && began.elapsed() < Duration::from_secs(10) {
                    open = cv.wait_timeout(open, Duration::from_millis(100)).unwrap().0;
                }
            })
        });
        let hung = Arc::new(hung);
        let summary = warm_batch(vec![hung.clone()], 1, base_opts(Duration::from_secs(5)));
        assert!(!summary.timed_out);
        assert_eq!(summary.remaining, 0);
        assert_eq!(summary.dropped, 0);
        assert_eq!(summary.failed, 1);
        assert!(matches!(hung.made.get(), Some(None)));

        // 4. BOOT_WARMED reuse returns the exact Arc<Pending> for matching shaders + state.
        let sh = super::super::shader("compute", b"boot-warm-reuse-test-cs");
        let warmed = Arc::new(Pending::new(vec![sh.clone()], None));
        register_boot_warmed(std::slice::from_ref(&warmed));
        let reused = pending(vec![sh.clone()], None);
        assert!(Arc::ptr_eq(&reused, &warmed));
        let other_g = Box::new(GraphicsState::default());
        let distinct = pending(vec![sh], Some(other_g));
        assert!(!Arc::ptr_eq(&distinct, &warmed));
    }

    #[test]
    fn warm_batch_timeout_drops_unstarted_early_and_rebuilds_on_demand() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let procs = logical_processors();
        let warm_n = warm_worker_count(procs);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let active = Arc::new(AtomicUsize::new(0));

        struct Release(Arc<(Mutex<bool>, Condvar)>, Arc<AtomicUsize>);
        impl Drop for Release {
            fn drop(&mut self) {
                *self.0.0.lock().unwrap() = true;
                self.0.1.notify_all();
                let start = Instant::now();
                while self.1.load(Ordering::Acquire) > 0 && start.elapsed() < Duration::from_secs(5)
                {
                    std::thread::yield_now();
                }
            }
        }
        let _release = Release(gate.clone(), active.clone());

        // Saturate every warm worker with a gated item, plus 4 extra un-started items.
        let extra = 4usize;
        let batch: Vec<Arc<Pending>> = (0..warm_n + extra)
            .map(|i| {
                let mut p = Pending::new(Vec::new(), None);
                p.key = format!("boot-warm-drop-{i:026}");
                p.make_hook = Some({
                    let gate = gate.clone();
                    let active = active.clone();
                    Arc::new(move |_| {
                        active.fetch_add(1, Ordering::AcqRel);
                        let (lock, cv) = &*gate;
                        let mut open = lock.lock().unwrap();
                        let began = Instant::now();
                        while !*open && began.elapsed() < Duration::from_secs(10) {
                            open = cv.wait_timeout(open, Duration::from_millis(50)).unwrap().0;
                        }
                        active.fetch_sub(1, Ordering::AcqRel);
                    })
                });
                Arc::new(p)
            })
            .collect();

        let summary = warm_batch(
            batch.clone(),
            batch.len(),
            WarmOptions {
                timeout: Duration::from_millis(120),
                progress_every: Duration::from_secs(1),
                drop_on_timeout: true,
                after_early_workers: None,
                after_early_window: Duration::ZERO,
                stall: Duration::ZERO,
            },
        );
        assert!(summary.timed_out);
        assert_eq!(summary.dropped, extra);
        assert_eq!(summary.in_flight, warm_n);
        assert_eq!(summary.remaining, warm_n + extra);

        // Release in-flight workers and confirm they finish while dropped items stay untouched.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let wait_inflight = Instant::now();
        while active.load(Ordering::Acquire) > 0 && wait_inflight.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        std::thread::sleep(Duration::from_millis(80));

        let dropped_items: Vec<&Arc<Pending>> = batch
            .iter()
            .filter(|p| p.test_attempts.load(Ordering::Acquire) == 0)
            .collect();
        assert_eq!(dropped_items.len(), extra);
        for p in &dropped_items {
            assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
            assert!(p.made.get().is_none());
            assert!(!p.in_waiting.load(Ordering::Relaxed));
        }

        // Requesting a dropped item on demand builds it cleanly.
        let target = dropped_items[0];
        let _ = ready(target);
        let wait_target = Instant::now();
        while target.made.get().is_none() && wait_target.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(target.test_attempts.load(Ordering::Acquire), 1);
        assert!(matches!(target.made.get(), Some(None)));
    }

    #[test]
    fn parse_warm_stall_secs_defaults_and_zero() {
        let default = Duration::from_secs(DEFAULT_WARM_STALL_SECS);
        assert_eq!(parse_warm_stall_secs(None), default);
        assert_eq!(parse_warm_stall_secs(Some("")), default);
        assert_eq!(parse_warm_stall_secs(Some("0")), Duration::ZERO);
        assert_eq!(parse_warm_stall_secs(Some(" 3 ")), Duration::from_secs(3));
        assert_eq!(parse_warm_stall_secs(Some("-1")), default);
        assert_eq!(parse_warm_stall_secs(Some("bad")), default);
    }

    /// next13 boots (2026-11-28): every pipeline but one resolved within
    /// 10-57 s and the last one (a driver compile that never returns) held
    /// the warm-up for the whole 120 s. With `stall` set the warm-up stops
    /// waiting for it long before `timeout`, drops nothing, and the pipeline
    /// still resolves in the background.
    #[test]
    fn warm_batch_releases_when_only_a_stuck_pipeline_is_left() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        struct Release(Arc<(Mutex<bool>, Condvar)>);
        impl Drop for Release {
            fn drop(&mut self) {
                *self.0.0.lock().unwrap() = true;
                self.0.1.notify_all();
            }
        }
        let _release = Release(gate.clone());

        let mut batch: Vec<Arc<Pending>> = (0..5)
            .map(|i| {
                let mut p = Pending::new(Vec::new(), None);
                p.key = format!("boot-warm-stall-fast-{i:021}");
                p.make_hook = Some(Arc::new(|_| {}));
                Arc::new(p)
            })
            .collect();
        let mut stuck = Pending::new(Vec::new(), None);
        stuck.key = "boot-warm-stall-stuck-0000000001".to_owned();
        stuck.make_hook = Some({
            let gate = gate.clone();
            Arc::new(move |_| {
                let (lock, cv) = &*gate;
                let mut open = lock.lock().unwrap();
                let began = Instant::now();
                while !*open && began.elapsed() < Duration::from_secs(20) {
                    open = cv.wait_timeout(open, Duration::from_millis(50)).unwrap().0;
                }
            })
        });
        let stuck = Arc::new(stuck);
        batch.insert(2, stuck.clone());

        let began = Instant::now();
        let summary = warm_batch(
            batch.clone(),
            batch.len(),
            WarmOptions {
                timeout: Duration::from_secs(15),
                progress_every: Duration::from_secs(1),
                drop_on_timeout: true,
                after_early_workers: None,
                after_early_window: Duration::ZERO,
                stall: Duration::from_millis(300),
            },
        );
        let took = began.elapsed();
        assert!(took < Duration::from_secs(5), "warm-up held for {took:?}");
        assert!(summary.stalled);
        assert!(!summary.timed_out);
        assert_eq!(summary.total, 6);
        assert_eq!(summary.remaining, 1);
        assert_eq!(summary.in_flight, 1);
        assert_eq!(summary.dropped, 0);
        assert!(stuck.made.get().is_none());
        for (i, p) in batch.iter().enumerate() {
            if i != 2 {
                assert!(matches!(p.made.get(), Some(None)));
            }
        }

        // The stuck pipeline keeps its worker and resolves once it returns.
        *gate.0.lock().unwrap() = true;
        gate.1.notify_all();
        let wait_bg = Instant::now();
        while stuck.made.get().is_none() && wait_bg.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(stuck.made.get(), Some(None)));
    }

    #[test]
    fn early_cap_limits_early_without_blocking_requested_and_expires() {
        // 1. Deterministic Queue::pop_at unit check.
        let mut q = Queue::new();
        let now = Instant::now();
        q.early_cap = Some(EarlyCap {
            max_workers: 1,
            until: now + Duration::from_secs(10),
        });
        let e1 = Arc::new(Pending::new(Vec::new(), None));
        let e2 = Arc::new(Pending::new(Vec::new(), None));
        let r1 = Arc::new(Pending::new(Vec::new(), None));
        assert_eq!(q.push(&e1, EARLY), Some(true));
        assert_eq!(q.push(&e2, EARLY), Some(true));
        assert_eq!(q.push(&r1, REQUESTED), Some(true));

        // REQUESTED always pops first and is never throttled by early_cap.
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &r1)),
            _ => panic!("expected REQUESTED job"),
        }
        // First EARLY pops (in_flight_early = 1 == max_workers).
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &e1)),
            _ => panic!("expected first EARLY job"),
        }
        // Second EARLY is capped while within the grace window.
        assert!(matches!(q.pop_at(now), PopResult::EarlyCapped(_)));
        // Once the grace window elapses, early_cap clears and e2 pops.
        match q.pop_at(now + Duration::from_secs(11)) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &e2)),
            _ => panic!("expected second EARLY job after window"),
        }
        assert!(q.early_cap.is_none());

        // 2. Live worker pool check: max_workers = 0 blocks EARLY until window expires,
        //    while REQUESTED runs immediately and EARLY wakes up on expiry without new pushes.
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(workers());
        struct ClearCap;
        impl Drop for ClearCap {
            fn drop(&mut self) {
                let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                queue.early_cap = None;
                AVAILABLE.notify_all();
            }
        }
        let _clear = ClearCap;
        {
            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            queue.early_cap = Some(EarlyCap {
                max_workers: 0,
                until: Instant::now() + Duration::from_millis(200),
            });
            AVAILABLE.notify_all();
        }

        let mut early_job = Pending::new(Vec::new(), None);
        early_job.key = "early-cap-live-early-00000000001".to_owned();
        early_job.make_hook = Some(Arc::new(|_| {}));
        let early_job = Arc::new(early_job);

        let mut req_job = Pending::new(Vec::new(), None);
        req_job.key = "early-cap-live-req-0000000000001".to_owned();
        req_job.make_hook = Some(Arc::new(|_| {}));
        let req_job = Arc::new(req_job);

        start(&early_job, EARLY);
        start(&req_job, REQUESTED);

        // REQUESTED must finish well before the 200 ms early cap expires.
        let wait_req = Instant::now();
        while req_job.made.get().is_none() && wait_req.elapsed() < Duration::from_millis(120) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(matches!(req_job.made.get(), Some(None)));
        assert_eq!(early_job.test_attempts.load(Ordering::Acquire), 0);

        // Without pushing anything else, the worker wakes when the cap expires and runs early_job.
        let wait_early = Instant::now();
        while early_job.made.get().is_none() && wait_early.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(early_job.test_attempts.load(Ordering::Acquire), 1);
        assert!(matches!(early_job.made.get(), Some(None)));
    }

    #[test]
    fn urgent_pipelines_preempt_requested_and_early_without_double_claim() {
        let early_only = Arc::new(Pending::new(Vec::new(), None));
        let early_bumped = Arc::new(Pending::new(Vec::new(), None));
        let req_only = Arc::new(Pending::new(Vec::new(), None));
        let req_bumped = Arc::new(Pending::new(Vec::new(), None));
        let urgent_direct = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&early_only, EARLY), Some(true));
        assert_eq!(queue.push(&early_bumped, EARLY), Some(true));
        assert_eq!(queue.push(&req_only, REQUESTED), Some(true));
        assert_eq!(queue.push(&req_bumped, REQUESTED), Some(true));

        // Promote one EARLY and one REQUESTED to URGENT, plus a direct URGENT.
        assert_eq!(queue.push(&early_bumped, URGENT), Some(false));
        assert_eq!(queue.push(&req_bumped, URGENT), Some(false));
        assert_eq!(queue.push(&urgent_direct, URGENT), Some(true));
        // Duplicate URGENT or lower-priority pushes are no-ops.
        assert_eq!(queue.push(&req_bumped, URGENT), None);
        assert_eq!(queue.push(&req_bumped, REQUESTED), None);

        // Pop order: all URGENT first (FIFO), then remaining REQUESTED, then remaining EARLY.
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &early_bumped));
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &req_bumped));
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &urgent_direct));
        // Promoting an already-MAKING job must be a no-op.
        assert_eq!(queue.push(&req_bumped, URGENT), None);
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &req_only));
        assert!(Arc::ptr_eq(&queue.pop().unwrap().0, &early_only));
        // Stale entries in requested/early must have been discarded (no double claim).
        assert!(queue.pop().is_none());
    }

    #[test]
    fn speculative_tier_is_lowest_priority_respects_early_cap_and_drops_cleanly() {
        let mut q = Queue::new();
        let now = Instant::now();
        q.early_cap = Some(EarlyCap {
            max_workers: 1,
            until: now + Duration::from_secs(10),
        });
        let spec_only = Arc::new(Pending::new(Vec::new(), None));
        let spec_dropped = Arc::new(Pending::new(Vec::new(), None));
        let spec_promoted = Arc::new(Pending::new(Vec::new(), None));
        let early_job = Arc::new(Pending::new(Vec::new(), None));
        let req_job = Arc::new(Pending::new(Vec::new(), None));
        let urgent_job = Arc::new(Pending::new(Vec::new(), None));

        assert_eq!(q.push(&spec_only, SPECULATIVE), Some(true));
        assert_eq!(q.push(&spec_dropped, SPECULATIVE), Some(true));
        assert_eq!(q.push(&spec_promoted, SPECULATIVE), Some(true));
        assert_eq!(q.push(&early_job, EARLY), Some(true));
        assert_eq!(q.push(&req_job, REQUESTED), Some(true));
        assert_eq!(q.push(&urgent_job, URGENT), Some(true));
        // Promoting a SPECULATIVE item to URGENT succeeds and skips duplicate pop.
        assert_eq!(q.push(&spec_promoted, URGENT), Some(false));

        // 1. URGENT pops first (FIFO): urgent_job then spec_promoted.
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &urgent_job)),
            _ => panic!("expected urgent_job"),
        }
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &spec_promoted)),
            _ => panic!("expected spec_promoted"),
        }
        // 2. REQUESTED pops next.
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &req_job)),
            _ => panic!("expected req_job"),
        }
        // 3. EARLY pops (takes the single early_cap slot).
        match q.pop_at(now) {
            PopResult::Job(p, _) => assert!(Arc::ptr_eq(&p, &early_job)),
            _ => panic!("expected early_job"),
        }
        // 4. SPECULATIVE is throttled by early_cap while early_job is in flight.
        assert!(matches!(q.pop_at(now), PopResult::EarlyCapped(_)));

        // 5. After early_cap expires, spec_only pops and records is_speculative = true.
        match q.pop_at(now + Duration::from_secs(11)) {
            PopResult::Job(p, seq) => {
                assert!(Arc::ptr_eq(&p, &spec_only));
                assert!(q.in_flight.iter().any(|e| e.seq == seq && e.is_speculative));
            }
            _ => panic!("expected spec_only after cap expiry"),
        }

        // 6. Dropping un-started speculative entries resets spec_dropped to NOT_QUEUED
        //    without disturbing already-promoted/claimed items.
        assert_eq!(drop_unstarted_speculative(&mut q), 1);
        assert_eq!(spec_dropped.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(q.pop().is_none());
    }

    #[test]
    fn cold_compute_pending_deduplicates_by_key() {
        let sh = super::super::shader("compute", b"cold-compute-dedup-test-shader");
        let a = pending(vec![sh.clone()], None);
        let b = pending(vec![sh], None);
        assert!(Arc::ptr_eq(&a, &b));
    }
}
