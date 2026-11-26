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

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline, TargetFormats};

/// `VICTORY_DENY_PIPELINES=<16-hex shader hash>,...` (off unless set): the
/// hash of a shader of `shaders` that is listed there. Such a pipeline is
/// never built (no driver compile) and counts as refused, so its draws and
/// dispatches are dropped: a test of whether building a pipeline, rather
/// than running it, is what loses the card (runs 281 and 318: the removal
/// 32 and 81 ms after the 3-second build of `CS_RaytracingResolve` of the
/// two-layer vehicle wheel material, 57a3fad03cac36af and d5b9c94a30d7cf28;
/// gfx41). Unlike `VICTORY_SKIP_PIPELINES`, in release builds too.
fn denied(shaders: &[Arc<Shader>]) -> Option<&str> {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("VICTORY_DENY_PIPELINES")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    });
    if list.is_empty() {
        return None;
    }
    shaders.iter().find(|s| list.contains(&s.hash)).map(|s| s.hash.as_str())
}

/// The shaders of `p` (for logs).
pub(crate) fn shaders(p: &Pending) -> &[Arc<Shader>] {
    &p.shaders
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
    /// What draws have waited for it so far ([`wait_once`]).
    waited_us: AtomicU64,
    /// Number of abandoned claims recovered so far (`>= 1` stops requeueing).
    abandoned_count: AtomicU8,
    /// Whether this pipeline is currently counted in [`WAITING`].
    in_waiting: AtomicBool,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// Whether the made pipeline has gone to a draw or dispatch yet
    /// (`crate::host::first_use`: for a device removal's report).
    handed: AtomicBool,
    /// The formats its state declares for what a draw draws into (zeros
    /// without a graphics state).
    pub(crate) formats: TargetFormats,
    /// The same shaders and state for other formats, bound at a draw
    /// ([`for_formats`]): a chain from the title's pipeline, one link per
    /// set of formats met, never shortened.
    variant: OnceLock<Arc<Pending>>,
    #[cfg(test)]
    test_attempts: AtomicU8,
    #[cfg(test)]
    make_hook: Option<Arc<dyn Fn(u8) + Send + Sync>>,
    #[cfg(test)]
    before_publish_hook: Option<Arc<dyn Fn(Option<u64>, bool) + Send + Sync>>,
}

/// Time in microseconds before a `MAKING` claim is treated as abandoned.
pub(crate) const ABANDONED_US: u64 = 120_000_000;

/// Test override for [`abandoned_threshold_us`] (`0` disables override).
#[cfg(test)]
pub(crate) static TEST_ABANDONED_US: AtomicU64 = AtomicU64::new(0);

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

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        Pending {
            formats: graphics.as_ref().map_or([0; 9], |g| g.formats()),
            variant: OnceLock::new(),
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            made: OnceLock::new(),
            publish_lock: Mutex::new(()),
            claim_seq: AtomicU64::new(0),
            claimed_us: AtomicU64::new(0),
            waited_us: AtomicU64::new(0),
            abandoned_count: AtomicU8::new(0),
            in_waiting: AtomicBool::new(false),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            handed: AtomicBool::new(false),
            #[cfg(test)]
            test_attempts: AtomicU8::new(0),
            #[cfg(test)]
            make_hook: None,
            #[cfg(test)]
            before_publish_hook: None,
        }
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
                let built = if let Some(hash) = denied(&self.shaders) {
                    tracing::warn!(hash, shaders = ?self.shaders, "pipeline not built: its shader is in VICTORY_DENY_PIPELINES");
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

    /// Claimed longer ago than any compile takes (`ABANDONED_US`): the
    /// worker that took it is gone. Above two minutes: prewarming 2,500
    /// pipelines keeps eight workers busy for minutes, and one of them
    /// may sit claimed that long under load (the slowest compile seen is 3.4 s).
    fn abandoned_at(&self, now_us: u64) -> Option<u64> {
        let claimed = self.claimed_us.load(Ordering::Relaxed);
        (claimed != 0 && now_us.saturating_sub(claimed) > abandoned_threshold_us())
            .then_some(claimed)
    }

    fn abandoned(&self) -> bool {
        self.abandoned_at(crate::host::now_us()).is_some()
    }
}

/// Why a pipeline has no host pipeline: its shaders that do not
/// translate, else "refused" or "being made"; `None` if it has one.
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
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

enum AbandonOutcome {
    Requeued,
    ResolvedNone { hit_zero_waiting: bool },
}

fn abandon_under_queue(
    queue: &mut Queue,
    p: &Arc<Pending>,
    claimed: u64,
    expect_seq: Option<u64>,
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
        if let Some(pos) = queue
            .in_flight
            .iter()
            .position(|(_, seq, _)| *seq == current_seq)
        {
            queue.in_flight.swap_remove(pos);
            let prev_live = LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev_live > 0);
        }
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
        for cand in std::mem::take(&mut queue.requested)
            .into_iter()
            .chain(std::mem::take(&mut queue.early))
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
/// workers so hung dependencies cannot exhaust the pool.
fn sweep_abandoned(now_us: u64) -> usize {
    if !workers() {
        return 0;
    }
    let threshold = abandoned_threshold_us();
    let mut requeued = Vec::new();
    let mut resolved = Vec::new();
    let mut hit_zero_waiting = false;
    let mut retired = 0usize;
    {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let mut idx = 0;
        while idx < queue.in_flight.len() {
            let (cand, seq, worker_claimed_us) = {
                let (c, s, t) = &queue.in_flight[idx];
                (c.clone(), *s, *t)
            };
            if now_us.saturating_sub(worker_claimed_us) <= threshold {
                idx += 1;
                continue;
            }
            queue.in_flight.swap_remove(idx);
            let prev_live = LIVE_WORKERS.fetch_sub(1, Ordering::AcqRel);
            debug_assert!(prev_live > 0);
            retired += 1;
            if cand.made.get().is_none() && cand.claim_seq.load(Ordering::Relaxed) == seq {
                match abandon_under_queue(&mut queue, &cand, worker_claimed_us, Some(seq)) {
                    Some(AbandonOutcome::Requeued) => requeued.push(cand),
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
    if retired > 0 || !requeued.is_empty() || !resolved.is_empty() {
        ensure_worker_capacity();
    }
    let cap_resolved = fail_queued_if_pool_exhausted();
    if hit_zero_waiting && cap_resolved == 0 {
        drained();
    }
    requeued.len() + resolved.len() + cap_resolved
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
        abandon_under_queue(&mut queue, p, claimed, None)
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
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        if p.graphics.is_none() && !p.shaders.is_empty() && compute_waits() {
            wait_until_made(p);
        } else {
            wait(p, crate::frame::current());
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
    let made = p.made.get()?.as_ref();
    // The first time the made pipeline goes to a draw or dispatch: noted
    // for a device removal's report (one load a call after that).
    if let Some(host) = made
        && !p.handed.load(Ordering::Relaxed)
        && !p.handed.swap(true, Ordering::Relaxed)
    {
        crate::host::first_use(&host.name);
    }
    made
}

/// Pipelines made again for the formats bound at a draw, since the start.
static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares
/// gets a host pipeline for those formats ([`for_formats`]). On by
/// default; `VICTORY_TARGET_VARIANTS=0` sends such a draw to the host with
/// the title's pipeline, as before.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats
/// `bound`, which `p` does not declare (`host::formats_differ`): that of
/// the same shaders and state for those formats. It is a pipeline like the
/// title's own: queued at its first draw, made by a worker, waited for
/// within the frame's budget, and the draw is dropped while it is not
/// there ([`ready`]).
#[cold]
pub(crate) fn for_formats<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => ready(variant(p, g, &super::host::formats_for(&p.formats, bound))),
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and its state `g` for the formats
/// `bound`: found in the chain that starts at `p`, or added to it (logged
/// then: once per pipeline and set of formats).
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    // (`bound` is what `host::formats_for` gives, and a state made for it
    // declares exactly it, so the walk ends at the link made for it; the
    // count is a bound all the same: past it the title's own pipeline.)
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = ?p.shaders,
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (eight render targets, then depth; VICTORY_TARGET_VARIANTS=0: the draw goes out with the title's pipeline)"
            );
            Arc::new(Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound)))))
        });
        // (A state made for `bound` declares exactly `bound`.)
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.made.get().is_none() {
        std::thread::scope(|scope| {
            let spawned = std::thread::Builder::new()
                .name("victory-pipeline-now".into())
                .stack_size(64 << 20)
                .spawn_scoped(scope, || p.make());
            match spawned {
                Ok(handle) => {
                    if handle.join().is_err() {
                        tracing::warn!("pipeline build worker panicked");
                    }
                }
                Err(_) => p.make(),
            }
        });
    }
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it).
pub(crate) fn early(p: &Arc<Pending>) {
    if !p.shaders.is_empty() && super::library::wanted_early(&p.key) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, EARLY);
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
/// run, not one budget every frame (`VICTORY_PIPELINE_WAIT_ONCE`, default on).
fn wait_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_ONCE").is_none_or(|v| v != "0"))
}

/// Whether a dispatch waits for its compute pipeline until it is made,
/// whatever the frame's budget (`VICTORY_PIPELINE_COMPUTE_WAIT`, default on;
/// `0`: within the frame's budget as before).
fn compute_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_COMPUTE_WAIT").is_none_or(|v| v != "0"))
}

/// Waits for compute pipeline `p` until built or resolved (using `now(p)`'s 64 MiB
/// scoped stack if no workers are enabled, or `DONE` + abandoned-claim recovery).
fn wait_until_made(p: &Arc<Pending>) {
    if !workers() {
        let _ = now(p);
        return;
    }
    while p.made.get().is_none() {
        {
            let (lock, done) = &DONE;
            let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
            let slice_start = Instant::now();
            while p.made.get().is_none() {
                let rest = Duration::from_millis(500).saturating_sub(slice_start.elapsed());
                if rest.is_zero() {
                    break;
                }
                held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
        if p.made.get().is_none() {
            let now_us = crate::host::now_us();
            if p.abandoned() {
                recover_abandoned(p, now_us);
            }
            sweep_abandoned(now_us);
        }
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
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
    let waited = started.elapsed().min(left);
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
    crate::framelog::add(crate::framelog::T::PipelineWaitUs, started.elapsed().as_micros() as u64);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

struct Queue {
    early: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    in_flight: Vec<(Arc<Pending>, u64, u64)>,
}

impl Queue {
    const fn new() -> Self {
        Self {
            early: VecDeque::new(),
            requested: VecDeque::new(),
            in_flight: Vec::new(),
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else {
            self.early.push_back(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    fn pop(&mut self) -> Option<(Arc<Pending>, u64)> {
        let p = self.requested.pop_front().or_else(|| {
            // An early entry can have been promoted and claimed already.
            std::iter::from_fn(|| self.early.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        })?;
        let seq = NEXT_CLAIM_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let claimed_at = crate::host::now_us().max(1);
        {
            let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
            p.queue_state.store(MAKING, Ordering::Relaxed);
            p.claim_seq.store(seq, Ordering::Release);
            p.claimed_us.store(claimed_at, Ordering::Release);
        }
        self.in_flight.push((p.clone(), seq, claimed_at));
        Some((p, seq))
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.made.get().is_some() || p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.claimed_us.store(crate::host::now_us(), Ordering::Relaxed);
            p.make();
        }
        return;
    }
    if LIVE_WORKERS.load(Ordering::Acquire) == 0 {
        let _ = sweep_abandoned(crate::host::now_us());
        ensure_worker_capacity();
    }
    let mut hit_zero = false;
    let resolved_capped = {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        if p.made.get().is_some() {
            return;
        }
        if LIVE_WORKERS.load(Ordering::Acquire) == 0 && queue.in_flight.is_empty() {
            {
                let _pub_guard = p.publish_lock.lock().unwrap_or_else(|e| e.into_inner());
                if p.made.get().is_some() {
                    return;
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
                if new && !p.in_waiting.swap(true, Ordering::Relaxed) {
                    PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
                }
                AVAILABLE.notify_one();
            }
            false
        }
    };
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
}

fn next(prev_seq: Option<u64>) -> Option<(Arc<Pending>, u64)> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(seq) = prev_seq {
        if let Some(pos) = queue.in_flight.iter().position(|(_, s, _)| *s == seq) {
            queue.in_flight.swap_remove(pos);
        } else if !try_reserve_live_worker() {
            // Previous claim was abandoned while this thread was stalled and no open
            // capacity slot remains; retire this surplus worker cleanly.
            TOTAL_WORKERS.fetch_sub(1, Ordering::AcqRel);
            return None;
        }
    }
    loop {
        if let Some(job) = queue.pop() {
            return Some(job);
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

fn spawn_worker_one(check_cap: bool) -> bool {
    if !try_reserve_live_worker() {
        return false;
    }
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
        .stack_size(64 << 20)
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
                // and every frame after waited its whole budget on
                // it. The pipeline is answered "none" instead, so
                // draws drop as for a refusal.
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
                        tracing::error!(
                            why,
                            "a pipeline worker survived a panicking iteration"
                        );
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
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).clamp(2, 8));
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
    }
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

    /// A draw into other formats than its pipeline declares finds the
    /// pipeline for them, which exists once per set of formats and is
    /// queued by its first draw like any other.
    #[test]
    fn a_pipeline_for_bound_formats_is_made_once() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The title's pipeline declares one render target, format 24.
        let p = Arc::new(Pending::new(Vec::new(), Some(Box::new(GraphicsState::declaring(24)))));
        assert_eq!(p.formats, [24, 0, 0, 0, 0, 0, 0, 0, 0]);
        let g = p.graphics.as_deref().unwrap();
        let (a, b) = ([26, 0, 0, 0, 0, 0, 0, 0, 0], [28, 0, 0, 0, 0, 0, 0, 0, 0]);
        let first = variant(&p, g, &a);
        assert_eq!(first.formats, a);
        assert_ne!(first.key, p.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        let second = variant(&p, g, &b);
        assert_eq!(second.formats, b);
        assert!(!Arc::ptr_eq(first, second));
        assert_ne!(second.key, first.key);
        assert!(Arc::ptr_eq(first, variant(&p, g, &a)));
        assert!(Arc::ptr_eq(second, variant(&p, g, &b)));
        assert_eq!(first.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut p = Pending::new(Vec::new(), Some(Box::new(GraphicsState::declaring(24))));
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
    fn compute_pipeline_waits_until_made_without_blocking_budget() {
        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let shader = Shader::test_with_hook("compute", "compute_wait_test", Vec::new(), None);
        let mut raw = Pending::new(vec![shader], None);
        raw.key = "compute-wait-test".to_owned();
        raw.make_hook = Some(Arc::new(|_| std::thread::sleep(Duration::from_millis(20))));
        let p = Arc::new(raw);

        assert!(ready(&p).is_none());
        assert!(matches!(p.made.get(), Some(None)));
        assert_eq!(p.test_attempts.load(Ordering::Acquire), 1);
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
        use std::sync::atomic::AtomicUsize;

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
    fn shared_hung_shader_and_full_pool_stalls_recover_and_complete_unrelated_job() {
        use std::sync::atomic::AtomicUsize;

        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let gate_shader = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_pool = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_cap = Arc::new((Mutex::new(false), Condvar::new()));
        let active_hooks = Arc::new(AtomicUsize::new(0));

        struct Reset {
            gate_shader: Arc<(Mutex<bool>, Condvar)>,
            gate_pool: Arc<(Mutex<bool>, Condvar)>,
            gate_cap: Arc<(Mutex<bool>, Condvar)>,
            active: Arc<AtomicUsize>,
        }
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_ABANDONED_US.store(0, Ordering::Release);
                crate::pipeline::TEST_SHADER_ABANDONED_US.store(0, Ordering::Release);
                for g in [&self.gate_shader, &self.gate_pool, &self.gate_cap] {
                    *g.0.lock().unwrap() = true;
                    g.1.notify_all();
                }
                let start = Instant::now();
                while self.active.load(Ordering::Acquire) > 0 && start.elapsed() < Duration::from_secs(10) {
                    std::thread::yield_now();
                }
            }
        }
        let _reset = Reset {
            gate_shader: gate_shader.clone(),
            gate_pool: gate_pool.clone(),
            gate_cap: gate_cap.clone(),
            active: active_hooks.clone(),
        };

        TEST_ABANDONED_US.store(50_000, Ordering::Release);
        crate::pipeline::TEST_SHADER_ABANDONED_US.store(50_000, Ordering::Release);
        assert!(workers(), "worker pool must start");
        let n_workers = TARGET_WORKERS.load(Ordering::Acquire);
        assert!(n_workers >= 2);

        // Part 1: Shared hung `Shader::translated` across `n_workers + 2` pipelines
        // caps translation attempts at 2, answers all dependent jobs `None`, and
        // allows an unrelated job to finish via replacement workers without releasing the hang.
        let shared_shader = Shader::test_with_hook(
            "compute",
            "hung_shared_test",
            Vec::new(),
            Some({
                let active = active_hooks.clone();
                let gate = gate_shader.clone();
                Arc::new(move |_attempt| {
                    active.fetch_add(1, Ordering::AcqRel);
                    let (lock, cv) = &*gate;
                    let mut release = lock.lock().unwrap();
                    let waited = Instant::now();
                    while !*release && waited.elapsed() < Duration::from_secs(10) {
                        release = cv.wait_timeout(release, Duration::from_secs(1)).unwrap().0;
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                })
            }),
        );
        let deps: Vec<Arc<Pending>> = (0..n_workers + 2)
            .map(|i| {
                let mut p = Pending::new(vec![shared_shader.clone()], None);
                p.key = format!("hung-shared-shader-{i}");
                let p = Arc::new(p);
                start(&p, REQUESTED);
                p
            })
            .collect();
        let mut unrelated1_raw = Pending::new(Vec::new(), None);
        unrelated1_raw.key = "unrelated-1".to_owned();
        unrelated1_raw.make_hook = Some(Arc::new(|_| {}));
        let unrelated1 = Arc::new(unrelated1_raw);
        start(&unrelated1, REQUESTED);

        let deadline = Instant::now();
        while shared_shader.test_translate_attempts() == 0
            && deadline.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert!(shared_shader.test_translate_attempts() >= 1);

        while (!(matches!(unrelated1.made.get(), Some(None)))
            || deps.iter().any(|p| !matches!(p.made.get(), Some(None))))
            && deadline.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(20));
            sweep_abandoned(crate::host::now_us());
        }
        assert!(matches!(unrelated1.made.get(), Some(None)));
        assert_eq!(unrelated1.test_attempts.load(Ordering::Acquire), 1);
        for p in &deps {
            assert!(matches!(p.made.get(), Some(None)));
        }
        assert_eq!(shared_shader.test_translate_attempts(), 2);

        // Release Part 1 stalled hook threads before testing distinct full-pool stalls.
        *gate_shader.0.lock().unwrap() = true;
        gate_shader.1.notify_all();
        while (active_hooks.load(Ordering::Acquire) > 0
            || LIVE_WORKERS.load(Ordering::Acquire) < n_workers)
            && deadline.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(5));
            sweep_abandoned(crate::host::now_us());
        }
        assert!(LIVE_WORKERS.load(Ordering::Acquire) >= n_workers);

        // Part 2: `n_workers + 2` distinct hung `make_hook` jobs occupy every initial worker
        // thread while extra jobs and an unclaimed `unrelated2` wait in the queue.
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

        let mut unrelated2_raw = Pending::new(Vec::new(), None);
        unrelated2_raw.key = "unrelated-2".to_owned();
        unrelated2_raw.make_hook = Some(Arc::new(|_| {}));
        let unrelated2 = Arc::new(unrelated2_raw);
        start(&unrelated2, REQUESTED);

        let part2_start = Instant::now();
        while (!matches!(unrelated2.made.get(), Some(None))
            || hung_jobs.iter().any(|p| !matches!(p.made.get(), Some(None))))
            && part2_start.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(20));
            sweep_abandoned(crate::host::now_us());
        }
        // `gate_pool` is still locked (hung jobs never returned); replacement workers
        // completed `unrelated2` and resolved every hung job cleanly after <= 2 attempts.
        assert!(!*gate_pool.0.lock().unwrap());
        assert!(matches!(unrelated2.made.get(), Some(None)));
        assert_eq!(unrelated2.test_attempts.load(Ordering::Acquire), 1);
        for p in &hung_jobs {
            assert!(matches!(p.made.get(), Some(None)));
            assert!(p.test_attempts.load(Ordering::Acquire) <= 2);
        }

        // Release Part 2 hung pool threads and confirm surplus threads retire before Part 3.
        *gate_pool.0.lock().unwrap() = true;
        gate_pool.1.notify_all();
        let part3_reset_start = Instant::now();
        while (active_hooks.load(Ordering::Acquire) > 0
            || LIVE_WORKERS.load(Ordering::Acquire) != n_workers
            || TOTAL_WORKERS.load(Ordering::Acquire) != n_workers)
            && part3_reset_start.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(5));
            sweep_abandoned(crate::host::now_us());
        }
        assert_eq!(LIVE_WORKERS.load(Ordering::Acquire), n_workers);
        assert_eq!(TOTAL_WORKERS.load(Ordering::Acquire), n_workers);

        // Part 3: Saturate `TARGET_WORKERS + MAX_EXTRA_WORKERS` permanently so `LIVE_WORKERS`
        // drops to 0 while `TOTAL_WORKERS` hits the cap. Queued `EARLY`/`REQUESTED` jobs and
        // subsequent `ready()` calls must resolve cleanly in bounded time without stranding.
        let cap_count = (n_workers + MAX_EXTRA_WORKERS).div_ceil(2) + 2;
        let hung_cap_jobs: Vec<Arc<Pending>> = (0..cap_count)
            .map(|i| {
                let mut p = Pending::new(Vec::new(), None);
                p.key = format!("cap-stall-{i}");
                p.make_hook = Some({
                    let active = active_hooks.clone();
                    let gate = gate_cap.clone();
                    Arc::new(move |_| {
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
                start(&p, REQUESTED);
                p
            })
            .collect();
        let mut unrelated_early_raw = Pending::new(Vec::new(), None);
        unrelated_early_raw.key = "cap-unrelated-early".to_owned();
        let unrelated_early = Arc::new(unrelated_early_raw);
        start(&unrelated_early, EARLY);
        let mut unrelated_req_raw = Pending::new(Vec::new(), None);
        unrelated_req_raw.key = "cap-unrelated-req".to_owned();
        let unrelated_req = Arc::new(unrelated_req_raw);
        start(&unrelated_req, REQUESTED);

        let part3_start = Instant::now();
        while (TOTAL_WORKERS.load(Ordering::Acquire) < n_workers + MAX_EXTRA_WORKERS
            || LIVE_WORKERS.load(Ordering::Acquire) > 0
            || !matches!(unrelated_early.made.get(), Some(None))
            || !matches!(unrelated_req.made.get(), Some(None))
            || hung_cap_jobs.iter().any(|p| !matches!(p.made.get(), Some(None))))
            && part3_start.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(20));
            sweep_abandoned(crate::host::now_us());
        }
        assert!(!*gate_cap.0.lock().unwrap());
        assert_eq!(TOTAL_WORKERS.load(Ordering::Acquire), n_workers + MAX_EXTRA_WORKERS);
        assert_eq!(LIVE_WORKERS.load(Ordering::Acquire), 0);
        assert!(matches!(unrelated_early.made.get(), Some(None)));
        assert!(matches!(unrelated_req.made.get(), Some(None)));
        for p in &hung_cap_jobs {
            assert!(matches!(p.made.get(), Some(None)));
        }
        assert_eq!(waiting(), 0);

        let mut capped_raw = Pending::new(Vec::new(), None);
        capped_raw.key = "cap-ready-short-circuit".to_owned();
        let unrelated_while_capped = Arc::new(capped_raw);
        let capped_call_started = Instant::now();
        assert!(ready(&unrelated_while_capped).is_none());
        assert!(
            capped_call_started.elapsed() < Duration::from_millis(150),
            "ready() while capped must resolve immediately without stalling wait_budget()"
        );
        assert!(matches!(unrelated_while_capped.made.get(), Some(None)));
        assert_eq!(waiting(), 0);

        // Release `gate_cap` so stalled workers return, reclaim `n_workers` slots cleanly,
        // retire surplus threads, and verify a fresh job executes normally afterward.
        *gate_cap.0.lock().unwrap() = true;
        gate_cap.1.notify_all();
        let heal_start = Instant::now();
        while (active_hooks.load(Ordering::Acquire) > 0
            || LIVE_WORKERS.load(Ordering::Acquire) != n_workers
            || TOTAL_WORKERS.load(Ordering::Acquire) != n_workers)
            && heal_start.elapsed() < Duration::from_secs(10)
        {
            std::thread::sleep(Duration::from_millis(5));
            sweep_abandoned(crate::host::now_us());
        }
        assert_eq!(LIVE_WORKERS.load(Ordering::Acquire), n_workers);
        assert_eq!(TOTAL_WORKERS.load(Ordering::Acquire), n_workers);

        let mut healed_raw = Pending::new(Vec::new(), None);
        healed_raw.key = "cap-healed-job".to_owned();
        healed_raw.make_hook = Some(Arc::new(|_| {}));
        let healthy_after_heal = Arc::new(healed_raw);
        start(&healthy_after_heal, REQUESTED);
        let heal_job_wait = Instant::now();
        while !matches!(healthy_after_heal.made.get(), Some(None))
            && heal_job_wait.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert!(matches!(healthy_after_heal.made.get(), Some(None)));
        assert_eq!(healthy_after_heal.test_attempts.load(Ordering::Acquire), 1);
    }

    #[test]
    fn abandoned_worker_paused_before_publish_cannot_clobber_retry() {
        use std::sync::atomic::AtomicUsize;

        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(workers(), "worker pool must start");

        for panic_first in [false, true] {
            let active = Arc::new(AtomicUsize::new(0));
            let first_seq = Arc::new(AtomicU64::new(0));
            let a0_paused = Arc::new(AtomicBool::new(false));
            let a0_resumed = Arc::new(AtomicBool::new(false));
            let a1_paused = Arc::new(AtomicBool::new(false));
            let gate0 = Arc::new((Mutex::new(false), Condvar::new()));
            let gate1 = Arc::new((Mutex::new(false), Condvar::new()));

            struct GateReset(
                Arc<(Mutex<bool>, Condvar)>,
                Arc<(Mutex<bool>, Condvar)>,
                Arc<AtomicUsize>,
            );
            impl Drop for GateReset {
                fn drop(&mut self) {
                    for g in [&self.0, &self.1] {
                        *g.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        g.1.notify_all();
                    }
                    let t0 = Instant::now();
                    while self.2.load(Ordering::Acquire) > 0
                        && t0.elapsed() < Duration::from_secs(10)
                    {
                        std::thread::yield_now();
                    }
                }
            }
            let _reset = GateReset(gate0.clone(), gate1.clone(), active.clone());

            let mut raw = Pending::new(Vec::new(), None);
            raw.key = format!("publish-race-{panic_first}");
            if panic_first {
                raw.make_hook = Some(Arc::new(|attempt| {
                    if attempt == 0 {
                        panic!("synthetic worker panic before publish");
                    }
                }));
            }
            raw.before_publish_hook = Some({
                let active = active.clone();
                let first_seq = first_seq.clone();
                let a0_paused = a0_paused.clone();
                let a0_resumed = a0_resumed.clone();
                let a1_paused = a1_paused.clone();
                let gate0 = gate0.clone();
                let gate1 = gate1.clone();
                Arc::new(move |seq_opt, _built_some| {
                    active.fetch_add(1, Ordering::AcqRel);
                    let seq = seq_opt.expect("worker sequence");
                    let is_first = match first_seq.compare_exchange(
                        0,
                        seq,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => true,
                        Err(cur) => cur == seq,
                    };
                    let (paused, gate) = if is_first {
                        (&a0_paused, &gate0)
                    } else {
                        (&a1_paused, &gate1)
                    };
                    paused.store(true, Ordering::Release);
                    let mut release = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                    let t0 = Instant::now();
                    while !*release && t0.elapsed() < Duration::from_secs(10) {
                        release = gate
                            .1
                            .wait_timeout(release, Duration::from_secs(1))
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                    if is_first {
                        a0_resumed.store(true, Ordering::Release);
                    }
                    active.fetch_sub(1, Ordering::AcqRel);
                })
            });
            let p = Arc::new(raw);
            start(&p, REQUESTED);

            let wait0 = Instant::now();
            while (!a0_paused.load(Ordering::Acquire) || p.claimed_us.load(Ordering::Acquire) == 0)
                && wait0.elapsed() < Duration::from_secs(5)
            {
                std::thread::yield_now();
            }
            assert!(a0_paused.load(Ordering::Acquire));

            let c0 = p.claimed_us.load(Ordering::Acquire);
            assert!(recover_abandoned(&p, c0 + ABANDONED_US + 1));

            let wait1 = Instant::now();
            while (!a1_paused.load(Ordering::Acquire) || p.claimed_us.load(Ordering::Acquire) == 0)
                && wait1.elapsed() < Duration::from_secs(5)
            {
                std::thread::yield_now();
            }
            assert!(a1_paused.load(Ordering::Acquire));

            // Let stale Attempt 0 finish its publish path while Retry Attempt 1 is paused.
            *gate0.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            gate0.1.notify_all();
            let wait_resumed = Instant::now();
            while !a0_resumed.load(Ordering::Acquire)
                && wait_resumed.elapsed() < Duration::from_secs(5)
            {
                std::thread::yield_now();
            }
            assert!(a0_resumed.load(Ordering::Acquire));
            std::thread::sleep(Duration::from_millis(25));

            assert!(
                p.made.get().is_none(),
                "stale attempt must not publish None after losing claim_seq under publish_lock"
            );
            assert!(p.in_waiting.load(Ordering::Relaxed));

            // Now let Retry Attempt 1 publish and finish waiting.
            *gate1.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
            gate1.1.notify_all();
            let wait_done = Instant::now();
            while (p.made.get().is_none() || p.in_waiting.load(Ordering::Relaxed))
                && wait_done.elapsed() < Duration::from_secs(5)
            {
                std::thread::yield_now();
            }
            assert!(matches!(p.made.get(), Some(None)));
            assert!(!p.in_waiting.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn second_timeout_abandonment_runs_drained_outside_queue_lock() {
        use std::sync::atomic::AtomicUsize;

        let _pool_guard = TEST_POOL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(workers(), "worker pool must start");
        let wait_zero = Instant::now();
        while waiting() > 0 && wait_zero.elapsed() < Duration::from_secs(5) {
            std::thread::yield_now();
        }
        assert_eq!(waiting(), 0);

        let gate_sweep = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_recover = Arc::new((Mutex::new(false), Condvar::new()));
        let active = Arc::new(AtomicUsize::new(0));
        let drained_calls = Arc::new(AtomicUsize::new(0));

        struct DrainedReset {
            gates: [Arc<(Mutex<bool>, Condvar)>; 2],
            active: Arc<AtomicUsize>,
        }
        impl Drop for DrainedReset {
            fn drop(&mut self) {
                TEST_ABANDONED_US.store(0, Ordering::Release);
                *TEST_DRAINED_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = None;
                for g in &self.gates {
                    *g.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                    g.1.notify_all();
                }
                let t0 = Instant::now();
                while self.active.load(Ordering::Acquire) > 0
                    && t0.elapsed() < Duration::from_secs(10)
                {
                    std::thread::yield_now();
                }
            }
        }
        let _reset = DrainedReset {
            gates: [gate_sweep.clone(), gate_recover.clone()],
            active: active.clone(),
        };

        *TEST_DRAINED_HOOK.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new({
            let drained_calls = drained_calls.clone();
            move || {
                assert!(
                    QUEUE.try_lock().is_ok(),
                    "drained() must run after dropping QUEUE lock"
                );
                drained_calls.fetch_add(1, Ordering::AcqRel);
            }
        }));

        // Case 1: second timeout via `sweep_abandoned`.
        TEST_ABANDONED_US.store(50_000, Ordering::Release);
        let mut sweep_raw = Pending::new(Vec::new(), None);
        sweep_raw.key = "drained-outside-queue-sweep".to_owned();
        sweep_raw.make_hook = Some({
            let active = active.clone();
            let gate = gate_sweep.clone();
            Arc::new(move |_| {
                active.fetch_add(1, Ordering::AcqRel);
                let mut release = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                let t0 = Instant::now();
                while !*release && t0.elapsed() < Duration::from_secs(10) {
                    release = gate
                        .1
                        .wait_timeout(release, Duration::from_secs(1))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                active.fetch_sub(1, Ordering::AcqRel);
            })
        });
        let p_sweep = Arc::new(sweep_raw);
        start(&p_sweep, REQUESTED);
        let t0 = Instant::now();
        while p_sweep.test_attempts.load(Ordering::Acquire) < 1
            && t0.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert_eq!(p_sweep.test_attempts.load(Ordering::Acquire), 1);
        std::thread::sleep(Duration::from_millis(70));
        sweep_abandoned(crate::host::now_us());

        while p_sweep.test_attempts.load(Ordering::Acquire) < 2
            && t0.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        assert_eq!(p_sweep.test_attempts.load(Ordering::Acquire), 2);
        std::thread::sleep(Duration::from_millis(70));
        let before_sweep = drained_calls.load(Ordering::Acquire);
        sweep_abandoned(crate::host::now_us());
        assert_eq!(drained_calls.load(Ordering::Acquire), before_sweep + 1);
        assert!(matches!(p_sweep.made.get(), Some(None)));
        assert_eq!(waiting(), 0);

        // Case 2: second timeout via `recover_abandoned`.
        TEST_ABANDONED_US.store(0, Ordering::Release);
        let mut recover_raw = Pending::new(Vec::new(), None);
        recover_raw.key = "drained-outside-queue-recover".to_owned();
        recover_raw.make_hook = Some({
            let active = active.clone();
            let gate = gate_recover.clone();
            Arc::new(move |_| {
                active.fetch_add(1, Ordering::AcqRel);
                let mut release = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                let t0 = Instant::now();
                while !*release && t0.elapsed() < Duration::from_secs(10) {
                    release = gate
                        .1
                        .wait_timeout(release, Duration::from_secs(1))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                active.fetch_sub(1, Ordering::AcqRel);
            })
        });
        let p_recover = Arc::new(recover_raw);
        start(&p_recover, REQUESTED);
        let t1 = Instant::now();
        while (p_recover.test_attempts.load(Ordering::Acquire) < 1
            || p_recover.claimed_us.load(Ordering::Acquire) == 0)
            && t1.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        let c0 = p_recover.claimed_us.load(Ordering::Acquire);
        assert!(recover_abandoned(&p_recover, c0 + ABANDONED_US + 1));

        while (p_recover.test_attempts.load(Ordering::Acquire) < 2
            || p_recover.claimed_us.load(Ordering::Acquire) == 0)
            && t1.elapsed() < Duration::from_secs(5)
        {
            std::thread::yield_now();
        }
        let c1 = p_recover.claimed_us.load(Ordering::Acquire);
        let before_recover = drained_calls.load(Ordering::Acquire);
        assert!(!recover_abandoned(&p_recover, c1 + ABANDONED_US + 1));
        assert_eq!(drained_calls.load(Ordering::Acquire), before_recover + 1);
        assert!(matches!(p_recover.made.get(), Some(None)));
        assert_eq!(waiting(), 0);
    }
}
