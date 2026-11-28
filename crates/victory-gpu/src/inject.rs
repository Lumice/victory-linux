//! A fixed delay a frame, put in one place (`VICTORY_INJECT_DELAY=<where>:<ms>`,
//! off by default; experiment E1b of `victory-trial/briefs/memory-split-advice-v2.md`).
//!
//! The slope of the frame's time against a delay added at one place says
//! how much of that place is on the frame's critical path: about 1 ms a
//! millisecond if the frame waits for it, about 0 if something else hides
//! it. One place a run:
//!
//! - `submit`: our submit thread spins `ms` before it prepares the first
//!   title submission after each present (as if preparing cost that much);
//! - `record`: the title's recording calls (`crate::list` hooks, on the
//!   title's own threads) spin, `ms` a frame in all, spread evenly over the
//!   calls (each takes the frame's budget over last frame's call count);
//! - `card`: one compute dispatch a frame on the direct queue, between UAV
//!   barriers, just before the present's own copy, that spins on the card
//!   for `ms` (its iteration count follows its own timestamps).
//!
//! `VICTORY_INJECT_FROM=<s>` (process age, default 0) holds the delay off
//! until then, so the boot is the same as without it. Each frame's delay
//! is noted on the timeline (`crate::timeline`, `inject` events).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};

/// Where the delay goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Where {
    Submit = 0,
    Record = 1,
    Card = 2,
}

/// `<where>:<ms>` as the switch says it; `None` if it says nothing valid.
pub(crate) fn parse(v: &str) -> Option<(Where, u64)> {
    let (place, ms) = v.trim().split_once(':')?;
    let place = match place.trim() {
        "submit" => Where::Submit,
        "record" => Where::Record,
        "card" => Where::Card,
        _ => return None,
    };
    let ms: f64 = ms.trim().parse().ok()?;
    (ms > 0.0 && ms <= 1000.0).then_some((place, (ms * 1e6) as u64))
}

/// The switch: where, and nanoseconds a frame.
fn config() -> Option<(Where, u64)> {
    static C: OnceLock<Option<(Where, u64)>> = OnceLock::new();
    *C.get_or_init(|| {
        let raw = std::env::var("VICTORY_INJECT_DELAY").ok()?;
        let parsed = parse(&raw);
        if parsed.is_none() {
            tracing::warn!(value = %raw, "VICTORY_INJECT_DELAY is not <submit|record|card>:<ms>; no delay is added");
        }
        parsed
    })
}

/// The switch as text, for the timeline's file.
pub(crate) fn describe() -> String {
    match config() {
        Some((w, ns)) => format!("{}:{}", ["submit", "record", "card"][w as usize], ns as f64 / 1e6),
        None => "none".into(),
    }
}

/// Spins the calling thread for `ns` nanoseconds.
pub(crate) fn spin(ns: u64) {
    let until = std::time::Instant::now() + std::time::Duration::from_nanos(ns);
    while std::time::Instant::now() < until {
        std::hint::spin_loop();
    }
}

/// The delay is armed for this frame (from [`frame`] to its use).
static ARMED: AtomicBool = AtomicBool::new(false);
/// Nanoseconds spun since the last [`frame`].
static SPUN: AtomicU64 = AtomicU64::new(0);
/// `record`: nanoseconds left this frame, the slice each call takes, and
/// the calls since the last [`frame`].
static BUDGET: AtomicI64 = AtomicI64::new(0);
static SLICE: AtomicU64 = AtomicU64::new(0);
static CALLS: AtomicU64 = AtomicU64::new(0);

/// The slice of a frame's `budget` (ns) each of `calls` recording calls
/// takes: the budget spread over last frame's calls, at least 0.5 us and
/// at most 200 us a call (so a frame with fewer calls gets less of it).
pub(crate) fn slice(budget: u64, calls: u64) -> u64 {
    if calls == 0 {
        return 100_000.min(budget);
    }
    (budget / calls).clamp(500, 200_000).min(budget)
}

/// A frame ends (the title's present returns): the next frame's delay is
/// armed, and what this one added is noted.
#[cfg(windows)]
pub(crate) fn frame() {
    let Some((place, ns)) = config() else { return };
    static FROM: OnceLock<f64> = OnceLock::new();
    let from = *FROM.get_or_init(|| {
        std::env::var("VICTORY_INJECT_FROM").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.0)
    });
    let spun = SPUN.swap(0, Relaxed);
    crate::timeline::note(crate::timeline::K::Inject, spun / 1000, place as u32);
    let on = from <= 0.0 || process_age() >= from;
    if place == Where::Record {
        let calls = CALLS.swap(0, Relaxed);
        SLICE.store(if on { slice(ns, calls) } else { 0 }, Relaxed);
        BUDGET.store(if on { ns as i64 } else { 0 }, Relaxed);
    }
    ARMED.store(on, Relaxed);
    log(place, ns, spun);
}

/// The process's age in seconds (from its creation time).
#[cfg(windows)]
pub(crate) fn process_age() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::SystemInformation::GetSystemTimePreciseAsFileTime;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user, mut now) = (zero, zero, zero, zero, zero);
    // SAFETY: our own process and valid out pointers.
    unsafe {
        GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user);
        GetSystemTimePreciseAsFileTime(&mut now);
    }
    let v = |t: FILETIME| u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime);
    v(now).saturating_sub(v(created)) as f64 / 1e7
}

/// Every 5 s: what was added, a frame.
#[cfg(windows)]
fn log(place: Where, ns: u64, spun: u64) {
    static SINCE: std::sync::Mutex<Option<(std::time::Instant, u64, u64)>> = std::sync::Mutex::new(None);
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let (at, frames, total) = since.get_or_insert((std::time::Instant::now(), 0, 0));
    *frames += 1;
    *total += spun;
    if at.elapsed() < std::time::Duration::from_secs(5) {
        return;
    }
    let card = CARD_LAST.load(Relaxed);
    tracing::info!(
        "injected delay per frame (VICTORY_INJECT_DELAY={}): {:.2} ms added on the CPU over {} frames, target {:.1} ms{}",
        describe(),
        *total as f64 / 1e6 / *frames as f64,
        *frames,
        ns as f64 / 1e6,
        if place == Where::Card {
            format!(
                "; on the card the last dispatch took {:.2} ms at {} iterations, {} frames skipped (the set was still in use)",
                card as f64 / 1e6,
                CARD_ITERS.load(Relaxed),
                CARD_SKIPPED.load(Relaxed)
            )
        } else {
            String::new()
        }
    );
    *since = Some((std::time::Instant::now(), 0, 0));
}

/// `submit`: called by the submitting thread before it prepares a title
/// submission; the first after each present spins.
pub(crate) fn before_submit() {
    if config().is_none_or(|c| c.0 != Where::Submit) || !ARMED.swap(false, Relaxed) {
        return;
    }
    let ns = config().map_or(0, |c| c.1);
    spin(ns);
    SPUN.fetch_add(ns, Relaxed);
}

/// `record`: called by every recording call on the title's threads.
#[inline]
pub(crate) fn record_call() {
    if config().is_none_or(|c| c.0 != Where::Record) {
        return;
    }
    CALLS.fetch_add(1, Relaxed);
    let slice = SLICE.load(Relaxed);
    if slice == 0 {
        return;
    }
    let left = BUDGET.fetch_sub(slice as i64, Relaxed);
    if left <= 0 {
        return;
    }
    let ns = slice.min(left as u64);
    spin(ns);
    SPUN.fetch_add(ns, Relaxed);
}

/// `card`: the last dispatch's time on the card (ns), its iterations, and
/// frames whose dispatch was skipped.
static CARD_LAST: AtomicU64 = AtomicU64::new(0);
static CARD_ITERS: AtomicU64 = AtomicU64::new(0);
static CARD_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// The fewest iterations a spin runs.
pub(crate) const MIN_ITERS: u64 = 1_000;

/// The next iteration count of the card's spin. `measured` is the last run
/// the card timed (its iterations, its nanoseconds), `current` the count
/// now: scaled from the measured run to `target`, but at most 1.25 times
/// `current` (a run the card times comes back four frames late, so a
/// faster climb would overshoot) and at least a tenth of it, within
/// [`MIN_ITERS`] and `cap`. A run too short to time (under 20 us) only
/// lets the count grow.
pub(crate) fn next_iters(current: u64, measured: Option<(u64, u64)>, target: u64, cap: u64) -> u64 {
    let current = current.max(MIN_ITERS) as f64;
    let next = match measured {
        Some((n, took)) if took >= 20_000 => (n as f64 * target as f64 / took as f64).clamp(current * 0.1, current * 1.25),
        Some(_) => current * 1.25,
        None => current,
    };
    (next as u64).clamp(MIN_ITERS, cap.max(MIN_ITERS))
}

/// Whether this frame's spin is left out: the last one the card timed
/// took over four times the target (a hard cap on what the delay can cost).
pub(crate) fn over_cap(last_took: u64, target: u64) -> bool {
    last_took > target.saturating_mul(4)
}

#[cfg(windows)]
pub(crate) use card::card;

#[cfg(windows)]
mod card {
    use super::*;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::{Interface, s};

    /// One thread, a long chain of dependent multiply-adds, one store.
    const SPIN: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer What : register(b0) { uint spin; uint seed; };
RWByteAddressBuffer memory : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint h = seed;
    [loop]
    for (uint i = 0; i < spin; i++) {
        h = h * 1664525u + 1013904223u;
    }
    memory.Store(0, h);
}
"#;

    const SETS: usize = 4;

    /// One frame's spin: its allocator and list (recorded again each use),
    /// two closed lists that each write one timestamp around it (a list's
    /// own timestamps came back about 0 ms around its dispatch, run
    /// ge-meeyao-e1-card10-r1, so the steering climbed to 4e9 iterations
    /// and frames of 1.5-3.8 s), the fence value behind its last run and
    /// the iterations it ran.
    struct Set {
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        begin: ID3D12CommandList,
        end: ID3D12CommandList,
        used: u64,
        iters: u64,
    }

    struct Card {
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        buffer: ID3D12Resource,
        _heap: ID3D12QueryHeap,
        _back: ID3D12Resource,
        mapped: usize,
        frequency: u64,
        sets: Vec<Set>,
        fence: ID3D12Fence,
        sent: u64,
        next: usize,
        iters: u64,
        cap: u64,
        /// The last run the card timed: iterations, nanoseconds.
        measured: Option<(u64, u64)>,
    }

    // SAFETY: D3D12 objects are free-threaded; used under a lock.
    unsafe impl Send for Card {}

    static CARD: std::sync::Mutex<Option<Option<Card>>> = std::sync::Mutex::new(None);

    fn make() -> Option<Card> {
        let host = crate::host::host()?;
        let device = host.device();
        // SAFETY: plain object creation from a source of ours; the stamp
        // lists are recorded once and closed.
        unsafe {
            let mut code: Option<ID3DBlob> = None;
            D3DCompile(SPIN.as_ptr().cast(), SPIN.len(), s!("inject"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None)
                .ok()?;
            let code = code?;
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).ok()?;
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
                .ok()?;
            let buffer = host.uav_buffer(256)?;
            let mut heap: Option<ID3D12QueryHeap> = None;
            device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * SETS as u32, NodeMask: 0 },
                    &mut heap,
                )
                .ok()?;
            let heap = heap?;
            let back = host.read_back_buffer(16 * SETS as u64)?;
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).ok()?;
            let mut sets = Vec::with_capacity(SETS);
            for i in 0..SETS as u32 {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                list.Close().ok()?;
                let begin: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                begin.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i);
                begin.Close().ok()?;
                let end: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                end.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i + 1);
                end.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i, 2, &back, 16 * u64::from(i));
                end.Close().ok()?;
                sets.push(Set { allocator, list, begin: begin.cast().ok()?, end: end.cast().ok()?, used: 0, iters: 0 });
            }
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let frequency = host.timestamp_frequency();
            if mapped.is_null() || frequency == 0 {
                return None;
            }
            let cap = std::env::var("VICTORY_INJECT_CARD_MAX_ITERS")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(1 << 26)
                .clamp(MIN_ITERS, u64::from(u32::MAX));
            tracing::info!(
                cap,
                "a compute dispatch a frame spins on the card before the present's copy (VICTORY_INJECT_DELAY=card:..), \
                 timed by stamp lists of its own, at most {cap} iterations (VICTORY_INJECT_CARD_MAX_ITERS)"
            );
            Some(Card {
                root,
                pso,
                buffer,
                _heap: heap,
                _back: back,
                mapped: mapped as usize,
                frequency,
                sets,
                fence,
                sent: 0,
                next: 0,
                iters: 1 << 18,
                cap,
                measured: None,
            })
        }
    }

    /// `card`: called before the present's own copy goes to `queue` (the
    /// host's direct queue); the first after each present sends the spin.
    pub(crate) fn card(queue: &ID3D12CommandQueue) {
        let Some((Where::Card, target)) = config() else { return };
        if !ARMED.swap(false, Relaxed) {
            return;
        }
        let mut card = CARD.lock().unwrap_or_else(|e| e.into_inner());
        let Some(c) = card.get_or_insert_with(make).as_mut() else { return };
        // SAFETY: our fence, lists and read-back memory; a set is reset
        // only once the card has passed its last run.
        unsafe {
            // Every set the card has finished: its run's time, newest last.
            let done = c.fence.GetCompletedValue();
            for k in 1..=SETS {
                let j = (c.next + k) % SETS;
                let set = &mut c.sets[j];
                if set.used == 0 || set.used > done || set.iters == 0 {
                    continue;
                }
                let p = (c.mapped as *const u64).add(j * 2);
                let (b, e) = (p.read_volatile(), p.add(1).read_volatile());
                let took = if e > b { ((e - b) as u128 * 1_000_000_000 / c.frequency as u128) as u64 } else { 0 };
                c.measured = Some((set.iters, took));
                CARD_LAST.store(took, Relaxed);
                set.iters = 0;
            }
            let i = c.next;
            if c.sets[i].used > done {
                CARD_SKIPPED.fetch_add(1, Relaxed);
                return;
            }
            if c.measured.is_some_and(|(_, took)| over_cap(took, target)) {
                // Cool down: this frame has none, the next one far fewer.
                CARD_SKIPPED.fetch_add(1, Relaxed);
                c.iters = next_iters(c.iters, c.measured, target, c.cap);
                c.measured = None;
                return;
            }
            c.iters = next_iters(c.iters, c.measured, target, c.cap);
            let set = &c.sets[i];
            if set.allocator.Reset().is_err() || set.list.Reset(&set.allocator, &c.pso).is_err() {
                return;
            }
            let list = &set.list;
            let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
            list.SetComputeRootSignature(&c.root);
            list.ResourceBarrier(std::slice::from_ref(&barrier));
            let iters = c.iters.min(c.cap) as u32;
            list.SetComputeRoot32BitConstants(0, 2, [iters, c.sent as u32].as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, c.buffer.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(std::slice::from_ref(&barrier));
            if list.Close().is_err() {
                return;
            }
            let Ok(cast) = list.cast::<ID3D12CommandList>() else { return };
            let lists = [Some(set.begin.clone()), Some(cast), Some(set.end.clone())];
            crate::timeline::execute(queue, &lists, crate::timeline::Label::Inject, 0);
            c.sent += 1;
            let _ = queue.Signal(&c.fence, c.sent);
            c.sets[i].used = c.sent;
            c.sets[i].iters = u64::from(iters);
            c.next = (i + 1) % SETS;
            CARD_ITERS.store(u64::from(iters), Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_a_place_and_milliseconds() {
        assert_eq!(parse("submit:10"), Some((Where::Submit, 10_000_000)));
        assert_eq!(parse(" record : 2.5 "), Some((Where::Record, 2_500_000)));
        assert_eq!(parse("card:10"), Some((Where::Card, 10_000_000)));
        assert_eq!(parse("card"), None);
        assert_eq!(parse("gpu:10"), None);
        assert_eq!(parse("submit:0"), None);
        assert_eq!(parse("submit:-3"), None);
        assert_eq!(parse("submit:x"), None);
    }

    #[test]
    fn a_frames_budget_is_spread_over_last_frames_calls() {
        // 10 ms over 20,000 calls: 500 ns each.
        assert_eq!(slice(10_000_000, 20_000), 500);
        // Over 100,000 calls: still 500 ns (the floor); the budget runs out first.
        assert_eq!(slice(10_000_000, 100_000), 500);
        // Over 10 calls: at most 200 us each.
        assert_eq!(slice(10_000_000, 10), 200_000);
        // No calls known: 100 us slices.
        assert_eq!(slice(10_000_000, 0), 100_000);
        assert_eq!(slice(50_000, 0), 50_000);
    }

    #[test]
    fn the_cards_spin_follows_its_own_time() {
        let cap = 1 << 26;
        // Measured: 1M iterations took 5 ms; the target is 10 ms: 2M, but
        // at most 1.25 times the current count a step.
        assert_eq!(next_iters(1_000_000, Some((1_000_000, 5_000_000)), 10_000_000, cap), 1_250_000);
        assert_eq!(next_iters(1_800_000, Some((1_000_000, 5_000_000)), 10_000_000, cap), 2_000_000);
        // Too long: straight down to what the measurement says.
        assert_eq!(next_iters(1_000_000, Some((1_000_000, 40_000_000)), 10_000_000, cap), 250_000);
        // A far stale overshoot is cut to a tenth at most a step.
        assert_eq!(next_iters(1_000_000, Some((1_000_000, 2_000_000_000)), 10_000_000, cap), 100_000);
        // Too short to time (the e1-card10-r1 case): grows, but never past the cap.
        assert_eq!(next_iters(1_000_000, Some((1_000_000, 0)), 10_000_000, cap), 1_250_000);
        assert_eq!(next_iters(cap, Some((cap, 0)), 10_000_000, cap), cap);
        // Nothing measured yet: unchanged; never under the floor.
        assert_eq!(next_iters(1_000_000, None, 10_000_000, cap), 1_000_000);
        assert_eq!(next_iters(10, Some((1_500, 10_000_000)), 1, cap), MIN_ITERS);
        // Repeated steps from the e1-card10-r1 start never pass the cap.
        let mut n = 1 << 18;
        for _ in 0..200 {
            n = next_iters(n, Some((n, 0)), 10_000_000, cap);
        }
        assert_eq!(n, cap);
    }

    #[test]
    fn a_spin_far_over_its_target_skips_a_frame() {
        assert!(!over_cap(10_000_000, 10_000_000));
        assert!(!over_cap(40_000_000, 10_000_000));
        assert!(over_cap(40_000_001, 10_000_000));
        assert!(over_cap(1_862_000_000, 10_000_000));
    }
}
