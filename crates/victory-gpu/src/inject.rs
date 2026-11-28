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

/// The next iteration count: `iters` took `took` ns, the target is
/// `target` ns; at most halved or doubled a step.
pub(crate) fn next_iters(iters: u64, took: u64, target: u64) -> u64 {
    if took == 0 {
        return iters;
    }
    let ratio = (target as f64 / took as f64).clamp(0.5, 2.0);
    ((iters as f64 * ratio) as u64).clamp(1_000, 4_000_000_000)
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

    struct Card {
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        buffer: ID3D12Resource,
        heap: ID3D12QueryHeap,
        back: ID3D12Resource,
        mapped: usize,
        frequency: u64,
        /// Allocator, list, and the fence value behind its last run.
        sets: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
        fence: ID3D12Fence,
        sent: u64,
        next: usize,
        iters: u64,
    }

    // SAFETY: D3D12 objects are free-threaded; used under a lock.
    unsafe impl Send for Card {}

    static CARD: std::sync::Mutex<Option<Option<Card>>> = std::sync::Mutex::new(None);

    fn make() -> Option<Card> {
        let host = crate::host::host()?;
        let device = host.device();
        // SAFETY: plain object creation from a source of ours.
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
            let back = host.read_back_buffer(16 * SETS as u64)?;
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).ok()?;
            let mut sets = Vec::with_capacity(SETS);
            for _ in 0..SETS {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                list.Close().ok()?;
                sets.push((allocator, list, 0));
            }
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let frequency = host.timestamp_frequency();
            if mapped.is_null() || frequency == 0 {
                return None;
            }
            tracing::info!("a compute dispatch a frame spins on the card before the present's copy (VICTORY_INJECT_DELAY=card:..)");
            Some(Card {
                root,
                pso,
                buffer,
                heap: heap?,
                back,
                mapped: mapped as usize,
                frequency,
                sets,
                fence,
                sent: 0,
                next: 0,
                iters: 1 << 20,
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
        let i = c.next;
        // SAFETY: our fence, event, lists and query heap; a set is reset
        // only once the card has passed its last run.
        unsafe {
            let (_, _, used) = c.sets[i];
            if used > 0 && c.fence.GetCompletedValue() < used {
                CARD_SKIPPED.fetch_add(1, Relaxed);
                return;
            }
            if used > 0 {
                // What the set's last run took on the card: steer the count.
                let p = (c.mapped as *const u64).add(i * 2);
                let (b, e) = (p.read_volatile(), p.add(1).read_volatile());
                if e > b {
                    let took = ((e - b) as u128 * 1_000_000_000 / c.frequency as u128) as u64;
                    CARD_LAST.store(took, Relaxed);
                    c.iters = next_iters(c.iters, took, target);
                }
            }
            let (allocator, list, _) = &c.sets[i];
            if allocator.Reset().is_err() || list.Reset(allocator, &c.pso).is_err() {
                return;
            }
            let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
            list.SetComputeRootSignature(&c.root);
            list.ResourceBarrier(std::slice::from_ref(&barrier));
            list.EndQuery(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i as u32);
            let iters = c.iters.min(u64::from(u32::MAX)) as u32;
            list.SetComputeRoot32BitConstants(0, 2, [iters, c.sent as u32].as_ptr().cast(), 0);
            list.SetComputeRootUnorderedAccessView(1, c.buffer.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(std::slice::from_ref(&barrier));
            list.EndQuery(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i as u32 + 1);
            list.ResolveQueryData(&c.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * i as u32, 2, &c.back, 16 * i as u64);
            if list.Close().is_err() {
                return;
            }
            let Ok(cast) = list.cast::<ID3D12CommandList>() else { return };
            crate::timeline::execute(queue, &[Some(cast)], crate::timeline::Label::Inject, 0);
            c.sent += 1;
            let _ = queue.Signal(&c.fence, c.sent);
            c.sets[i].2 = c.sent;
            c.next = (i + 1) % SETS;
            CARD_ITERS.store(c.iters, Relaxed);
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
        assert_eq!(next_iters(1_000_000, 5_000_000, 10_000_000), 2_000_000);
        assert_eq!(next_iters(1_000_000, 40_000_000, 10_000_000), 500_000);
        assert_eq!(next_iters(1_000_000, 8_000_000, 10_000_000), 1_250_000);
        assert_eq!(next_iters(1_000_000, 0, 10_000_000), 1_000_000);
        assert_eq!(next_iters(1_500, 10_000_000, 1), 1_000);
    }
}
