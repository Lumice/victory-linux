//! A least amount of indirect light.
//!
//! Ported from Belobug's VIctory-Belobug-AMD (`crates/victory-gpu/src/ambient.rs`,
//! commits 0603123, 4f45ab8, 4ffc476, cd9f78c and 44dcd43, GPL-3.0-or-later),
//! without its unfinished sky-following light.
//!
//! The title's indirect diffuse light comes from probes it fills by tracing
//! rays, which do not run here yet: its program that resolves them
//! (`CS_ScreenProbes_TemporalResolve_*`) leaves next to nothing, and whatever
//! the sun does not reach directly is black. Right after that program, its
//! output is replaced by a constant, with less of it in creases and under
//! objects (worked out from the scene's depth). The title's own lighting
//! then applies it with the surfaces' colours.
//!
//! - `VICTORY_AMBIENT=<level>`: off by default here; `"on"` uses 0.6, `"1"`
//!   or any positive float uses that level; `"off"`, `"0"`, or empty keeps the
//!   title's own output.
//! - `VICTORY_AMBIENT_TINT=r,g,b`: its colour (warm white by default).
//! - `VICTORY_AMBIENT_SHADE=strength,radius,near,tan_y`: how much less
//!   reaches creases (strength 0 for none).
//! - `VICTORY_AMBIENT_REFLECT=<part>`: the title's reflections are held to
//!   this part of the light (0.5 by default, 0 leaves them alone). Without
//!   rays they are the open sky's on every glossy surface, indoors too.
//! - `VICTORY_AMBIENT_FILE=<file>` (diagnostics builds): `level r g b`, then
//!   optionally the four shade numbers, then the reflection part and a
//!   least reflection, read twice a second to tune by eye in a running game.
//!
//! shortcut: the same light everywhere, from everywhere; gone once rays run.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::{HostList, host};
use crate::object::This;

/// The programs it follows, by the start of their name.
pub(crate) const PROGRAM: &[u8] = b"CS_ScreenProbes_TemporalResolve";
/// Where they write the indirect diffuse light (R9G9B9E5 as 32-bit
/// integers): root parameter and place in its table.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
/// Where the resolve reads the scene's depth (reversed, D32 with stencil):
/// root parameter and place in its table.
pub(crate) const DEPTH: (u8, u32) = (0, 464);

/// The program that writes the title's reflections for the last time in a
/// frame, by the start of its name, and where it writes them (R9G9B9E5 as
/// 32-bit integers): root parameter and place in its table.
pub(crate) const REFLECTED: &[u8] = b"CS_UpdateHistory";
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

/// 0.6 looked balanced in Belobug's runs.
const DEFAULT: f32 = 0.6;

/// Parses `VICTORY_AMBIENT`, defaulting to off (`None`) unless explicitly set
/// to `"on"`, `"true"`, or a finite positive level (`> 0.0`, including `"1"`).
fn parse_level(raw: Option<&str>) -> Option<f32> {
    let set = raw?.trim();
    if set.is_empty()
        || set.eq_ignore_ascii_case("off")
        || set.eq_ignore_ascii_case("false")
        || set.eq_ignore_ascii_case("no")
    {
        return None;
    }
    if set.eq_ignore_ascii_case("on") || set.eq_ignore_ascii_case("true") {
        return Some(DEFAULT);
    }
    set.parse().ok().filter(|l: &f32| l.is_finite() && *l > 0.0)
}

/// The level; `None` if off.
pub(crate) fn level() -> Option<f32> {
    static LEVEL: OnceLock<f32> = OnceLock::new();
    let level = *LEVEL.get_or_init(|| {
        parse_level(std::env::var("VICTORY_AMBIENT").ok().as_deref()).unwrap_or(-1.0)
    });
    (level > 0.0).then_some(level)
}

/// The level and colour last read from `VICTORY_AMBIENT_FILE`, if any.
static LIVE: std::sync::Mutex<Option<(f32, [f32; 3])>> = std::sync::Mutex::new(None);
/// The shade's numbers, from the file.
static SHADE: std::sync::Mutex<Option<[f32; 4]>> = std::sync::Mutex::new(None);
/// The reflections' part, from the file.
static KEEP: std::sync::Mutex<Option<f32>> = std::sync::Mutex::new(None);
/// The least a reflection holds, as a part of the light: from the file
/// only (0 leaves dark reflections dark).
static LEAST: std::sync::Mutex<f32> = std::sync::Mutex::new(0.0);

fn tint() -> [f32; 3] {
    if let Some((_, tint)) = *LIVE.lock().unwrap_or_else(|e| e.into_inner()) {
        return tint;
    }
    static SET: OnceLock<[f32; 3]> = OnceLock::new();
    *SET.get_or_init(|| {
        let set: Vec<f32> = std::env::var("VICTORY_AMBIENT_TINT")
            .unwrap_or_default()
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        match set[..] {
            [r, g, b] => [r, g, b],
            _ => [1.0, 0.98, 0.94],
        }
    })
}

fn keep() -> f32 {
    if let Some(live) = *KEEP.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| {
        std::env::var("VICTORY_AMBIENT_REFLECT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|k: &f32| k.is_finite() && *k >= 0.0)
            .unwrap_or(0.5)
    })
}

/// Strength (0 for none), the radius looked at in metres, the near plane's
/// distance and the tangent of half the vertical field of view (the last
/// two are guesses the picture is not sensitive to).
fn shade() -> [f32; 4] {
    if let Some(live) = *SHADE.lock().unwrap_or_else(|e| e.into_inner()) {
        return live;
    }
    static SET: OnceLock<[f32; 4]> = OnceLock::new();
    *SET.get_or_init(|| {
        let mut shade = [1.0, 0.6, 0.1, 0.45];
        let set = std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default();
        for (to, v) in shade.iter_mut().zip(set.split(',')) {
            if let Ok(v) = v.trim().parse() {
                *to = v;
            }
        }
        shade
    })
}

/// The level from `VICTORY_AMBIENT_FILE`, if it gave one; starts the thread
/// that reads the file (diagnostics builds).
fn live_level() -> Option<f32> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if !cfg!(feature = "diagnostics") {
            return;
        }
        let Some(file) = std::env::var_os("VICTORY_AMBIENT_FILE") else { return };
        let _ = std::thread::Builder::new().name("victory-ambient".into()).spawn(move || {
            loop {
                let read: Vec<f32> = std::fs::read_to_string(&file)
                    .unwrap_or_default()
                    .split_whitespace()
                    .filter_map(|v| v.parse().ok())
                    .collect();
                if let [level, r, g, b, ref rest @ ..] = read[..] {
                    if let [s, rad, n, t, ref last @ ..] = rest[..] {
                        *SHADE.lock().unwrap_or_else(|e| e.into_inner()) = Some([s, rad, n, t]);
                        if let [k, ref floor @ ..] = last[..] {
                            *KEEP.lock().unwrap_or_else(|e| e.into_inner()) = Some(k.max(0.0));
                            *LEAST.lock().unwrap_or_else(|e| e.into_inner()) =
                                floor.first().map_or(0.0, |f| f.max(0.0));
                        }
                    }
                    let new = Some((level.max(0.0), [r, g, b]));
                    let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                    if *live != new {
                        tracing::info!(level, r, g, b, "ambient light set from the file");
                        *live = new;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        });
    });
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).map(|(level, _)| level)
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=10, b0), DescriptorTable(UAV(u0), SRV(t0))"
cbuffer Floor : register(b0) {
    float level; float3 tint;
    float strength; float radius; float near; float tan_y;
    float held; float floor_part;
};
RWTexture2D<uint> light : register(u0);
Texture2D<float> depth : register(t0);
float3 around() { return tint * level; }
// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = near / max(d, 1e-7);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}
// How much of the light from around reaches the texel: 1 in the open.
float open_to_light(int2 p, float2 size) {
    float3 c = seen(p, size);
    if (c.z > 400.0) return 1.0;
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx));
    if (dot(n, c) > 0.0) n = -n;
    float px = radius * size.y / (2.0 * tan_y * c.z);
    if (px < 1.5) return 1.0;
    px = min(px, 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    float sum = 0.0;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        float a = i * 2.399963 + noise * 6.2831853;
        float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
        float3 v = seen(p + int2(round(o)), size) - c;
        float vv = dot(v, v);
        float over = dot(v, n) - 0.004 * c.z - 0.005;
        sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
    }
    return saturate(1.0 - strength * 2.0 * sum / N);
}
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float most = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(most, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (most * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    light.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    if (held > 0.0) {
        // Reflections: no brighter than a part of the light around.
        const float3 LUMA = float3(0.2126, 0.7152, 0.0722);
        float3 there = unpack(light[at.xy]);
        float most = dot(around(), LUMA) * held;
        float has = dot(there, LUMA);
        float3 floor_light = around() * floor_part;
        if (has > most) light[at.xy] = pack(there * (most / has));
        else if (has < dot(floor_light, LUMA)) light[at.xy] = pack(floor_light);
        return;
    }
    // What the resolve left is not kept: without rays its inputs are never
    // written and it holds whatever their memory did.
    float open = strength > 0.0 ? open_to_light(int2(at.xy), float2(w, h)) : 1.0;
    light[at.xy] = pack(around() * open);
}
"#;

/// Descriptor pairs (UAV light + SRV depth) allocated per shader-visible
/// heap chunk. Retired chunks stay alive through [`HostList::keep_lease`]
/// and are reused only once no list still holds a lease
/// (`Arc::strong_count == 1`).
const CHUNK_PAIRS: u32 = 256;

struct HeapPool {
    active: std::sync::Arc<ID3D12DescriptorHeap>,
    used_pairs: u32,
    retired: Vec<std::sync::Arc<ID3D12DescriptorHeap>>,
    chunks_made: u32,
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heaps: Mutex<HeapPool>,
    step: u32,
    passes: AtomicU64,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn make_heap(device: &ID3D12Device) -> windows::core::Result<ID3D12DescriptorHeap> {
    // SAFETY: plain shader-visible descriptor heap creation.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: CHUNK_PAIRS * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })
    }
}

fn make(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let code = crate::host::compile_hlsl(SOURCE, "ambient", "main", "cs_5_1")?;
    // SAFETY: the root signature is inside the shader; plain creations.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let active = std::sync::Arc::new(make_heap(device)?);
        Ok(Pass {
            root,
            pso,
            heaps: Mutex::new(HeapPool {
                active,
                used_pairs: 0,
                retired: Vec::new(),
                chunks_made: 1,
            }),
            step: device.GetDescriptorHandleIncrementSize(kind),
            passes: AtomicU64::new(0),
        })
    }
}

impl Pass {
    /// Reserves one `(light UAV, depth SRV)` descriptor pair from the active
    /// chunk or recycles a retired chunk whose leases have all been dropped.
    fn alloc_pair(
        &self,
        device: &ID3D12Device,
    ) -> windows::core::Result<(std::sync::Arc<ID3D12DescriptorHeap>, u32)> {
        let mut pool = self.heaps.lock().unwrap_or_else(|e| e.into_inner());
        if pool.used_pairs >= CHUNK_PAIRS {
            let recycled = pool
                .retired
                .iter()
                .position(|h| std::sync::Arc::strong_count(h) == 1)
                .map(|i| pool.retired.swap_remove(i));
            let next = match recycled {
                Some(heap) => heap,
                None => {
                    let heap = std::sync::Arc::new(make_heap(device)?);
                    pool.chunks_made += 1;
                    heap
                }
            };
            let old = std::mem::replace(&mut pool.active, next);
            pool.retired.push(old);
            pool.used_pairs = 0;
        }
        let pair = pool.used_pairs;
        pool.used_pairs += 1;
        Ok((pool.active.clone(), pair * 2))
    }

    #[cfg(test)]
    fn chunks_made(&self) -> u32 {
        self.heaps.lock().unwrap_or_else(|e| e.into_inner()).chunks_made
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Replaces the resolve's light in `light` (in `list`, after the resolve),
/// with less in creases from `depth`. Returns whether a pass was recorded
/// (the list's descriptor heap, root signature and pipeline are then ours).
pub(crate) fn raise(list: &HostList, light: This, depth: Option<This>) -> bool {
    record(list, light, depth, 0.0)
}

/// Holds the reflections in `image` to a part of the ambient light, in
/// `list`, after the program that wrote them last. Whether it recorded
/// anything (the list's bindings are then ours).
pub(crate) fn hold(list: &HostList, image: This) -> bool {
    let held = keep();
    if held <= 0.0 || !record(list, image, None, held) {
        return false;
    }
    static HELD: std::sync::Once = std::sync::Once::new();
    HELD.call_once(|| tracing::info!(held, "reflections held to the ambient light"));
    true
}

fn record_resources(
    pass: &Pass,
    device: &ID3D12Device,
    list: &HostList,
    light: &ID3D12Resource,
    depth: Option<&ID3D12Resource>,
    constants: [f32; 10],
    width: u32,
    height: u32,
) -> bool {
    let Ok((heap, slot)) = pass.alloc_pair(device).inspect_err(|e| {
        static HEAP_WARN: std::sync::Once = std::sync::Once::new();
        HEAP_WARN.call_once(|| tracing::warn!(error = %e, "no ambient descriptor heap chunk"));
    }) else {
        return false;
    };
    list.keep(light);
    if let Some(depth) = depth {
        list.keep(depth);
    }
    list.keep_lease(heap.clone());
    let l = &list.list;
    uav_barrier(l);
    // SAFETY: an open list; live textures and a live shader-visible heap
    // retained by `list.keep_lease` until the list resets after GPU completion.
    unsafe {
        let cpu = heap.GetCPUDescriptorHandleForHeapStart();
        let gpu = heap.GetGPUDescriptorHandleForHeapStart();
        let at = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + (slot * pass.step) as usize,
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        device.CreateUnorderedAccessView(light, None::<&ID3D12Resource>, Some(&view), at);
        let seen = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
            },
        };
        let beside = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + pass.step as usize };
        device.CreateShaderResourceView(depth, Some(&seen), beside);
        l.SetDescriptorHeaps(&[Some((*heap).clone())]);
        l.SetComputeRootSignature(&pass.root);
        l.SetPipelineState(&pass.pso);
        l.SetComputeRoot32BitConstants(0, 10, constants.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu.ptr + u64::from(slot * pass.step),
            },
        );
        l.Dispatch(width.div_ceil(8), height.div_ceil(8), 1);
    }
    uav_barrier(l);
    true
}

fn record(list: &HostList, light: This, depth: Option<This>, held: f32) -> bool {
    let (Some(level), Some(host)) = (level(), host()) else {
        return false;
    };
    let Some(_light_hold) = crate::resource::hold_resource(light) else {
        return false;
    };
    let _depth_hold = depth.and_then(crate::resource::hold_resource);
    let Some(light) = crate::resource::host_resource(light) else {
        return false;
    };
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    let Some(pass) = PASS
        .get_or_init(|| {
            make(&host.device)
                .inspect_err(|e| tracing::warn!(error = %e, "no ambient light"))
                .ok()
        })
        .as_ref()
    else {
        return false;
    };
    // SAFETY: a live resource.
    let d = unsafe { light.GetDesc() };
    static ONCE: std::sync::Once = std::sync::Once::new();
    if d.Format != DXGI_FORMAT_R32_UINT {
        ONCE.call_once(|| tracing::warn!(format = d.Format.0, "no ambient light: another format"));
        return false;
    }
    ONCE.call_once(|| {
        tracing::info!(level, width = d.Width, height = d.Height, "ambient light");
    });
    let n = pass.passes.fetch_add(1, Ordering::Relaxed);
    if n % 512 == 511 {
        tracing::info!(passes = n + 1, held, width = d.Width, height = d.Height, "ambient passes so far");
    }
    // The depth the resolve just read, in the state it read it in; of the
    // light's size, or the shading is left out.
    let depth = _depth_hold
        .as_ref()
        .map(|h| h.ptr())
        .and_then(crate::resource::host_resource)
        .filter(|t| {
        // SAFETY: a live resource.
        let t = unsafe { t.GetDesc() };
        t.Format == DXGI_FORMAT_R32G8X24_TYPELESS && (t.Width, t.Height) == (d.Width, d.Height)
    });
    let [r, g, b] = tint();
    let level = live_level().unwrap_or(level);
    let [strength, radius, near, tan_y] = shade();
    let strength = if depth.is_some() { strength } else { 0.0 };
    let floor = *LEAST.lock().unwrap_or_else(|e| e.into_inner());
    let constants = [level, r, g, b, strength, radius, near, tan_y, held, floor];
    record_resources(pass, &host.device, list, light, depth, constants, d.Width as u32, d.Height)
}

#[cfg(test)]
mod tests {
    use super::parse_level;

    #[test]
    fn ambient_defaults_off_and_parses_explicit_levels() {
        assert_eq!(parse_level(None), None);
        assert_eq!(parse_level(Some("")), None);
        assert_eq!(parse_level(Some("   ")), None);
        assert_eq!(parse_level(Some("off")), None);
        assert_eq!(parse_level(Some("OFF")), None);
        assert_eq!(parse_level(Some("0")), None);
        assert_eq!(parse_level(Some("0.0")), None);
        assert_eq!(parse_level(Some("-0.5")), None);
        assert_eq!(parse_level(Some("NaN")), None);
        assert_eq!(parse_level(Some("on")), Some(super::DEFAULT));
        assert_eq!(parse_level(Some("1")), Some(1.0));
        assert_eq!(parse_level(Some("0.6")), Some(0.6));
    }

    /// The pass compiles via DXC and the host takes its root signature and PSO.
    #[test]
    fn ambient_pass_builds() {
        let Some(host) = crate::host::host() else {
            return;
        };
        crate::host::verify_test_adapter(&host, "ambient_pass_builds");
        super::make(&host.device).expect("the ambient pass");
    }

    /// Recording past a chunk boundary within one live list forces a new
    /// shader-visible heap chunk rather than overwriting in-flight pairs,
    /// and dropping the completed list allows retired chunks to be recycled.
    #[test]
    fn ambient_executes_and_isolates_descriptors_across_chunk_wrap() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        let Some(host) = crate::host::host() else {
            return;
        };
        crate::host::verify_test_adapter(
            &host,
            "ambient_executes_and_isolates_descriptors_across_chunk_wrap",
        );
        let pass = super::make(&host.device).expect("the ambient pass");
        let n = super::CHUNK_PAIRS as usize + 16;
        let tex_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut textures = Vec::with_capacity(n);
        for _ in 0..n {
            let mut tex: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local 1x1 R32_UINT UAV texture creation.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &tex_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &tex_desc,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        None,
                        &mut tex,
                    )
                    .expect("ambient test texture");
            }
            textures.push(tex.expect("created texture"));
        }
        let pitch = 512u64;
        let (readback, data) = host
            .shared_buffer(n as u64 * pitch)
            .expect("ambient readback buffer");
        let transition_tex = |resource: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(unsafe {
                        std::mem::transmute_copy(resource)
                    }),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        };
        let decode_r = |packed: u32| -> f32 {
            let mant = (packed & 511) as f32;
            let exp = (packed >> 27) as i32;
            mant * 2f32.powi(exp - 24)
        };
        let run_batch = |list: &crate::host::HostList, base: usize, expect_chunks: u32| {
            for (i, tex) in textures.iter().enumerate() {
                let level = (base + i + 1) as f32;
                let constants = [level, 1.0, 1.0, 1.0, 0.0, 0.6, 0.1, 0.45, 0.0, 0.0];
                assert!(super::record_resources(&pass, &host.device, list, tex, None, constants, 1, 1));
            }
            assert_eq!(pass.chunks_made(), expect_chunks);
            let barriers: Vec<_> = textures
                .iter()
                .map(|t| transition_tex(t, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE))
                .collect();
            // SAFETY: open list, all test textures are in UNORDERED_ACCESS state.
            unsafe {
                list.list.ResourceBarrier(&barriers);
                for (i, tex) in textures.iter().enumerate() {
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: i as u64 * pitch,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: DXGI_FORMAT_R32_UINT,
                                    Width: 1,
                                    Height: 1,
                                    Depth: 1,
                                    RowPitch: 256,
                                },
                            },
                        },
                    };
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(Some(tex.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                }
            }
            list.close();
            host.execute(&[list]);
            // SAFETY: `host.execute` waited for fence completion before returning.
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            for i in 0..n {
                // SAFETY: `data` covers `n * pitch` bytes of `readback`.
                let packed = unsafe { data.add(i * pitch as usize).cast::<u32>().read_volatile() };
                let got = decode_r(packed);
                let want = (base + i + 1) as f32;
                assert!(
                    (got - want).abs() < 1e-3,
                    "dispatch {i} expected ambient level {want}, got {got} (raw {packed:#x})"
                );
            }
        };

        let reset_uav = |list: &crate::host::HostList| {
            let to_uav: Vec<_> = textures
                .iter()
                .map(|t| {
                    transition_tex(
                        t,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )
                })
                .collect();
            // SAFETY: open list, all test textures are in COPY_SOURCE state.
            unsafe { list.list.ResourceBarrier(&to_uav) };
        };

        let list1 = host.new_list().expect("first host list");
        run_batch(&list1, 0, 2);

        // Keep `list1` alive so its lease blocks chunk 0 reuse: `list2` wraps
        // chunk 1 and must allocate chunk 2 rather than overwriting chunk 0.
        // Keep `level <= 512` (exact integer precision of R9G9B9E5_SHAREDEXP).
        let list2 = host.new_list().expect("second host list");
        reset_uav(&list2);
        run_batch(&list2, 50, 3);
        drop(list1);
        drop(list2);

        // Once all leases on retired chunks drop, two more full wraps recycle
        // chunks 0 and 1 in turn without growing `chunks_made` past 3.
        let list3 = host.new_list().expect("third host list");
        reset_uav(&list3);
        run_batch(&list3, 100, 3);
        drop(list3);

        let list4 = host.new_list().expect("fourth host list");
        reset_uav(&list4);
        run_batch(&list4, 150, 3);
        drop(list4);
        drop(readback);
    }
}
