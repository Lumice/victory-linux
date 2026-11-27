//! A stand-in for the indirect light the title traces rays for.
//!
//! With the ray-tracing structure builder off (`crate::pipeline::builder_runs`)
//! the title's rays find nothing. Its program that resolves the diffuse light
//! of its screen probes (`CS_ScreenProbes_TemporalResolve_*`) then leaves the
//! sky's light outdoors, nothing indoors (walls are black where no lamp or
//! sun reaches) and, in blocks of the picture's tiles, what the probes'
//! memory held. Right after that program the light is raised to an estimate
//! and bounded by a multiple of it.
//!
//! That a stand-in can be put there, and in which of the program's images,
//! is beloooo's find (VIctory-Belobug-AMD, 06031237, 4f45ab88, cd9f78ce,
//! GPL-3.0-or-later), which puts a constant there, shaded in creases from the
//! scene's depth. The estimate here is worked out from the frame instead, so
//! it follows the hour, the room and its lamps by itself: the light the
//! visible surfaces send out (the title keeps it for its own screen traces:
//! `CS_CacheScreenSpaceRadiance`, the frame before) is averaged in 64x36
//! cells, and every point gets the mean of the cells weighted by the share of
//! its surroundings they cover, as a directional value (first-order harmonics
//! at 160x90 points, taken between them by depth).
//!
//! What it assumes: what is not on screen sends out what is (with a slow
//! mean of the last seconds, so that turning into a dark corner is not black
//! at once). No occlusion but the creases'.
//!
//! `VICTORY_AMBIENT`:
//! - unset or `0`/`off`: the title's own output.
//! - a number: that share of the estimate (1: all of it).
//! - `constant:<level>`: the constant, as beloooo's fork has it.
//!
//! `VICTORY_AMBIENT_SHADE=<strength>,<radius in metres>` sets the creases.
//! `VICTORY_AMBIENT_ONCE=1`: one bounce of the title's own light, without the
//! stand-in's light coming back to it ([`once`]).
//! `VICTORY_AMBIENT_SCRUB_VIOLET=1`: drop magenta/violet leftover probe memory
//! before `raise` (`victory-nvidia 826ba150`).
//! `VICTORY_AMBIENT_CLEAN=1`: per-channel `clear_air` NaN/Inf scrub, smooth
//! crease-AO distance fade, NaN/zero-div guards, `most <= 1.0` exact probe
//! replacement, and per-channel probe cap (`Victory-NV-Lite f84e6bb2`).
//! `VICTORY_AMBIENT_SHOULDER=<luma>`: soft luminance shoulder in `keep`
//! (`c / (1 + luma / shoulder)`, e.g. `4.0`, from `Victory-NV-Lite f84e6bb2`).
//! `VICTORY_AMBIENT_TRUE_DEPTH=1`: exclude stencil-plane views when picking
//! `Role::Resolve`'s depth SRV (`Victory-NV-Lite f84e6bb2` + `victory-nvidia`
//! `d226814d`/`bda6e597` + `vi-br-port 783b2e11`).
//!
//! The air of a room is lit by the same probes: without rays they hold the
//! sky's light indoors too, a brown veil at sunset. `VICTORY_AMBIENT_AIR`
//! bounds what the air scatters by a multiple of the light around.
//!
//! Ported from Phase 12 (commit 39d88e37) with victory-nvidia's depth-SRV fix
//! (commit c05b44b3: bind depth only for `Role::Resolve` with matching
//! descriptor type and dimensions).

use std::sync::OnceLock;
#[cfg(windows)]
use std::sync::Mutex;

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::core::s;

#[cfg(windows)]
use crate::host::{HostList, host};

/// Programs of the title the stand-in follows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Role {
    /// Resolves the diffuse light.
    Resolve,
    /// Keeps the light visible surfaces send out.
    Radiance,
    /// Adds the lamps' light to what the air scatters (the last program
    /// that writes that volume before it is summed up along the view).
    Air,
}

/// The program's part in this, by its name in the container.
pub(crate) fn role(container: &[u8]) -> Option<Role> {
    let has = |name: &[u8]| container.windows(name.len()).any(|w| w == name);
    if has(b"CS_ScreenProbes_TemporalResolve") {
        Some(Role::Resolve)
    } else if has(b"CS_CacheScreenSpaceRadiance") {
        Some(Role::Radiance)
    } else if has(b"CS_AccumulateLocalLightInscatteringVolume") {
        Some(Role::Air)
    } else {
        None
    }
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
/// In `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` (`34fb51b8a0312e82`),
/// `(0, 464)` names the stencil plane while the real depth SRV sits at `(0, 688)`.
pub(crate) const TRUE_DEPTH: (u8, u32) = (0, 688);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    Estimate(f32),
    Constant(f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    match set.strip_prefix("constant:") {
        Some(level) => number(level).map_or(Set::Off, Set::Constant),
        None => number(set).map_or(Set::Off, Set::Estimate),
    }
}

fn parse_positive(set: &str, default: f32) -> f32 {
    set.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

fn parse_shade(set: &str) -> [f32; 2] {
    let mut shade = [1.0, 0.6];
    for (to, v) in shade.iter_mut().zip(set.split(',')) {
        if let Ok(v) = v.trim().parse() {
            *to = v;
        }
    }
    shade
}

fn set() -> Set {
    static SET: OnceLock<Set> = OnceLock::new();
    *SET.get_or_init(|| parse(&std::env::var("VICTORY_AMBIENT").unwrap_or_default()))
}

/// Whether the stand-in is on: set, and the title's rays find nothing.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    set() != Set::Off && !crate::pipeline::builder_runs()
}

/// `VICTORY_AMBIENT_ONCE=1`: the estimate is one bounce of the light the
/// title's own lighting put there, not of the stand-in's too
/// (`victory-nvidia 8cf0a752`).
///
/// The light the visible surfaces send out (the estimate's source) is that of
/// the frame before, which the stand-in had raised: its own light comes back
/// to it, reflected. With a share `level` of what surfaces send out, and
/// surfaces sending out a share `a` of the light they get (`e` their own),
/// the light settles at `level * e / (1 - level * a)` instead of
/// `level * (a * l + e)`. With this switch the raise notes, at the 25 places
/// of each cell that the next keep reads, which share of the light there is
/// the title's own; the keep counts each place's light by that share.
fn once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_ONCE").is_some_and(|v| v == "1"))
}

/// `VICTORY_AMBIENT_SCRUB_VIOLET=1`: drop magenta/violet stale probe garbage
/// before `raise` (`victory-nvidia 826ba150`, PR #29).
fn scrub_violet() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_SCRUB_VIOLET").is_some_and(|v| v == "1"))
}

/// Pure model of the violet/magenta stale-probe garbage filter in `raise`
/// (`victory-nvidia 826ba150`). Sky light keeps green > 0.4 * blue and sunsets
/// keep blue low, so neither is dropped.
fn is_violet_probe_garbage([r, g, b]: [f32; 3]) -> bool {
    let magenta = g < 0.5 * r.min(b) && r.max(b) > 0.02;
    let blue_violet = b > 2.5 * g && b > r && b > 0.02;
    magenta || blue_violet
}

/// `VICTORY_AMBIENT_CLEAN=1`: enables per-channel `clear_air` NaN/Inf clamping,
/// smooth AO fade, zero-div/NaN guards, `most <= 1.0` clean probe replacement,
/// and per-channel probe clamping (`Victory-NV-Lite f84e6bb2`).
fn clean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_CLEAN").is_some_and(|v| v == "1"))
}

/// `VICTORY_AMBIENT_SHOULDER=<luma>`: soft luminance shoulder in `keep`
/// (`c / (1 + luma / shoulder)`, e.g. `4.0`, from `Victory-NV-Lite f84e6bb2`).
/// Unset or `0`: classic hard cap `c / max(1, luma / 20)`.
fn shoulder() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_positive(&std::env::var("VICTORY_AMBIENT_SHOULDER").unwrap_or_default(), 0.0))
}

/// `VICTORY_AMBIENT_TRUE_DEPTH=1`: exclude stencil-plane SRVs when binding
/// depth for `Role::Resolve` (`Victory-NV-Lite f84e6bb2`, `victory-nvidia`
/// `d226814d`/`bda6e597`, `vi-br-port 783b2e11`).
pub(crate) fn true_depth() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_AMBIENT_TRUE_DEPTH").is_some_and(|v| v == "1"))
}

/// Whether a 10-dword `D3D12_SHADER_RESOURCE_VIEW_DESC` names a depth-stencil
/// texture's stencil plane: `X32_TYPELESS_G8X24_UINT` (22),
/// `X24_TYPELESS_G8_UINT` (47, console 120), or a 2D view (`d[1] == 4`) with
/// `Texture2D.PlaneSlice == 1` (`d[6] == 1`; `d[5]` is `MipLevels`, fixed in
/// `victory-nvidia bda6e597`).
pub(crate) fn is_stencil_srv_desc(d: &[u32; 10]) -> bool {
    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
}

const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

fn luma([r, g, b]: [f32; 3]) -> f32 {
    r * LUMA[0] + g * LUMA[1] + b * LUMA[2]
}

/// Pure model of `keep`'s luminance compression: soft shoulder when
/// `shoulder > 0`, else linear clamp above `lamps`.
fn compress_radiance([r, g, b]: [f32; 3], shoulder_luma: f32, lamps: f32) -> [f32; 3] {
    let r = if r.is_finite() { r.max(0.0) } else { 0.0 };
    let g = if g.is_finite() { g.max(0.0) } else { 0.0 };
    let b = if b.is_finite() { b.max(0.0) } else { 0.0 };
    let l = luma([r, g, b]);
    let div = if shoulder_luma > 0.0 {
        1.0 + l / shoulder_luma
    } else {
        (l / lamps).max(1.0)
    };
    [r / div, g / div, b / div]
}

/// Pure model of `f84e6bb2`'s per-channel `clear_air` NaN/Inf scrub + cap.
/// Returns `(output_rgb, should_write)`.
fn clean_air_voxel(raw: [f32; 3], cap: f32) -> ([f32; 3], bool) {
    let cap = if cap.is_finite() && cap >= 0.0 { cap } else { 0.0 };
    let bad = raw.iter().any(|v| !v.is_finite());
    let c = [
        if raw[0].is_nan() { 0.0 } else { raw[0].clamp(0.0, 65024.0) },
        if raw[1].is_nan() { 0.0 } else { raw[1].clamp(0.0, 65024.0) },
        if raw[2].is_nan() { 0.0 } else { raw[2].clamp(0.0, 65024.0) },
    ];
    let has = luma(c);
    if has > cap && has > 0.0 {
        let s = cap / has;
        ([c[0] * s, c[1] * s, c[2] * s], true)
    } else if bad {
        (c, true)
    } else {
        (raw, false)
    }
}

/// Pure model of `raise`'s `most` cap (`clean=true` matches `f84e6bb2`: exact
/// replacement at `most <= 1.0` and per-channel `min(was, found * most)` above).
fn apply_most_cap(was: [f32; 3], found: [f32; 3], most: f32, clean_mode: bool) -> [f32; 3] {
    if clean_mode && most <= 1.0 {
        return found;
    }
    let top = (luma(found) * most).max(1e-6);
    let has = luma(was);
    let scale = (top / has.max(1e-6)).min(1.0);
    let mut capped = [was[0] * scale, was[1] * scale, was[2] * scale];
    if clean_mode {
        for i in 0..3 {
            capped[i] = capped[i].min(found[i] * most);
        }
    }
    [capped[0].max(found[0]), capped[1].max(found[1]), capped[2].max(found[2])]
}

/// The most the air scatters, as a multiple of the light around
/// (`VICTORY_AMBIENT_AIR=<multiple>`; unset or 0: what the title has).
fn air() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_positive(&std::env::var("VICTORY_AMBIENT_AIR").unwrap_or_default(), 0.0))
}

/// How many times the estimate the title's own result may keep
/// (`VICTORY_AMBIENT_MOST=<multiple>`, 4 when unset). Without rays the
/// probes hold the sky's light indoors too; at 4 times the estimate a room
/// looked towards a window or the sky goes very bright.
fn most() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_positive(&std::env::var("VICTORY_AMBIENT_MOST").unwrap_or_default(), 4.0))
}

/// Strength and radius of the creases' shade.
fn shade() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| parse_shade(&std::env::var("VICTORY_AMBIENT_SHADE").unwrap_or_default()))
}

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=15, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2)"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    float scrub_violet; float clean; float shoulder;
};
Texture2D<float> depth : register(t0);
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, from SHARES on the share of the title's own
// light at each of the 25 places of a cell the keep reads (x; y: written).
#define SHARES (2 * CELLS + 1)
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = min(near / max(d, 1e-7), 1000.0);
    float2 ndc = (float2(p) + 0.5) / size * 2.0 - 1.0;
    return float3(ndc.x * tan_y * size.x / size.y * z, -ndc.y * tan_y * z, z);
}

#ifdef KEEP
RWTexture2D<float3> radiance : register(u0);
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void keep(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    radiance.GetDimensions(w, h);
    float3 sum = 0;
    for (uint y = 0; y < 5; y++) for (uint x = 0; x < 5; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / 5.0) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        float c_luma = dot(c, LUMA);
        if (shoulder > 0.0) {
            c /= (1.0 + c_luma / shoulder);
        } else {
            c /= max(1.0, c_luma / 20.0);
        }
        // Not the stand-in's own light, reflected (`once`).
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + y * 5 + x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    cells[at.y * CX + at.x] = float4(sum / 25.0, 1.0);
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
}
#endif

#ifdef PLACE
[RootSignature(RS)]
[numthreads(8, 4, 1)]
void place(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(CX, CY)), size);
    cells[CELLS + 1 + at.y * CX + at.x] = float4(p, p.z * p.z);
}
#endif

#ifdef GATHER
[RootSignature(RS)]
[numthreads(8, 2, 1)]
void gather(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    float3 p = seen(int2((float2(at.xy) + 0.5) * size / float2(PX, PY)), size);
    float r2 = 0.25 + 0.0025 * p.z * p.z;
    float whole = 0;
    float3 toward = 0, light = 0, red = 0, green = 0, blue = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 c = cells[CELLS + 1 + i];
        float3 L = cells[i].rgb;
        float3 d = c.xyz - p;
        float dd = dot(d, d);
        float w = c.w / (dd + r2);
        float3 dir = d / sqrt(dd + 0.25 * r2);
        whole += w;
        toward += w * dir;
        light += w * L;
        red += w * L.r * dir;
        green += w * L.g * dir;
        blue += w * L.b * dir;
    }
    whole = max(whole, 1e-6);
    light /= whole;
    toward /= whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red / whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green / whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue / whole - light.b * toward, light.b);
}
#endif

#ifdef AIR
RWTexture3D<float3> scattered : register(u0);
// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
[RootSignature(RS)]
[numthreads(8, 8, 2)]
void clear_air(uint3 at : SV_DispatchThreadID) {
    uint w, h, d;
    scattered.GetDimensions(w, h, d);
    if (at.x >= w || at.y >= h || at.z >= d) return;
    uint2 q = min(uint2((float2(at.xy) + 0.5) / float2(w, h) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float far = float(at.z) / float(d);
    float cap = air * lerp(dot(cells[CELLS].rgb, LUMA), dot(seen_there, LUMA), far);
    if (clean > 0.0) {
        if (isnan(cap) || isinf(cap) || cap < 0.0) cap = 0.0;
        float3 raw = scattered[at];
        bool bad = any(isnan(raw)) || any(isinf(raw));
        // Clamp non-finite texels per channel before computing luminance so
        // +Inf * (cap / +Inf) never yields NaN inside the scattering volume
        // (`Victory-NV-Lite f84e6bb2`).
        float3 c = float3(
            isnan(raw.r) ? 0.0 : clamp(raw.r, 0.0, 65024.0),
            isnan(raw.g) ? 0.0 : clamp(raw.g, 0.0, 65024.0),
            isnan(raw.b) ? 0.0 : clamp(raw.b, 0.0, 65024.0)
        );
        float has = dot(c, LUMA);
        if (has > cap && has > 0.0) {
            scattered[at] = c * (cap / has);
        } else if (bad) {
            scattered[at] = c;
        }
        return;
    }
    float3 c = scattered[at];
    // A NaN or infinity in the air is summed along every view ray through
    // it: black or white patches floating in the room.
    if (any(isnan(c)) || any(isinf(c))) { scattered[at] = 0; return; }
    float has = dot(c, LUMA);
    if (has > cap) scattered[at] = c * (cap / has);
}
#endif

#ifdef RAISE
RWTexture2D<uint> light : register(u0);
float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void raise(uint3 at : SV_DispatchThreadID) {
    float2 size = float2(width, height);
    if (at.x >= width || at.y >= height) return;
    int2 p = int2(at.xy);
    float3 c = seen(p, size);
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    // How open it is (as in beloooo's cd9f78ce).
    float open = 1.0;
    float px = min(radius * size.y / (2.0 * tan_y * max(c.z, 1e-6)), 128.0);
    float noise = frac(52.9829189 * frac(dot(float2(p), float2(0.06711056, 0.00583715))));
    if (strength > 0.0 && px >= 1.5 && c.z < 400.0) {
        float sum = 0.0;
        const int N = 12;
        for (int i = 0; i < N; i++) {
            float a = i * 2.399963 + noise * 6.2831853;
            float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5) / N) * px);
            float3 v = seen(p + int2(round(o)), size) - c;
            float vv = dot(v, v);
            float over = dot(v, n) - 0.004 * c.z - 0.005;
            sum += max(over, 0.0) / sqrt(vv + 1e-6) * saturate(1.0 - vv / (radius * radius));
        }
        float fade = clean > 0.0
            ? smoothstep(1.5, 3.0, px) * (1.0 - smoothstep(350.0, 400.0, c.z))
            : 1.0;
        open = saturate(1.0 - strength * 2.0 * sum / N * fade);
    }
    float3 found;
    if (constant > 0.0) {
        found = float3(1.0, 0.98, 0.94) * constant * open;
        light[p] = pack(found);
        return;
    }
    // Between the four points around, those at its own depth first; which
    // four is dithered a little.
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5 + (noise - 0.5) * 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float w = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 1e-6));
        uint at0 = (q.y * PX + q.x) * 3;
        sr += w * points[at0];
        sg += w * points[at0 + 1];
        sb += w * points[at0 + 2];
        sum += w;
    }
    sum = max(sum, 1e-8);
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    found = all + 1.2 * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
    found = clamp(found, 0.2 * all, 2.5 * all);
    found = lerp(found, cells[CELLS].rgb, 0.2) * level * open;
    if (clean > 0.0) {
        found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    }
    float3 was = unpack(light[p]);
    if (scrub_violet > 0.0) {
        // Magenta/violet garbage the probes' memory held (green far under red and
        // blue): dropped (`victory-nvidia 826ba150`, from VIctory-Belobug-AMD).
        if (was.g < 0.5 * min(was.r, was.b) && max(was.r, was.b) > 0.02) was = 0.0;
        // And the bluer kind (blue over 2.5x green and over red): sky light keeps
        // green above 0.4x blue and sunsets keep blue low, so neither is touched.
        if (was.b > 2.5 * was.g && was.b > was.r && was.b > 0.02) was = 0.0;
    }
    float3 now;
    if (clean > 0.0 && most <= 1.0) {
        now = found;
    } else {
        // What the program left counts as far as it can be true: the sky's light
        // outdoors, not the blocks of other memory.
        float top = max(dot(found, LUMA) * most, 1e-6);
        float has = dot(was, LUMA);
        was *= min(1.0, top / max(has, 1e-6));
        if (clean > 0.0) {
            was = min(was, found * most);
        }
        now = max(was, found);
    }
    light[p] = pack(now);
    if (once > 0.0) {
        // At the places the next keep reads, the share of the light that is
        // the title's own.
        float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
        uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
        uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
        uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
        if (q.x == uint(p.x) && q.y == uint(p.y)) {
            float share = saturate(dot(was, LUMA) / max(dot(now, LUMA), 1e-6));
            cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(share, 1.0, 0.0, 0.0);
        }
    }
}
#endif
"#;

/// Bytes of the cells' buffer and of the points'.
#[cfg(windows)]
const CELLS: u64 = 64 * 36;
#[cfg(windows)]
const CELL_BYTES: u64 = (2 * CELLS + 1 + 25 * CELLS) * 16;
#[cfg(windows)]
const WORDS: usize = 15;
#[cfg(windows)]
const POINT_BYTES: u64 = 160 * 90 * 48;

#[cfg(windows)]
struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
}
// SAFETY: D3D12 objects are free-threaded.
#[cfg(windows)]
unsafe impl Send for Pass {}
// SAFETY: as above.
#[cfg(windows)]
unsafe impl Sync for Pass {}

#[cfg(windows)]
fn make(device: &ID3D12Device, buffer: impl Fn(u64) -> Option<ID3D12Resource>) -> windows::core::Result<Pass> {
    let mut root: Option<ID3D12RootSignature> = None;
    let mut pipeline = |part: &str, entry| -> windows::core::Result<ID3D12PipelineState> {
        let code = crate::host::compile(&format!("#define {part}\n{SOURCE}"), entry, s!("cs_5_1"))?;
        // SAFETY: the root signature is inside the shader; plain creations.
        unsafe {
            if root.is_none() {
                root = Some(device.CreateRootSignature(0, &code)?);
            }
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            device.CreateComputePipelineState(&desc)
        }
    };
    let keep = pipeline("KEEP", s!("keep"))?;
    let mean = pipeline("KEEP", s!("mean"))?;
    let place = pipeline("PLACE", s!("place"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        gather,
        raise,
        air,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
    })
}

#[cfg(windows)]
fn pass() -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        make(&host.device, |bytes| host.uav_buffer(bytes))
            .inspect_err(|e| tracing::warn!(error = %e, "no stand-in for the indirect light"))
            .ok()
    })
    .as_ref()
}

#[cfg(windows)]
fn uav_barrier(list: &ID3D12GraphicsCommandList) {
    let barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// Whether the light of a frame has been kept: the estimate has something
/// to begin with.
#[cfg(windows)]
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What the passes read and write, as views in the heap the list has set.
#[cfg(windows)]
pub(crate) struct Views {
    /// The image the title's program just wrote.
    pub(crate) image: D3D12_GPU_DESCRIPTOR_HANDLE,
    /// The scene's depth, for [`Role::Resolve`].
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
}

/// After the title's program of that role, in `list` with the program's view
/// heap set. Replaces the list's compute root signature and pipeline; false
/// if it recorded nothing.
#[cfg(windows)]
pub(crate) fn after(list: &HostList, role: Role, views: &Views) -> bool {
    use std::sync::atomic::Ordering;
    let Some(pass) = pass() else {
        return false;
    };
    let (level, constant) = match set() {
        Set::Off => return false,
        Set::Estimate(level) => (level, 0.0f32),
        Set::Constant(level) => (0.0, level),
    };
    if role != Role::Radiance && constant == 0.0 && !KEPT.load(Ordering::Relaxed) {
        return false;
    }
    if role == Role::Air && (constant > 0.0 || air() == 0.0) {
        return false;
    }
    static SAID: Mutex<u32> = Mutex::new(0);
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if *said < 4 {
            *said += 1;
            tracing::info!(?role, size = ?views.size, level, constant, "a stand-in for the indirect light");
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let floats = [level, constant, strength, radius, 0.1, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.size[0];
    words[7] = views.size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = most().to_bits();
    words[10] = air().to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = if scrub_violet() { 1.0f32 } else { 0.0 }.to_bits();
    words[13] = if clean() { 1.0f32 } else { 0.0 }.to_bits();
    words[14] = shoulder().to_bits();
    let l = &list.list;
    // End any open per-pipeline card-meter span before replacing the PSO so
    // ambient passes are timed only under `Kind::Ambient`, not charged to the
    // title's preceding compute shader.
    list.end_pipeline_meter();
    let timed = crate::cardmeter::begin(l, crate::cardmeter::Kind::Ambient(role));
    // SAFETY: an open list with the heap of the views set; the title's
    // program has just used both views, so their textures are in the states
    // these views need; buffers the list keeps.
    unsafe {
        uav_barrier(l);
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, WORDS as u32, words.as_ptr().cast(), 0);
        if let Some(depth) = views.depth {
            l.SetComputeRootDescriptorTable(1, depth);
        }
        l.SetComputeRootDescriptorTable(2, views.image);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        let run = |pso: &ID3D12PipelineState, x, y, z| {
            l.SetPipelineState(pso);
            l.Dispatch(x, y, z);
            uav_barrier(l);
        };
        match role {
            Role::Radiance => {
                run(&pass.keep, 8, 9, 1);
                run(&pass.mean, 1, 1, 1);
                KEPT.store(true, Ordering::Relaxed);
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Resolve => {
                if constant == 0.0 {
                    run(&pass.place, 8, 9, 1);
                    run(&pass.gather, 20, 45, 1);
                }
                run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    list.end_meter_deferred(timed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8));
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_positive("", 4.0), 4.0);
        assert_eq!(parse_positive("0", 4.0), 4.0);
        assert_eq!(parse_positive("2", 4.0), 2.0);
        assert_eq!(parse_positive("1.5", 0.0), 1.5);
        assert_eq!(parse_shade(""), [1.0, 0.6]);
        assert_eq!(parse_shade("0.5, 0.8"), [0.5, 0.8]);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    /// The keep and raise as they act on the light, frame after frame, for
    /// surfaces that send out `a` of the light they get and the title's own
    /// light `title` on each (`VICTORY_AMBIENT_ONCE`'s model): the light it
    /// settles at on each surface.
    fn settle(level: f32, a: f32, title: &[f32], once: bool) -> Vec<f32> {
        let mut light = title.to_vec();
        let mut share = vec![1.0f32; title.len()];
        for _ in 0..500 {
            let sent: f32 = light
                .iter()
                .zip(&share)
                .map(|(l, s)| a * l * if once { *s } else { 1.0 })
                .sum::<f32>()
                / title.len() as f32;
            for (i, t) in title.iter().enumerate() {
                light[i] = t.max(level * sent);
                share[i] = t / light[i].max(1e-6);
            }
        }
        light
    }

    #[test]
    fn once_is_one_bounce_of_the_titles_light() {
        for a in [0.6f32, 0.9] {
            let one_bounce = 0.8 * a * 1.0 / 2.0;
            let fed = settle(0.8, a, &[1.0, 0.0], false)[1];
            let once = settle(0.8, a, &[1.0, 0.0], true)[1];
            assert!(
                (fed - one_bounce / (1.0 - 0.8 * a / 2.0)).abs() < 1e-4,
                "a={a}: fed back {fed}"
            );
            assert!((once - one_bounce).abs() < 1e-4, "a={a}: once {once}");
            assert!(fed > 1.3 * once);
        }
        assert_eq!(settle(0.8, 0.6, &[1.0, 1.0], true), vec![1.0, 1.0]);
    }

    #[test]
    fn violet_probe_filter_drops_garbage_and_keeps_sky_and_sunset() {
        // Magenta probe garbage (green far below red and blue)
        assert!(is_violet_probe_garbage([0.8, 0.1, 0.9]));
        // Bluer violet leftover (blue > 2.5 * green and blue > red)
        assert!(is_violet_probe_garbage([0.2, 0.1, 0.5]));
        // Daytime sky light keeps green > 0.4 * blue
        assert!(!is_violet_probe_garbage([0.35, 0.55, 0.95]));
        // Warm sunset keeps blue low
        assert!(!is_violet_probe_garbage([0.9, 0.45, 0.15]));
        // Neutral white/gray
        assert!(!is_violet_probe_garbage([0.5, 0.5, 0.5]));
        // Tiny sub-threshold noise is left alone
        assert!(!is_violet_probe_garbage([0.015, 0.001, 0.019]));
    }

    #[test]
    fn stencil_srv_desc_uses_plane_word_6_not_mip_levels_word_5() {
        // X32_TYPELESS_G8X24_UINT (22), X24_TYPELESS_G8_UINT (47), console 120 -> 47
        for fmt in [22u32, 47, 120] {
            let mut d = [0u32; 10];
            d[0] = fmt;
            assert!(is_stencil_srv_desc(&d), "fmt={fmt} must be stencil");
        }
        // Normal 1-mip 2D depth SRV: d[1]=TEXTURE2D(4), d[5]=MipLevels(1), d[6]=PlaneSlice(0)
        let mut depth_1mip = [0u32; 10];
        depth_1mip[0] = 41; // R32_FLOAT
        depth_1mip[1] = 4;
        depth_1mip[5] = 1;
        depth_1mip[6] = 0;
        assert!(!is_stencil_srv_desc(&depth_1mip));
        // 2D view of stencil plane 1: d[6]=PlaneSlice(1)
        let mut plane1 = depth_1mip;
        plane1[6] = 1;
        assert!(is_stencil_srv_desc(&plane1));
    }

    #[cfg(windows)]
    #[test]
    fn d3d12_srv_desc_plane_slice_is_word_6() {
        let mut words = [0u32; 10];
        words[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        words[5] = 7; // MipLevels
        words[6] = 1; // PlaneSlice
        // SAFETY: 40 bytes in the host's D3D12_SHADER_RESOURCE_VIEW_DESC layout.
        let desc = unsafe {
            std::ptr::from_ref(&words)
                .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
                .read_unaligned()
        };
        // SAFETY: Texture2D union arm matches ViewDimension == 4.
        unsafe {
            assert_eq!(desc.Anonymous.Texture2D.MipLevels, 7);
            assert_eq!(desc.Anonymous.Texture2D.PlaneSlice, 1);
        }
    }

    #[test]
    fn clean_air_voxel_scrubs_nan_and_inf_per_channel() {
        // +Inf on one channel does not poison valid channels or produce NaN via Inf/Inf
        let (out, wrote) = clean_air_voxel([f32::INFINITY, 0.2, 0.1], 1.0);
        assert!(wrote);
        assert!(out.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((luma(out) - 1.0).abs() < 1e-4);

        // NaN channel becomes 0 while finite channels survive when under cap
        let (out, wrote) = clean_air_voxel([f32::NAN, 0.3, 0.2], 1.0);
        assert!(wrote);
        assert_eq!(out, [0.0, 0.3, 0.2]);

        // NaN cap degrades cleanly to 0 without producing NaN
        let (out, wrote) = clean_air_voxel([0.5, 0.5, 0.5], f32::NAN);
        assert!(wrote);
        assert_eq!(out, [0.0, 0.0, 0.0]);

        // Clean finite voxel under cap is untouched
        let (out, wrote) = clean_air_voxel([0.2, 0.3, 0.1], 1.0);
        assert!(!wrote);
        assert_eq!(out, [0.2, 0.3, 0.1]);
    }

    #[test]
    fn soft_shoulder_and_most_cap_behave_as_specified() {
        // Dark indoor bounce (~0.2 luma) keeps ~95% under shoulder=4.0
        let dark = compress_radiance([0.2, 0.2, 0.2], 4.0, 20.0);
        assert!((dark[0] / 0.2 - 1.0 / 1.05).abs() < 1e-4);
        // Blazing sunset (luma 40) rolls off below 4.0 instead of hard-clamping at 20.0
        let sun = compress_radiance([40.0, 40.0, 40.0], 4.0, 20.0);
        assert!(luma(sun) < 4.0);
        let hard = compress_radiance([40.0, 40.0, 40.0], 0.0, 20.0);
        assert!((luma(hard) - 20.0).abs() < 1e-4);

        // clean + most <= 1.0 replaces stale probe color cleanly with found
        let found = [0.2, 0.2, 0.2];
        let stale = [0.0, 0.0, 2.0]; // high blue, lower luma = 0.144
        assert_eq!(apply_most_cap(stale, found, 1.0, true), found);
        // clean + most > 1.0 also bounds each channel to found * most
        let capped = apply_most_cap(stale, found, 1.5, true);
        assert!(capped[2] <= found[2] * 1.5 + 1e-6);
    }

    /// The passes compile with the system's compiler and the host takes them.
    #[cfg(windows)]
    #[test]
    fn the_passes_build() {
        let Some(host) = crate::host::host() else {
            return;
        };
        make(&host.device, |bytes| host.uav_buffer(bytes)).expect("the passes");
    }
}
