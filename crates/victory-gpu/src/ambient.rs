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
//! - `estimate:<share>:<least>`: the estimate, never under `<least>`
//!   (`vi-br-port a071066b`).
//! - `constant:<level>[:<share>]`: the constant, optionally raised to `<share>`
//!   of the slow mean where brighter (`vi-br-port 031d6e7f`).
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
//! `VICTORY_AMBIENT_KEY=<mean>[:<most_gain>][:inside][:air][:geo][:room][:tint]`
//! (or shorthand `room[:...]`) lifts the floor in rooms darker than `<mean>`
//! using the scene stencil's indoor bit (`vi-br-port 7656395d..249c9b57`).
//! `VICTORY_AMBIENT_OUTSIDE=<share>[:<least>]`: with `constant:`, keeps the
//! constant inside rooms and uses the estimate outside (`vi-br-port 849a20b3`,
//! `2e863f96`).
//! `VICTORY_AMBIENT_DAY=<from>:<to>[:geo]`: by day (slow mean, or with `geo`
//! the slow log-average, from `<from>` to `<to>`) texels outside rooms go back
//! to the title's own light (`vi-br-port 61b25179`; see `parse_day`).
//! `VICTORY_AMBIENT_CELLS=full` averages every texel of each 64x36 cell in
//! `keep`; `VICTORY_AMBIENT_LAMPS=<luma>` sets the hard luminance clamp (20).
//! `VICTORY_AMBIENT_ROOM_HOLD=<decay>` (e.g. `0.1`, off by default): tracks a
//! temporally stable, room-keyed indoor RGB estimate with slow downward decay
//! (`follow * decay`) and smooth hue-preserving floor lift so turning toward a
//! dark wall never collapses the room to black or introduces floor banding.
//! `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>][,room]` (off by default): after
//! `CS_RayMiss_*` (and before `CS_ResolveScreenSpace`, preserving real SSR),
//! replaces glaring sky-cube reflection misses with the directional ambient /
//! room estimate (`victory-nvidia 2db59d48..9f6fb779`). With `,room`, replaces
//! misses indoors (keeping outdoor sky reflections);
//! `VICTORY_AMBIENT_SPECULAR_ALPHA=1` also includes the alpha reflection layer.
//! `VICTORY_AMBIENT_REFLECT=<cap>[,<floor>][,room]` (off by default): after
//! `CS_UpdateHistory` (`vi-br-port 561b6fe9`, `1209a642`), holds the denoised
//! reflection history to `[floor, cap]` times the room/ambient estimate so
//! residual sky glare and 16x16 denoiser fireflies cannot persist as chrome
//! blocks or glowing eyes.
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
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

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
    /// Gives reflection rays that missed SSR the sky cube's light
    /// (`CS_RayMiss_<8hex>_*`, excluding `_Volumetrics` and screen probes).
    Miss,
    /// Writes the denoised reflection history for the last time in a frame
    /// (`CS_UpdateHistory*`, `vi-br-port 561b6fe9`, `1209a642`).
    History,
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
    } else if is_miss(container) {
        Some(Role::Miss)
    } else if has(b"CS_UpdateHistory") {
        Some(Role::History)
    } else {
        None
    }
}

/// `CS_RayMiss_` followed by eight hex digits and `_` (`victory-nvidia 2db59d48`).
fn is_miss(container: &[u8]) -> bool {
    const NAME: &[u8] = b"CS_RayMiss_";
    container.windows(NAME.len() + 9).any(|w| {
        w.starts_with(NAME)
            && w[NAME.len()..NAME.len() + 8].iter().all(u8::is_ascii_hexdigit)
            && w[NAME.len() + 8] == b'_'
    })
}

/// Where the resolve writes the diffuse light (R9G9B9E5 as 32-bit integers)
/// and reads the scene's depth, and where the other writes the light of
/// visible surfaces: root parameter and place in its table, in dwords.
pub(crate) const LIGHT: (u8, u32) = (1, 176);
pub(crate) const DEPTH: (u8, u32) = (0, 464);
/// Stencil plane SRV in `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics`
/// (`34fb51b8a0312e82`): bit 3 of `.y` marks interior ("inside a room") pixels
/// (`vi-br-port 783b2e11`).
pub(crate) const STENCIL: (u8, u32) = (0, 464);
/// In `CS_ScreenProbes_TemporalResolve_ReflectiveCaustics` (`34fb51b8a0312e82`),
/// `(0, 464)` names the stencil plane while the real depth SRV sits at `(0, 688)`.
pub(crate) const TRUE_DEPTH: (u8, u32) = (0, 688);
pub(crate) const RADIANCE: (u8, u32) = (1, 16);
/// Where the light the air scatters is.
pub(crate) const AIR: (u8, u32) = (1, 32);
/// Where `CS_RayMiss` writes missed reflection radiance (half-res R11G11B10)
/// and reads full-res 32-bit scene depth (`victory-nvidia 2db59d48`).
pub(crate) const MISS_LIGHT: (u8, u32) = (1, 104);
pub(crate) const MISS_DEPTH: (u8, u32) = (0, 1000);
/// Half-res linear view-space depth in metres (`R32_FLOAT`) read by
/// `CS_RayMiss_de6b91a6` at `Srv(1, 96)` when `MISS_DEPTH` `(0, 1000)` is a
/// `1x1` dummy (Series S, scale 0.667, `ge-meeyao-ambient-walk-r1`). The title's
/// ISA: `@0398 image_load` from table 1 byte `0x180` (dword 96), then
/// `@04e8..@04f0` multiplies it straight into the per-pixel view ray (no
/// `near / d`), and `@08c4..@08ec` fades the result past `|pos| - 100` metres.
/// `CS_RayPrePass_Opaque_SSR` (`7168dd781ca7efb9`) makes such a value as
/// `c0 / (c1 + 1 - d)` (`@08b0..@08f0`) and stores it at `@2fac`.
pub(crate) const MISS_HALF_DEPTH: (u8, u32) = (1, 96);
/// `CS_RayMiss`'s first root constant: surface layer (0 opaque, 1 alpha, 2 water).
pub(crate) const MISS_OPAQUE: u32 = 0;
pub(crate) const MISS_ALPHA: u32 = 1;

/// Encoding of the depth texture bound at `t0` for [`after`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DepthEncoding {
    /// Hardware reverse-Z depth (`d` in `(0, 1]`, `0` = sky):
    /// `z = min(near / max(d, 1e-7), 1000)`.
    ReverseZ,
    /// Linear view-space depth in metres, as stored in `CS_RayMiss`'s half-res
    /// `Srv(1, 96)` (`R32_FLOAT`). The sign convention is not visible in the
    /// title's code (it only scales a view ray by it), so `|d|` is used:
    /// `|d| <= 1e-6`, `>= 1000`, NaN or Inf counts as sky.
    LinearMeters,
}

/// Texture descriptor summary for selecting `Role::Miss`'s depth SRV.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct MissDepthCandidate {
    pub(crate) slot: u8,
    pub(crate) offset_dwords: u32,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) format: u32,
    pub(crate) is_tex2d: bool,
    pub(crate) is_stencil: bool,
}

/// DXGI 32-bit depth/float formats accepted for `Role::Miss` depth matching:
/// `R32G8X24_TYPELESS` (19), `D32_FLOAT_S8X24_UINT` (20), `R32_TYPELESS` (39),
/// `D32_FLOAT` (40), `R32_FLOAT` (41).
pub(crate) fn is_miss_depth_format(format: u32) -> bool {
    matches!(format, 19 | 20 | 39 | 40 | 41)
}

fn is_miss_hw_depth_format(format: u32) -> bool {
    matches!(format, 19 | 20 | 39 | 40)
}

fn is_miss_2x_size(width: u64, height: u32, (w, h): (u64, u32)) -> bool {
    width.abs_diff(w * 2) <= 1 && u64::from(height).abs_diff(u64::from(h) * 2) <= 1
}

fn is_miss_1x_size(width: u64, height: u32, (w, h): (u64, u32)) -> bool {
    width.abs_diff(w) <= 1 && u64::from(height).abs_diff(u64::from(h)) <= 1
}

/// Selects the best non-stencil depth SRV for `Role::Miss` given the half-res
/// miss UAV dimensions `(w, h)`.
///
/// Prefers full-res (`2x`) hardware reverse-Z depth (`MISS_DEPTH` `(0, 1000)`
/// first, then any `2x` depth SRV) and falls back to half-res (`1x`) depth
/// (`MISS_HALF_DEPTH` `(1, 96)` first, then any `1x` depth SRV). Half-res
/// `R32_FLOAT` (`41`) uses [`DepthEncoding::LinearMeters`] (see
/// [`MISS_HALF_DEPTH`]), whereas `2x` and hardware-depth formats use
/// [`DepthEncoding::ReverseZ`] as before.
pub(crate) fn select_miss_depth(
    candidates: &[MissDepthCandidate],
    half: (u64, u32),
) -> Option<(usize, DepthEncoding)> {
    let valid = |c: &MissDepthCandidate| c.is_tex2d && !c.is_stencil && is_miss_depth_format(c.format);
    let find = |pred: &dyn Fn(&MissDepthCandidate) -> bool| {
        candidates.iter().position(|c| valid(c) && pred(c))
    };
    if let Some(i) = find(&|c| (c.slot, c.offset_dwords) == MISS_DEPTH && is_miss_2x_size(c.width, c.height, half)) {
        return Some((i, DepthEncoding::ReverseZ));
    }
    if let Some(i) = find(&|c| is_miss_hw_depth_format(c.format) && is_miss_2x_size(c.width, c.height, half)) {
        return Some((i, DepthEncoding::ReverseZ));
    }
    if let Some(i) = find(&|c| is_miss_2x_size(c.width, c.height, half)) {
        return Some((i, DepthEncoding::ReverseZ));
    }
    if let Some(i) = find(&|c| {
        (c.slot, c.offset_dwords) == MISS_HALF_DEPTH && is_miss_1x_size(c.width, c.height, half)
    }) {
        let enc = if candidates[i].format == 41 {
            DepthEncoding::LinearMeters
        } else {
            DepthEncoding::ReverseZ
        };
        return Some((i, enc));
    }
    if let Some(i) = find(&|c| is_miss_1x_size(c.width, c.height, half)) {
        let enc = if candidates[i].format == 41 {
            DepthEncoding::LinearMeters
        } else {
            DepthEncoding::ReverseZ
        };
        return Some((i, enc));
    }
    None
}

/// Pure model of HLSL `seen()`'s depth-to-metres conversion (sky = `1000.0`,
/// skipped by `c.z >= 999.0` in `reflect_light`).
#[cfg(test)]
fn decode_depth_z(d: f32, near: f32, encoding: DepthEncoding) -> f32 {
    match encoding {
        DepthEncoding::ReverseZ => (near / d.max(1e-7)).min(1000.0),
        DepthEncoding::LinearMeters => {
            if !d.is_finite() || d.abs() <= 1e-6 {
                1000.0
            } else {
                d.abs().min(1000.0)
            }
        }
    }
}
/// Where `CS_UpdateHistory` writes denoised reflections (R9G9B9E5 packed as
/// R32_UINT, `vi-br-port 561b6fe9`).
pub(crate) const REFLECTIONS: (u8, u32) = (1, 40);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Set {
    Off,
    /// The share of the estimate, and the least light it gives (0: none).
    Estimate(f32, f32),
    /// The level, and the share of the light around that takes its place where
    /// that is more (0: none).
    Constant(f32, f32),
}

fn parse(set: &str) -> Set {
    let set = set.trim();
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let pair = |rest: &str| {
        let (a, b) = rest.split_once(':').unwrap_or((rest, ""));
        (number(a), number(b).unwrap_or(0.0))
    };
    if let Some(rest) = set.strip_prefix("constant:") {
        let (level, share) = pair(rest);
        return level.map_or(Set::Off, |level| Set::Constant(level, share));
    }
    if let Some(rest) = set.strip_prefix("estimate:") {
        let (level, least) = pair(rest);
        return level.map_or(Set::Off, |level| Set::Estimate(level, least));
    }
    number(set).map_or(Set::Off, |level| Set::Estimate(level, 0.0))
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

/// Whether a stand-in is on (for diffuse light or reflections): set, and the
/// title's rays find nothing.
#[cfg(windows)]
pub(crate) fn on() -> bool {
    (set() != Set::Off || specular().is_some() || reflect_hold().is_some())
        && !crate::pipeline::builder_runs()
}

/// `VICTORY_AMBIENT_SPECULAR=<share>[,<sky>][,room]`: reflection misses take
/// `share` of the directional ambient/room estimate instead of the bright sky
/// cube; `sky` (`[0, 1]`, default `0`) blends in capped sky; `,room` restricts
/// replacement to indoor pixels so outdoor reflections keep the sky cube.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Specular {
    share: f32,
    sky: f32,
    room: bool,
}

fn parse_specular(set: &str) -> Option<Specular> {
    let mut room = false;
    let mut nums = [None::<f32>; 2];
    let mut idx = 0usize;
    for raw in set.split([',', ':']) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if t.eq_ignore_ascii_case("room") || t.eq_ignore_ascii_case("inside") {
            room = true;
            continue;
        }
        if idx < 2 {
            nums[idx] = t.parse::<f32>().ok().filter(|v| v.is_finite());
            idx += 1;
        }
    }
    let share = nums[0].filter(|v| *v > 0.0)?;
    let sky = nums[1].map_or(0.0, |v| v.clamp(0.0, 1.0));
    Some(Specular { share, sky, room })
}

fn specular() -> Option<Specular> {
    static SET: OnceLock<Option<Specular>> = OnceLock::new();
    *SET.get_or_init(|| parse_specular(&std::env::var("VICTORY_AMBIENT_SPECULAR").unwrap_or_default()))
}

/// `VICTORY_AMBIENT_SPECULAR_ALPHA=1`: also run the reflection stand-in on the
/// alpha layer (`victory-nvidia 9f6fb779`, off by default so boat wakes on
/// water do not get dark patches from reading underwater opaque depth).
pub(crate) fn specular_alpha() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AMBIENT_SPECULAR_ALPHA").is_ok_and(|v| v.trim() == "1"))
}

pub(crate) fn specular_on() -> bool {
    specular().is_some()
}

/// `VICTORY_AMBIENT_REFLECT=<cap>[,<floor>][,room]`: holds `CS_UpdateHistory`'s
/// denoised reflection history to at most `cap` (and optionally at least `floor`)
/// times the ambient/room estimate (`vi-br-port 561b6fe9`, `1209a642`).
/// Off by default.
#[derive(Clone, Copy, PartialEq, Debug)]
struct ReflectHold {
    cap: f32,
    floor: f32,
    room: bool,
}

fn parse_reflect_hold(set: &str) -> Option<ReflectHold> {
    let mut room = false;
    let mut nums = [None::<f32>; 2];
    let mut idx = 0usize;
    for raw in set.split([',', ':']) {
        let t = raw.trim();
        if t.is_empty() {
            continue;
        }
        if t.eq_ignore_ascii_case("room") || t.eq_ignore_ascii_case("inside") {
            room = true;
            continue;
        }
        if idx < 2 {
            nums[idx] = t.parse::<f32>().ok().filter(|v| v.is_finite());
            idx += 1;
        }
    }
    let cap = nums[0].filter(|v| *v > 0.0)?;
    let floor = nums[1].map_or(0.0, |v| v.max(0.0).min(cap));
    Some(ReflectHold { cap, floor, room })
}

fn reflect_hold() -> Option<ReflectHold> {
    static SET: OnceLock<Option<ReflectHold>> = OnceLock::new();
    *SET.get_or_init(|| parse_reflect_hold(&std::env::var("VICTORY_AMBIENT_REFLECT").unwrap_or_default()))
}

pub(crate) fn reflect_hold_on() -> bool {
    reflect_hold().is_some()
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
#[cfg(test)]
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

/// `VICTORY_AMBIENT_CELLS=full`: average every texel of each 64x36 cell in
/// `keep` instead of 5x5 samples (`vi-br-port a071066b`). Keeps thin ceiling
/// tubes from flickering as the camera turns.
fn full_cells() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_AMBIENT_CELLS").is_ok_and(|v| v.trim() == "full"))
}

/// `VICTORY_AMBIENT_LAMPS=<luminance>`: hard cap on per-texel radiance before
/// averaging (default `20.0`, `vi-br-port 3fa3c1a9`). Ignored when
/// `VICTORY_AMBIENT_SHOULDER` is set.
fn lamps() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_positive(&std::env::var("VICTORY_AMBIENT_LAMPS").unwrap_or_default(), 20.0))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct KeyWords {
    inside: bool,
    air: bool,
    geo: bool,
    room: bool,
    tint: bool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct KeyConfig {
    key: f32,
    most_gain: f32,
    words: KeyWords,
}

impl Default for KeyConfig {
    fn default() -> Self {
        Self { key: 0.0, most_gain: 1.0, words: KeyWords::default() }
    }
}

/// Parses `VICTORY_AMBIENT_KEY`:
/// - `<mean>[:<most_gain>][:inside][:air][:geo][:room][:tint]` (`vi-br-port`)
/// - or shorthand starting with a flag word like `room` / `room:air:geo`
///   (defaults `<mean> = 0.2`, `<most_gain> = 8.0`).
fn parse_key(set: &str) -> KeyConfig {
    let set = set.trim();
    if set.is_empty() || set == "0" || set == "off" {
        return KeyConfig::default();
    }
    let tokens: Vec<&str> = set.split(':').map(str::trim).filter(|t| !t.is_empty()).collect();
    if tokens.is_empty() {
        return KeyConfig::default();
    }
    let parse_num = |t: &str| t.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let is_word = |t: &str| matches!(t, "inside" | "air" | "geo" | "room" | "tint");
    let (key, most_gain, word_start) = if let Some(k) = parse_num(tokens[0]) {
        if let Some(m) = tokens.get(1).and_then(|t| parse_num(t)) {
            (k, m, 2)
        } else if tokens.get(1).is_some_and(|t| is_word(t)) {
            (k, 8.0, 1)
        } else {
            (k, 8.0, 2)
        }
    } else if is_word(tokens[0]) {
        (0.2, 8.0, 0)
    } else {
        return KeyConfig::default();
    };
    let rest = &tokens[word_start.min(tokens.len())..];
    let room = rest.contains(&"room");
    let words = KeyWords {
        inside: room || rest.contains(&"inside"),
        air: rest.contains(&"air"),
        geo: rest.contains(&"geo"),
        room,
        tint: rest.contains(&"tint"),
    };
    KeyConfig { key, most_gain, words }
}

fn key_config() -> KeyConfig {
    static SET: OnceLock<KeyConfig> = OnceLock::new();
    *SET.get_or_init(|| parse_key(&std::env::var("VICTORY_AMBIENT_KEY").unwrap_or_default()))
}

/// The key's gain for a measured light: ratio `key / measured`, clamped to
/// `[1, most]` (`vi-br-port 7656395d`).
fn key_gain(key: f32, most: f32, measured: f32) -> f32 {
    if key <= 0.0 {
        return 1.0;
    }
    (key / measured.max(1e-4)).clamp(1.0, most.max(1.0))
}

/// Global-pass gain under `room`: scaled by the indoor screen share (`vi-br-port 249c9b57`).
fn whole_gain(gain: f32, share: f32) -> f32 {
    1.0 + (gain - 1.0) * share.clamp(0.0, 1.0)
}

/// `VICTORY_AMBIENT_OUTSIDE=<share>[:<least>]`: with `VICTORY_AMBIENT=constant:...`,
/// outdoor pixels (stencil bit 3 clear) take the directional estimate with
/// `<share>` and floor `<least>` while rooms keep the constant (`vi-br-port 849a20b3`,
/// `2e863f96`).
fn parse_outside(set: &str) -> [f32; 2] {
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0);
    let (share, least) = set.split_once(':').unwrap_or((set, ""));
    match number(share) {
        Some(share) => [share, number(least).unwrap_or(0.0)],
        None => [0.0, 0.0],
    }
}

fn outside() -> [f32; 2] {
    static SET: OnceLock<[f32; 2]> = OnceLock::new();
    *SET.get_or_init(|| parse_outside(&std::env::var("VICTORY_AMBIENT_OUTSIDE").unwrap_or_default()))
}

/// `VICTORY_AMBIENT_DAY=<from>:<to>[:geo]`, with `VICTORY_AMBIENT_OUTSIDE`:
/// as the slow mean luminance of the light around goes from `<from>` to
/// `<to>`, texels outside rooms go from the estimate to the title's own light
/// (what its rays leave: the sky's light, still bounded by `VICTORY_AMBIENT_MOST`
/// times the estimate), never under the least light outside rooms. Rooms
/// (stencil bit 3) are not touched. Unset: the estimate at any hour, as before
/// (`vi-br-port 61b25179`).
///
/// With the word `geo` the measure is the slow log-average of the raw light
/// around instead. Under `VICTORY_AMBIENT_ONCE=1` the slow mean counts only
/// the title's own share of each texel, and that share rises as day mode
/// hands texels back to the title: the measure would feed on itself. The
/// log-average is of the light as seen, before that weighting.
///
/// Why: by day the estimate is about the mean of what sunlit surfaces send
/// out, so every shade outdoors got nearly the light of the sunlit ground:
/// the flat orange wash of upstream's boat cutscenes, and our milky
/// turquoise boat (`play-20261129-115136`, outdoor estimate 2-4 times the
/// title's sky light).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
struct Day {
    from: f32,
    to: f32,
    geo: bool,
}

fn parse_day(set: &str) -> Day {
    let number = |t: &str| t.trim().parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0);
    let mut parts = set.split(':');
    let from = parts.next().and_then(number);
    let to = parts.next().and_then(number);
    let geo = parts.any(|w| w.trim().eq_ignore_ascii_case("geo"));
    match (from, to) {
        (Some(from), Some(to)) if to > from => Day { from, to, geo },
        _ => Day::default(),
    }
}

#[cfg(windows)]
fn day() -> Day {
    static SET: OnceLock<Day> = OnceLock::new();
    *SET.get_or_init(|| parse_day(&std::env::var("VICTORY_AMBIENT_DAY").unwrap_or_default()))
}

/// How much of the title's own light a texel outside rooms keeps for a slow
/// measure `mean` (0: the estimate, 1: the title's). `raise` does the same.
fn day_share(mean: f32, d: Day) -> f32 {
    if d.to <= d.from {
        return 0.0;
    }
    ((mean - d.from) / (d.to - d.from)).clamp(0.0, 1.0)
}

/// Pure model of `raise`'s day mode for a texel outside rooms: `now` is what
/// the texel gets without it, `was` the title's own light after the violet
/// scrub, `found` the estimate, `floor` the least light there.
#[cfg(test)]
fn day_resolve_pixel(now: [f32; 3], was: [f32; 3], found: [f32; 3], floor: [f32; 3], most: f32, day: f32) -> [f32; 3] {
    if day <= 0.0 {
        return now;
    }
    let top = (luma(found) * most.max(1.0)).max(1e-6);
    let scale = (top / luma(was).max(1e-6)).min(1.0);
    let title: [f32; 3] = std::array::from_fn(|i| (was[i] * scale).max(0.0));
    let title = if luma(title) < luma(floor) { floor } else { title };
    std::array::from_fn(|i| now[i] + (title[i] - now[i]) * day)
}

/// `VICTORY_AMBIENT_ROOM_HOLD=<decay>`: enables the temporally stable
/// room-keyed indoor RGB estimate (`0` = off; recommended `0.1`, giving 10x
/// slower downward decay than upward adaptation inside rooms).
fn parse_room_hold(set: &str) -> f32 {
    set.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| v.clamp(0.0, 1.0))
}

fn room_hold() -> f32 {
    static SET: OnceLock<f32> = OnceLock::new();
    *SET.get_or_init(|| parse_room_hold(&std::env::var("VICTORY_AMBIENT_ROOM_HOLD").unwrap_or_default()))
}

/// Whether any enabled ambient feature uses the scene's stencil plane
/// (`VICTORY_AMBIENT_KEY` with `inside`/`room`, `VICTORY_AMBIENT_OUTSIDE`,
/// `VICTORY_AMBIENT_ROOM_HOLD`, `VICTORY_AMBIENT_SPECULAR=...room`, or
/// `VICTORY_AMBIENT_REFLECT=...room`).
pub(crate) fn needs_stencil() -> bool {
    let kc = key_config();
    (kc.key > 0.0 && (kc.words.inside || kc.words.room))
        || outside()[0] > 0.0
        || room_hold() > 0.0
        || specular().is_some_and(|s| s.room)
        || reflect_hold().is_some_and(|r| r.room)
}

/// Pure model of `hold_history` (`Role::History`, after `CS_UpdateHistory`).
/// Returns `(output_rgb, should_write)`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn hold_history_pixel(
    was_raw: [f32; 3],
    global_mean: [f32; 3],
    room_rgb: [f32; 3],
    indoor: f32,
    hold: ReflectHold,
    spec_least: f32,
    gain: f32,
    hold_decay: f32,
) -> ([f32; 3], bool) {
    let indoor = if hold.room { indoor.clamp(0.0, 1.0) } else { 1.0 };
    if hold.room && indoor <= 0.01 {
        return (was_raw, false);
    }
    let mut ref_rgb = if hold_decay > 0.0 && indoor > 0.5 { room_rgb } else { global_mean };
    if spec_least > 0.0 {
        let g = if indoor > 0.5 { gain } else { 1.0 };
        let hue = room_floor_hue(ref_rgb, hold_decay);
        let fl = [hue[0] * spec_least * g, hue[1] * spec_least * g, hue[2] * spec_least * g];
        if luma(ref_rgb) < luma(fl) {
            ref_rgb = fl;
        }
    }
    let bad = was_raw.iter().any(|v| !v.is_finite());
    let was = if bad { [0.0, 0.0, 0.0] } else { [was_raw[0].max(0.0), was_raw[1].max(0.0), was_raw[2].max(0.0)] };
    let ref_luma = luma(ref_rgb).max(1e-4);
    let cap_luma = ref_luma * hold.cap;
    let floor_rgb = [ref_rgb[0] * hold.floor, ref_rgb[1] * hold.floor, ref_rgb[2] * hold.floor];
    let floor_luma = luma(floor_rgb);
    let has = luma(was);
    let out_c = if has > cap_luma && has > 0.0 {
        let s = cap_luma / has;
        [was[0] * s, was[1] * s, was[2] * s]
    } else if floor_luma > 0.0 && has < floor_luma {
        lift_to_floor(was, floor_rgb)
    } else if bad {
        was
    } else {
        return (was_raw, false);
    };
    let blended = [
        was[0] + (out_c[0] - was[0]) * indoor,
        was[1] + (out_c[1] - was[1]) * indoor,
        was[2] + (out_c[2] - was[2]) * indoor,
    ];
    (blended, true)
}

/// Pure model of `reflect_light` (`Role::Miss`): replaces sky-cube glare with
/// the directional + room-keyed estimate indoors, and optionally preserves
/// sanitized sky-cube reflections outdoors when `spec.room` is true.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn specular_miss_resolve(
    was_sky: [f32; 3],
    dir_found: [f32; 3],
    global_mean: [f32; 3],
    room_rgb: [f32; 3],
    indoor: f32,
    spec: Specular,
    spec_least: f32,
    gain: f32,
    hold_decay: f32,
) -> [f32; 3] {
    let sanitize = |v: [f32; 3]| {
        if v.iter().all(|c| c.is_finite()) {
            [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0)]
        } else {
            [0.0, 0.0, 0.0]
        }
    };
    let was = sanitize(was_sky);
    let room_ref = if indoor > 0.5 && hold_decay > 0.0 { room_rgb } else { global_mean };
    let mut ref_mix = 0.2f32;
    if hold_decay > 0.0 && indoor > 0.5 {
        let rl = luma(room_ref);
        if rl > 1e-5 {
            let dark = (1.0 - luma(dir_found) / rl).clamp(0.0, 1.0);
            ref_mix = 0.2 + (0.75 - 0.2) * dark;
        }
    }
    let mut found = [
        (dir_found[0] + (room_ref[0] - dir_found[0]) * ref_mix) * spec.share,
        (dir_found[1] + (room_ref[1] - dir_found[1]) * ref_mix) * spec.share,
        (dir_found[2] + (room_ref[2] - dir_found[2]) * ref_mix) * spec.share,
    ];
    if indoor > 0.5 && spec_least > 0.0 {
        let hue = room_floor_hue(room_ref, hold_decay);
        let fl = [
            hue[0] * spec_least * spec.share * gain,
            hue[1] * spec_least * spec.share * gain,
            hue[2] * spec_least * spec.share * gain,
        ];
        found = lift_to_floor(found, fl);
    }
    found = sanitize(found);
    let has = luma(was);
    let cap_scale = (luma(found) / has.max(1e-6)).min(1.0);
    let capped_was = [was[0] * cap_scale, was[1] * cap_scale, was[2] * cap_scale];
    let replaced = [
        found[0] + (capped_was[0] - found[0]) * spec.sky,
        found[1] + (capped_was[1] - found[1]) * spec.sky,
        found[2] + (capped_was[2] - found[2]) * spec.sky,
    ];
    if spec.room {
        let t = indoor.clamp(0.0, 1.0);
        [
            was[0] + (replaced[0] - was[0]) * t,
            was[1] + (replaced[1] - was[1]) * t,
            was[2] + (replaced[2] - was[2]) * t,
        ]
    } else {
        replaced
    }
}

/// Pure model of the temporally stable room RGB update in `inside_share`.
#[cfg(test)]
fn update_room_rgb(
    was: [f32; 3],
    was_valid: bool,
    now_rgb: [f32; 3],
    share_now: f32,
    follow: f32,
    hold_decay: f32,
) -> [f32; 3] {
    if share_now <= 0.0 {
        return was;
    }
    if !was_valid {
        return now_rgb;
    }
    let was_l = luma(was);
    let now_l = luma(now_rgb);
    let cov = (share_now / 0.15).clamp(0.0, 1.0);
    let rate = if now_l < was_l && hold_decay > 0.0 {
        follow * hold_decay
    } else {
        follow
    };
    let alpha = (rate * cov).clamp(0.0, 1.0);
    [
        was[0] + (now_rgb[0] - was[0]) * alpha,
        was[1] + (now_rgb[1] - was[1]) * alpha,
        was[2] + (now_rgb[2] - was[2]) * alpha,
    ]
}

/// Pure model of `room_floor_hue` in HLSL: gently pulls warm-white floor tint
/// 30% toward the room's clamped normalized hue.
#[cfg(test)]
fn room_floor_hue(room_ref: [f32; 3], hold_decay: f32) -> [f32; 3] {
    let base = [1.0f32, 0.98, 0.94];
    let rl = luma(room_ref);
    if hold_decay <= 0.0 || rl <= 1e-4 {
        return base;
    }
    let mut rh = [
        (room_ref[0] / rl).clamp(0.5, 1.8),
        (room_ref[1] / rl).clamp(0.5, 1.8),
        (room_ref[2] / rl).clamp(0.5, 1.8),
    ];
    let rhl = luma(rh).max(1e-4);
    for c in &mut rh {
        *c /= rhl;
    }
    [
        base[0] + (rh[0] - base[0]) * 0.3,
        base[1] + (rh[1] - base[1]) * 0.3,
        base[2] + (rh[2] - base[2]) * 0.3,
    ]
}

/// Pure model of `lift_to_floor` in HLSL: smooth, hue-preserving floor lift
/// that is C0-continuous at `luma(found) == luma(floor_light)` and equals
/// `floor_light` when `found == 0`.
#[cfg(test)]
fn lift_to_floor(found: [f32; 3], floor_light: [f32; 3]) -> [f32; 3] {
    let lf = luma(found);
    let ll = luma(floor_light);
    if ll <= 0.0 || lf >= ll {
        return found;
    }
    let t = (lf / ll.max(1e-6)).clamp(0.0, 1.0);
    let scale = ll / lf.max(1e-6);
    let lifted = [found[0] * scale, found[1] * scale, found[2] * scale];
    let w = t * t;
    [
        floor_light[0] + (lifted[0] - floor_light[0]) * w,
        floor_light[1] + (lifted[1] - floor_light[1]) * w,
        floor_light[2] + (lifted[2] - floor_light[2]) * w,
    ]
}

/// Pure model of `raise`'s room-keyed ambient estimate at one pixel.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn room_keyed_estimate(
    dir_found: [f32; 3],
    global_mean: [f32; 3],
    room_rgb: [f32; 3],
    is_inside: bool,
    share: f32,
    open: f32,
    least: f32,
    gain: f32,
    hold_decay: f32,
) -> [f32; 3] {
    let room_ref = if hold_decay > 0.0 && is_inside { room_rgb } else { global_mean };
    let mut ref_mix = 0.2f32;
    if hold_decay > 0.0 && is_inside {
        let rl = luma(room_ref);
        if rl > 1e-5 {
            let dark = (1.0 - luma(dir_found) / rl).clamp(0.0, 1.0);
            ref_mix = 0.2 + (0.75 - 0.2) * dark;
        }
    }
    let found = [
        (dir_found[0] + (room_ref[0] - dir_found[0]) * ref_mix) * share * open,
        (dir_found[1] + (room_ref[1] - dir_found[1]) * ref_mix) * share * open,
        (dir_found[2] + (room_ref[2] - dir_found[2]) * ref_mix) * share * open,
    ];
    let hue = if is_inside { room_floor_hue(room_ref, hold_decay) } else { [1.0, 0.98, 0.94] };
    let floor_light = [hue[0] * least * open * gain, hue[1] * least * open * gain, hue[2] * least * open * gain];
    if hold_decay > 0.0 {
        lift_to_floor(found, floor_light)
    } else if luma(found) < luma(floor_light) {
        floor_light
    } else {
        found
    }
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
#[cfg(test)]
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
#[cfg(test)]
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
#[cfg(test)]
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
#define RS "RootConstants(num32BitConstants=35, b0), DescriptorTable(SRV(t0)), DescriptorTable(UAV(u0)), UAV(u1), UAV(u2), DescriptorTable(SRV(t1))"
#define CX 64
#define CY 36
#define CELLS (CX * CY)
// After the cells' places: the slow log-average of their luminance, then
// per-channel log-average RGB, then indoor-only log-average/share, mean, and
// temporally held indoor RGB, then the 64x36 per-cell indoor fraction mask.
#define GEO (2 * CELLS + 1)
#define GEO_RGB (2 * CELLS + 2)
#define INSIDE (2 * CELLS + 3)
#define INSIDE_MEAN (2 * CELLS + 4)
#define ROOM_RGB (2 * CELLS + 5)
#define ROOM_CELLS (2 * CELLS + 6)
// Per-5x5-sample share of the title's own light for `once` (x: share, y: written).
#define SHARES (3 * CELLS + 6)
#define PX 160
#define PY 90
cbuffer Set : register(b0) {
    float level; float constant; float strength; float radius;
    float near; float tan_y; uint width; uint height;
    float follow; float most; float air; float once;
    float scrub_violet; float clean; float shoulder; float around;
    float lamps; float full; float least; float key;
    float most_gain; float inside_only; float air_hold; float geo_key;
    float air_tint; float room; float outside_level; float outside_least;
    float has_stencil; float room_hold; float spec_room; float spec_least;
    // (VICTORY_AMBIENT_DAY) The slow measure over which texels outside rooms
    // start to give way to the title's own light, where it is all the
    // title's (0: never), and whether the measure is the log-average (GEO).
    float day_from; float day_to; float day_geo;
};
Texture2D<float> depth : register(t0);
// The scene's stencil plane (plane 1): bit 3 in `.y` marks "inside a room".
Texture2D<uint2> stencil : register(t1);
// Cells: [0..CELLS) radiance (rgb: one-bounce when once=1, a: observed raw luma),
// [CELLS] slow mean, [CELLS+1..2*CELLS+1) 3D positions, then GEO/INSIDE/SHARES.
RWStructuredBuffer<float4> cells : register(u1);
// Three a point: red, green and blue, each a mean and a direction.
RWStructuredBuffer<float4> points : register(u2);
static const float3 LUMA = float3(0.2126, 0.7152, 0.0722);

bool pixel_inside(int2 p) {
    int2 sp = clamp(p, int2(0, 0), int2(int(width) - 1, int(height) - 1));
    return (stencil.Load(int3(sp, 0)).y & 8u) != 0u;
}

float gain_of(float measured) {
    return clamp(key / max(measured, 1e-4), 1.0, max(most_gain, 1.0));
}

float gain_to_key(float4 mean_now) {
    if (key <= 0.0 || mean_now.a <= 0.0) return 1.0;
    if (room > 0.0) {
        float4 in_room = cells[INSIDE];
        if (in_room.a <= 0.0) return 1.0;
        return gain_of(geo_key > 0.0 ? in_room.x : cells[INSIDE_MEAN].x);
    }
    float measured = dot(mean_now.rgb, LUMA);
    if (geo_key > 0.0) {
        float4 geo = cells[GEO];
        if (geo.a <= 0.0) return 1.0;
        measured = geo.x;
    }
    return gain_of(measured);
}

float gain_whole(float4 mean_now) {
    float g = gain_to_key(mean_now);
    if (room > 0.0) {
        float4 in_room = cells[INSIDE];
        g = lerp(1.0, g, in_room.a > 0.0 ? saturate(in_room.z) : 0.0);
    }
    return g;
}

float gain_at(float4 mean_now, int2 p) {
    if (inside_only > 0.0 && has_stencil > 0.0 && !pixel_inside(p)) return 1.0;
    return gain_to_key(mean_now);
}

// Smooth, hue-preserving floor lift: C0-continuous at `luma(found) == luma(floor_light)`
// and avoids amplifying near-zero chromatic noise when `found` is black.
float3 lift_to_floor(float3 found, float3 floor_light) {
    float lf = dot(found, LUMA);
    float ll = dot(floor_light, LUMA);
    if (ll <= 0.0 || lf >= ll) return found;
    float t = saturate(lf / max(ll, 1e-6));
    float3 lifted = found * (ll / max(lf, 1e-6));
    return lerp(floor_light, lifted, t * t);
}

// Gently pull the room floor's neutral warm-white tint (30%) toward the room's
// clamped hue so dark walls keep the room's colour cast without going garish.
float3 room_floor_hue(float3 room_ref) {
    float3 base = float3(1.0, 0.98, 0.94);
    float rl = dot(room_ref, LUMA);
    if (room_hold <= 0.0 || rl <= 1e-4) return base;
    float3 rh = clamp(room_ref / rl, 0.5, 1.8);
    rh /= max(dot(rh, LUMA), 1e-4);
    return lerp(base, rh, 0.3);
}

// Bilinear sample of the 64x36 per-cell indoor mask written by `inside_share`.
float sample_room_mask(float2 uv) {
    float2 g = uv * float2(CX, CY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = saturate(g - float2(g0));
    int2 p00 = clamp(g0, int2(0, 0), int2(CX - 1, CY - 1));
    int2 p10 = clamp(g0 + int2(1, 0), int2(0, 0), int2(CX - 1, CY - 1));
    int2 p01 = clamp(g0 + int2(0, 1), int2(0, 0), int2(CX - 1, CY - 1));
    int2 p11 = clamp(g0 + int2(1, 1), int2(0, 0), int2(CX - 1, CY - 1));
    float c00 = cells[ROOM_CELLS + uint(p00.y) * CX + uint(p00.x)].x;
    float c10 = cells[ROOM_CELLS + uint(p10.y) * CX + uint(p10.x)].x;
    float c01 = cells[ROOM_CELLS + uint(p01.y) * CX + uint(p01.x)].x;
    float c11 = cells[ROOM_CELLS + uint(p11.y) * CX + uint(p11.x)].x;
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

// The point seen at a texel, in metres from the eye (x right, y up, z away).
// `near > 0`: hardware reverse-Z depth (`z = min(near / max(d, 1e-7), 1000)`).
// `near <= 0`: linear view-space depth in metres (e.g. `CS_RayMiss`'s half-res
// `Srv(1, 96)` `R32_FLOAT`); the sign is not known, so `|d|`, with
// `|d| <= 1e-6`, NaN or Inf as sky/empty.
float3 seen(int2 p, float2 size) {
    float d = depth.Load(int3(clamp(p, int2(0, 0), int2(size) - 1), 0));
    float z = near > 0.0
        ? min(near / max(d, 1e-7), 1000.0)
        : ((isnan(d) || isinf(d) || abs(d) <= 1e-6) ? 1000.0 : min(abs(d), 1000.0));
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
    float3 raw_sum = 0;
    // 5x5 samples of the cell, or (full) every texel of it.
    uint2 n = full > 0.0 ? max(uint2(w / CX, h / CY), uint2(1, 1)) : uint2(5, 5);
    for (uint y = 0; y < n.y; y++) for (uint x = 0; x < n.x; x++) {
        uint2 p = uint2((float2(at.xy) + (float2(x, y) + 0.5) / float2(n)) * float2(w, h) / float2(CX, CY));
        float3 c = max(radiance[p], 0.0);
        c = any(isnan(c)) || any(isinf(c)) ? 0.0 : c;
        // Lamps and glints count, but not for everything.
        float c_luma = dot(c, LUMA);
        if (shoulder > 0.0) {
            c /= (1.0 + c_luma / shoulder);
        } else {
            c /= max(1.0, c_luma / max(lamps, 1e-3));
        }
        raw_sum += c;
        // Not the stand-in's own light, reflected (`once`).
        uint2 sk = min(uint2(x * 5 / n.x, y * 5 / n.y), uint2(4, 4));
        float4 share = cells[SHARES + (at.y * CX + at.x) * 25 + sk.y * 5 + sk.x];
        sum += once > 0.0 && share.y > 0.0 ? c * saturate(share.x) : c;
    }
    float inv = 1.0 / float(n.x * n.y);
    // `.rgb`: one-bounce radiance for gather/mean; `.a`: observed screen luma
    // so `VICTORY_AMBIENT_KEY` sees actual room brightness even when `once=1`.
    cells[at.y * CX + at.x] = float4(sum * inv, dot(raw_sum * inv, LUMA));
}
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void mean() {
    float3 sum = 0;
    float logs = 0;
    float3 logs_rgb = 0;
    for (uint i = 0; i < CELLS; i++) {
        float4 cell = cells[i];
        float3 c = cell.rgb;
        sum += c;
        logs += log(max(cell.a, 0.0) + 1e-3);
        logs_rgb += log(c + 1e-3);
    }
    float4 was = cells[CELLS];
    float3 now = sum / CELLS;
    cells[CELLS] = float4(was.a > 0.0 ? lerp(was.rgb, now, follow) : now, 1.0);
    float4 geo_was = cells[GEO];
    float geo_now = logs / CELLS;
    float geo_log = geo_was.a > 0.0 ? lerp(geo_was.y, geo_now, follow) : geo_now;
    cells[GEO] = float4(max(exp(geo_log) - 1e-3, 0.0), geo_log, 0.0, 1.0);
    float4 rgb_was = cells[GEO_RGB];
    float3 rgb_now = logs_rgb / CELLS;
    cells[GEO_RGB] = float4(rgb_was.a > 0.0 ? lerp(rgb_was.rgb, rgb_now, follow) : rgb_now, 1.0);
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
// (`room` / `outside` / `room_hold`) Cells inside a room by stencil bit 3
// (2x2 sub-cell samples): slow log-average & mean observed luminance, slow
// indoor screen share, temporally held indoor RGB, and per-cell indoor mask.
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void inside_share() {
    float n = 0, logs = 0, sum = 0;
    float3 sum_rgb = 0;
    float2 cell_size = float2(width, height) / float2(CX, CY);
    for (uint i = 0; i < CELLS; i++) {
        float2 base = float2(i % CX, i / CX);
        float hits = 0.0;
        if (pixel_inside(int2((base + float2(0.25, 0.25)) * cell_size))) hits += 1.0;
        if (pixel_inside(int2((base + float2(0.75, 0.25)) * cell_size))) hits += 1.0;
        if (pixel_inside(int2((base + float2(0.25, 0.75)) * cell_size))) hits += 1.0;
        if (pixel_inside(int2((base + float2(0.75, 0.75)) * cell_size))) hits += 1.0;
        float cell_in = hits * 0.25;
        cells[ROOM_CELLS + i] = float4(cell_in, 1.0, 0.0, 0.0);
        if (cell_in <= 0.0) continue;
        float4 cell = cells[i];
        float l = max(cell.a, 0.0);
        n += cell_in;
        logs += cell_in * log(l + 1e-3);
        sum += cell_in * l;
        sum_rgb += cell_in * cell.rgb;
    }
    float4 was = cells[INSIDE];
    float4 mean_was = cells[INSIDE_MEAN];
    float share_now = n / float(CELLS);
    float share = mean_was.y > 0.0 ? lerp(was.z, share_now, follow) : share_now;
    float geo_log = was.y;
    float mean_luma = mean_was.x;
    float4 room_was = cells[ROOM_RGB];
    float3 room_next = room_was.rgb;
    if (n > 0.0) {
        geo_log = was.a > 0.0 ? lerp(was.y, logs / n, follow) : logs / n;
        mean_luma = was.a > 0.0 ? lerp(mean_was.x, sum / n, follow) : sum / n;
        float3 now_rgb = sum_rgb / n;
        if (room_was.a <= 0.0) {
            room_next = now_rgb;
        } else {
            float was_l = dot(room_was.rgb, LUMA);
            float now_l = dot(now_rgb, LUMA);
            float cov = saturate(share_now / 0.15);
            float rate = (now_l < was_l && room_hold > 0.0) ? (follow * room_hold) : follow;
            room_next = lerp(room_was.rgb, now_rgb, rate * cov);
        }
    }
    float seen_one = was.a > 0.0 || n > 0.0 ? 1.0 : 0.0;
    cells[INSIDE] = float4(max(exp(geo_log) - 1e-3, 0.0), geo_log, share, seen_one);
    cells[INSIDE_MEAN] = float4(mean_luma, 1.0, 0.0, seen_one);
    cells[ROOM_RGB] = float4(room_next, seen_one);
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
    float3 near_ref = cells[CELLS].rgb;
    if (room_hold > 0.0 && cells[ROOM_RGB].a > 0.0 && cells[INSIDE_MEAN].y > 0.0) {
        near_ref = lerp(near_ref, cells[ROOM_RGB].rgb, saturate(cells[INSIDE].z));
    }
    float cap = air * lerp(dot(near_ref, LUMA), dot(seen_there, LUMA), far);
    // (`air` hold) With `once == 0`, `cells[CELLS]` includes the key's added
    // light, so divide it back out; with `once > 0`, `cells[CELLS]` already
    // holds title-only radiance and needs no extra division.
    if (air_hold > 0.0 && once <= 0.0) cap /= gain_whole(cells[CELLS]);
    float bound_share = 1.0;
    if (outside_level > 0.0 && cells[INSIDE_MEAN].y > 0.0) bound_share = saturate(cells[INSIDE].z);
    float3 c;
    bool write_back = false;
    if (clean > 0.0) {
        if (isnan(cap) || isinf(cap) || cap < 0.0) cap = 0.0;
        float3 raw = scattered[at];
        bool bad = any(isnan(raw)) || any(isinf(raw));
        // Clamp non-finite texels per channel before computing luminance so
        // +Inf * (cap / +Inf) never yields NaN inside the scattering volume
        // (`Victory-NV-Lite f84e6bb2`).
        c = float3(
            isnan(raw.r) ? 0.0 : clamp(raw.r, 0.0, 65024.0),
            isnan(raw.g) ? 0.0 : clamp(raw.g, 0.0, 65024.0),
            isnan(raw.b) ? 0.0 : clamp(raw.b, 0.0, 65024.0)
        );
        float has = dot(c, LUMA);
        if (has > cap && has > 0.0) {
            c *= lerp(1.0, cap / has, bound_share);
            write_back = true;
        } else if (bad) {
            write_back = true;
        }
    } else {
        c = scattered[at];
        // A NaN or infinity in the air is summed along every view ray through
        // it: black or white patches floating in the room.
        if (any(isnan(c)) || any(isinf(c))) { scattered[at] = 0; return; }
        float has = dot(c, LUMA);
        if (has > cap && has > 0.0) {
            c *= lerp(1.0, cap / has, bound_share);
            write_back = true;
        }
    }
    float4 mean_now = cells[CELLS];
    float mean_luma = dot(mean_now.rgb, LUMA);
    if (air_tint > 0.0 && mean_now.a > 0.0 && mean_luma > 1e-5) {
        float t = air_tint * saturate(gain_whole(mean_now) - 1.0);
        if (t > 0.0) {
            float4 bulk = cells[GEO_RGB];
            float3 rgb = bulk.a > 0.0 ? max(exp(bulk.rgb) - 1e-3, 1e-5) : mean_now.rgb;
            float3 hue = rgb / max(dot(rgb, LUMA), 1e-5);
            c = lerp(c, dot(c, LUMA) * hue, t);
            write_back = true;
        }
    }
    if (write_back) scattered[at] = c;
}
#endif

#ifdef REFLECT
RWTexture2D<float3> reflected : register(u0);
// Each texel of the half-res reflections image after `CS_RayMiss` (and before
// `CS_ResolveScreenSpace`, so real SSR hits still overwrite it): replaces sky
// cube glare with the directional + room-keyed estimate (`victory-nvidia 2db59d48`).
// `level` = specular share, `constant` = capped sky share, `spec_room` = 1 to
// preserve outdoor sky reflections while replacing indoor misses.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void reflect_light(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float2 size = float2(width, height);
    int2 p = int2((float2(at.xy) + 0.5) * size / float2(w, h));
    float3 c = seen(p, size);
    // Nothing is reflected by the sky.
    if (c.z >= 999.0) return;
    float indoor = 1.0;
    if (has_stencil > 0.0) {
        indoor = pixel_inside(p) ? 1.0 : 0.0;
    } else if (cells[INSIDE_MEAN].y > 0.0) {
        indoor = sample_room_mask((float2(at.xy) + 0.5) / float2(w, h));
    }
    if (spec_room > 0.0 && indoor <= 0.01) {
        // Outdoor pixel under `,room`: leave title sky-cube reflection intact
        // (only scrub non-finite values).
        float3 was_out = reflected[at.xy];
        if (any(isnan(was_out)) || any(isinf(was_out))) reflected[at.xy] = 0.0;
        return;
    }
    float3 l = seen(p + int2(-1, 0), size), r = seen(p + int2(1, 0), size);
    float3 u = seen(p + int2(0, -1), size), d = seen(p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx) + float3(0, 0, -1e-9));
    if (dot(n, c) > 0.0) n = -n;
    float3 v = normalize(c);
    float3 ray = v - 2.0 * dot(v, n) * n;
    float2 g = (float2(p) + 0.5) / size * float2(PX, PY) - 0.5;
    int2 g0 = int2(floor(g));
    float2 f = g - float2(g0);
    float4 sr = 0, sg = 0, sb = 0;
    float sum = 0;
    for (int k = 0; k < 4; k++) {
        int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX, PY) - 1);
        float z = seen(int2((float2(q) + 0.5) * size / float2(PX, PY)), size).z;
        float2 b = float2(k & 1 ? f.x : 1 - f.x, k >> 1 ? f.y : 1 - f.y);
        float wgt = (b.x * b.y + 1e-3) / (0.02 + abs(z - c.z) / max(c.z, 1e-6));
        uint at0 = (q.y * PX + q.x) * 3;
        sr += wgt * points[at0];
        sg += wgt * points[at0 + 1];
        sb += wgt * points[at0 + 2];
        sum += wgt;
    }
    sum = max(sum, 1e-8);
    float3 all = float3(sr.w, sg.w, sb.w) / sum;
    float3 found = all + 2.0 * float3(dot(sr.xyz, ray), dot(sg.xyz, ray), dot(sb.xyz, ray)) / sum;
    found = clamp(found, 0.1 * all, 3.0 * all);
    float3 room_ref = (indoor > 0.5 && room_hold > 0.0 && cells[ROOM_RGB].a > 0.0)
        ? cells[ROOM_RGB].rgb
        : cells[CELLS].rgb;
    float ref_mix = 0.2;
    if (room_hold > 0.0 && indoor > 0.5) {
        float rl = dot(room_ref, LUMA);
        if (rl > 1e-5) {
            float dark = saturate(1.0 - dot(found, LUMA) / rl);
            ref_mix = lerp(0.2, 0.75, dark);
        }
    }
    found = lerp(found, room_ref, ref_mix) * level;
    if (indoor > 0.5 && spec_least > 0.0) {
        float g_key = gain_to_key(cells[CELLS]);
        float3 fl = room_floor_hue(room_ref) * spec_least * level * g_key;
        found = lift_to_floor(found, fl);
    }
    found = any(isnan(found)) || any(isinf(found)) ? 0.0 : max(found, 0.0);
    float3 was = reflected[at.xy];
    was = any(isnan(was)) || any(isinf(was)) ? 0.0 : max(was, 0.0);
    float has = dot(was, LUMA);
    float3 capped_was = was * min(1.0, dot(found, LUMA) / max(has, 1e-6));
    float3 replaced = lerp(found, capped_was, constant);
    reflected[at.xy] = spec_room > 0.0 ? lerp(was, replaced, saturate(indoor)) : replaced;
}
#endif

#ifdef HISTORY
RWTexture2D<uint> reflected_u32 : register(u0);
float3 unpack_h(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2(float(v >> 27) - 24.0);
}
uint pack_h(float3 c) {
    c = clamp(c, 0.0, 65408.0);
    float top = max(c.r, max(c.g, c.b));
    int e = clamp(int(floor(log2(max(top, 1e-9)))) + 16, 0, 31);
    float scale = exp2(float(24 - e));
    if (top * scale >= 511.5) { e = min(e + 1, 31); scale = exp2(float(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5), 511u);
    return m.r | (m.g << 9) | (m.b << 18) | (uint(e) << 27);
}
// After `CS_UpdateHistory` (`vi-br-port 561b6fe9`, `1209a642`): holds the
// denoised reflection history to `[constant, level]` times the ambient/room
// estimate so residual sky glare and 16x16 denoiser tiles cannot persist.
// Reads `ROOM_CELLS` (written earlier in the same frame by `Role::Resolve`),
// so it needs no SRV bindings at `t0`/`t1`.
[RootSignature(RS)]
[numthreads(8, 8, 1)]
void hold_history(uint3 at : SV_DispatchThreadID) {
    uint w, h;
    reflected_u32.GetDimensions(w, h);
    if (at.x >= w || at.y >= h) return;
    float indoor = 1.0;
    if (spec_room > 0.0) {
        if (cells[INSIDE_MEAN].y > 0.0) {
            indoor = sample_room_mask((float2(at.xy) + 0.5) / float2(w, h));
        }
        if (indoor <= 0.01) return;
    }
    float3 ref_rgb = (room_hold > 0.0 && indoor > 0.5 && cells[ROOM_RGB].a > 0.0)
        ? cells[ROOM_RGB].rgb
        : cells[CELLS].rgb;
    if (spec_least > 0.0) {
        float g_key = (indoor > 0.5) ? gain_to_key(cells[CELLS]) : 1.0;
        float3 fl = room_floor_hue(ref_rgb) * spec_least * g_key;
        if (dot(ref_rgb, LUMA) < dot(fl, LUMA)) ref_rgb = fl;
    }
    float3 was = unpack_h(reflected_u32[at.xy]);
    bool bad = any(isnan(was)) || any(isinf(was));
    if (bad) was = 0.0;
    float ref_luma = max(dot(ref_rgb, LUMA), 1e-4);
    float cap_luma = ref_luma * level;
    float3 floor_rgb = ref_rgb * constant;
    float floor_luma = dot(floor_rgb, LUMA);
    float has = dot(was, LUMA);
    float3 out_c = was;
    if (has > cap_luma && has > 0.0) {
        out_c = was * (cap_luma / has);
    } else if (floor_luma > 0.0 && has < floor_luma) {
        out_c = lift_to_floor(was, floor_rgb);
    } else if (!bad) {
        return;
    }
    reflected_u32[at.xy] = pack_h(lerp(was, out_c, saturate(indoor)));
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
    // (`VICTORY_AMBIENT_OUTSIDE`) Outside rooms take the outside estimate/floor
    // (works for both `constant:` and `estimate:`, `vi-br-port 849a20b3`, `2e863f96`).
    bool outdoors = outside_level > 0.0 && has_stencil > 0.0 && !pixel_inside(p);
    float share_of_estimate = outdoors ? outside_level : level;
    float least_light = outdoors ? outside_least : least;
    if (constant > 0.0 && !outdoors) {
        found = float3(1.0, 0.98, 0.94) * constant;
        float4 mean_now = cells[CELLS];
        float3 part = around * mean_now.rgb;
        if (around > 0.0 && mean_now.a > 0.0 && dot(part, LUMA) > dot(found, LUMA)) found = part;
        found *= open * gain_at(mean_now, p);
        light[p] = pack(found);
        if (once > 0.0) {
            float2 gc = (float2(p) + 0.5) / size * float2(CX, CY);
            uint2 cell = min(uint2(gc), uint2(CX - 1, CY - 1));
            uint2 k = min(uint2((gc - float2(cell)) * 5.0), uint2(4, 4));
            uint2 q = uint2((float2(cell) + (float2(k) + 0.5) / 5.0) * size / float2(CX, CY));
            if (q.x == uint(p.x) && q.y == uint(p.y)) {
                cells[SHARES + (cell.y * CX + cell.x) * 25 + k.y * 5 + k.x] = float4(0.0, 0.0, 0.0, 0.0);
            }
        }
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
    bool is_inside = has_stencil > 0.0 && pixel_inside(p);
    float3 room_ref = (room_hold > 0.0 && is_inside && cells[ROOM_RGB].a > 0.0)
        ? cells[ROOM_RGB].rgb
        : cells[CELLS].rgb;
    float ref_mix = 0.2;
    if (room_hold > 0.0 && is_inside) {
        float rl = dot(room_ref, LUMA);
        if (rl > 1e-5) {
            // When facing a dark indoor wall, local screen radiance collapses
            // below the temporally held room estimate: lean on the room estimate.
            float dark = saturate(1.0 - dot(found, LUMA) / rl);
            ref_mix = lerp(0.2, 0.75, dark);
        }
    }
    found = lerp(found, room_ref, ref_mix) * share_of_estimate * open;
    // Never under the least light asked for (`estimate:<share>:<least>` /
    // `VICTORY_AMBIENT_OUTSIDE`), lifted inside rooms by `VICTORY_AMBIENT_KEY`.
    float3 floor_hue = is_inside ? room_floor_hue(room_ref) : float3(1.0, 0.98, 0.94);
    float3 floor_light = floor_hue * least_light * open * gain_at(cells[CELLS], p);
    if (outdoors && around > 0.0 && cells[CELLS].a > 0.0) {
        float3 part = around * cells[CELLS].rgb * open;
        if (dot(part, LUMA) > dot(floor_light, LUMA)) floor_light = part;
    }
    if (room_hold > 0.0) {
        found = lift_to_floor(found, floor_light);
    } else if (dot(found, LUMA) < dot(floor_light, LUMA)) {
        found = floor_light;
    }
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
    float3 title = was;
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
    // (VICTORY_AMBIENT_DAY, `vi-br-port 61b25179`) By day, outside rooms, the
    // title's own light: the estimate there is about the mean of what sunlit
    // surfaces send out, so a shade got as much light as the sun gives (the
    // boat's wash). What the title's rays leave outdoors is the sky's light,
    // right by day. Bounded by `most` times the estimate (the probes' stale
    // blocks), never under the least light outside rooms. With `clean` and
    // `most <= 1` the estimate is otherwise written over the title's light
    // everywhere, so day mode blends from `now`, not from `max(was, found)`.
    if (outdoors && day_to > 0.0) {
        float4 measure = day_geo > 0.0 ? cells[GEO] : cells[CELLS];
        if (measure.a > 0.0) {
            float m = day_geo > 0.0 ? measure.x : dot(measure.rgb, LUMA);
            float day = saturate((m - day_from) / max(day_to - day_from, 1e-6));
            if (day > 0.0) {
                float top = max(dot(found, LUMA) * max(most, 1.0), 1e-6);
                title *= min(1.0, top / max(dot(title, LUMA), 1e-6));
                title = any(isnan(title)) || any(isinf(title)) ? 0.0 : max(title, 0.0);
                if (dot(title, LUMA) < dot(floor_light, LUMA)) title = floor_light;
                now = lerp(now, title, day);
            }
        }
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
const CELL_BYTES: u64 = (3 * CELLS + 6 + 25 * CELLS) * 16;
#[cfg(windows)]
const WORDS: usize = 35;
#[cfg(windows)]
const POINT_BYTES: u64 = 160 * 90 * 48;

#[cfg(windows)]
struct Pass {
    root: ID3D12RootSignature,
    keep: ID3D12PipelineState,
    mean: ID3D12PipelineState,
    place: ID3D12PipelineState,
    inside: ID3D12PipelineState,
    gather: ID3D12PipelineState,
    raise: ID3D12PipelineState,
    air: ID3D12PipelineState,
    reflect: ID3D12PipelineState,
    history: ID3D12PipelineState,
    cells: ID3D12Resource,
    points: ID3D12Resource,
    readback: ID3D12Resource,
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
    let inside = pipeline("PLACE", s!("inside_share"))?;
    let gather = pipeline("GATHER", s!("gather"))?;
    let raise = pipeline("RAISE", s!("raise"))?;
    let air = pipeline("AIR", s!("clear_air"))?;
    let reflect = pipeline("REFLECT", s!("reflect_light"))?;
    let history = pipeline("HISTORY", s!("hold_history"))?;
    let made = |bytes| buffer(bytes).ok_or_else(windows::core::Error::empty);
    let readback = {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a small read-back buffer.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )?;
        }
        readback.ok_or_else(windows::core::Error::empty)?
    };
    Ok(Pass {
        root: root.ok_or_else(windows::core::Error::empty)?,
        keep,
        mean,
        place,
        inside,
        gather,
        raise,
        air,
        reflect,
        history,
        cells: made(CELL_BYTES)?,
        points: made(POINT_BYTES)?,
        readback,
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
    /// The scene's depth, for [`Role::Resolve`] and [`Role::Miss`].
    pub(crate) depth: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The scene's stencil plane, when available.
    pub(crate) stencil: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    /// The size of the image, and how many slices it has.
    pub(crate) size: [u32; 2],
    pub(crate) slices: u32,
    /// The size of the depth image (matches `size` except for [`Role::Miss`]
    /// when a full-res 2x depth SRV is bound).
    pub(crate) depth_size: [u32; 2],
    /// Encoding of `depth`: hardware reverse-Z or linear view-space metres.
    pub(crate) depth_encoding: DepthEncoding,
}

/// Counters for the 10-second summary line of `VICTORY_AMBIENT_SPECULAR`
/// (`victory-nvidia 2db59d48`, split so missing depth/image do not hide under
/// `not_ready`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct MissSummary {
    frames: u64,
    ran: u64,
    layers: u64,
    water: u64,
    not_ready: u64,
    missing_depth: u64,
    missing_image: u64,
}

fn format_miss_summary(spec: Specular, secs: f32, s: MissSummary) -> String {
    let named: Vec<&str> = [(1, "opaque"), (2, "alpha"), (4, "water"), (8, "other")]
        .iter()
        .filter(|(bit, _)| s.layers & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    format!(
        "a stand-in for reflections (VICTORY_AMBIENT_SPECULAR={},{}{}) in the last {:.0} s: \
         {} frames, {} dispatches of CS_RayMiss followed (surfaces: {}), each by an estimate along \
         the reflected direction put in right after it (before CS_ResolveScreenSpace); {} of water or the alpha layer, \
         {} before a frame's light was kept, {} missing depth, and {} missing image left as the title had them",
        spec.share,
        spec.sky,
        if spec.room { ",room" } else { "" },
        secs,
        s.frames,
        s.ran,
        if named.is_empty() { "none".to_owned() } else { named.join(", ") },
        s.water,
        s.not_ready,
        s.missing_depth,
        s.missing_image,
    )
}

#[cfg(windows)]
struct SaidMiss {
    ran: AtomicU64,
    frames: AtomicU64,
    water: AtomicU64,
    not_ready: AtomicU64,
    missing_depth: AtomicU64,
    missing_image: AtomicU64,
    last_frame: AtomicU64,
    layers: AtomicU64,
}

#[cfg(windows)]
static SAID_MISS: SaidMiss = SaidMiss {
    ran: AtomicU64::new(0),
    frames: AtomicU64::new(0),
    water: AtomicU64::new(0),
    not_ready: AtomicU64::new(0),
    missing_depth: AtomicU64::new(0),
    missing_image: AtomicU64::new(0),
    last_frame: AtomicU64::new(u64::MAX),
    layers: AtomicU64::new(0),
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MissNote {
    Ran(u32),
    Water,
    NotReady,
    MissingDepth,
    MissingImage,
}

#[cfg(windows)]
pub(crate) fn note_miss(note: MissNote) {
    use AtomicOrdering::Relaxed;
    let Some(spec) = specular() else {
        return;
    };
    let s = &SAID_MISS;
    match note {
        MissNote::Ran(layer) => {
            s.ran.fetch_add(1, Relaxed);
            s.layers.fetch_or(1 << layer.min(3), Relaxed);
            let frame = crate::frame::current();
            if s.last_frame.swap(frame, Relaxed) != frame {
                s.frames.fetch_add(1, Relaxed);
            }
        }
        MissNote::Water => {
            s.water.fetch_add(1, Relaxed);
        }
        MissNote::NotReady => {
            s.not_ready.fetch_add(1, Relaxed);
        }
        MissNote::MissingDepth => {
            s.missing_depth.fetch_add(1, Relaxed);
        }
        MissNote::MissingImage => {
            s.missing_image.fetch_add(1, Relaxed);
        }
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(since) = *last else {
        *last = Some(now);
        return;
    };
    if now.duration_since(since).as_secs_f32() < 10.0 {
        return;
    }
    *last = Some(now);
    let snap = MissSummary {
        frames: s.frames.swap(0, Relaxed),
        ran: s.ran.swap(0, Relaxed),
        layers: s.layers.swap(0, Relaxed),
        water: s.water.swap(0, Relaxed),
        not_ready: s.not_ready.swap(0, Relaxed),
        missing_depth: s.missing_depth.swap(0, Relaxed),
        missing_image: s.missing_image.swap(0, Relaxed),
    };
    tracing::info!("{}", format_miss_summary(spec, now.duration_since(since).as_secs_f32(), snap));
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
    let spec = specular();
    let rhold = reflect_hold();
    let diffuse_set = set();
    let diffuse_floor = match diffuse_set {
        Set::Estimate(_, least) => least,
        Set::Constant(level, _) => level,
        Set::Off => 0.0,
    };
    let need_room_mask = spec.is_some_and(|s| s.room) || rhold.is_some_and(|r| r.room);
    let resolve_mask_only = role == Role::Resolve
        && diffuse_set == Set::Off
        && need_room_mask
        && views.stencil.is_some();
    let (level, constant, around, least) = match (role, diffuse_set, spec, rhold) {
        (Role::Miss, _, Some(s), _) => (s.share, s.sky, 0.0f32, 0.0f32),
        (Role::Miss, _, None, _) => return false,
        (Role::History, _, _, Some(r)) => (r.cap, r.floor, 0.0f32, 0.0f32),
        (Role::History, _, _, None) => return false,
        (Role::Radiance, Set::Off, Some(_), _) | (Role::Radiance, Set::Off, _, Some(_)) => (0.0, 0.0, 0.0, 0.0),
        (Role::Resolve, Set::Off, _, _) if resolve_mask_only => (0.0, 0.0, 0.0, 0.0),
        (_, Set::Off, _, _) => return false,
        (_, Set::Estimate(level, least), _, _) => (level, 0.0f32, 0.0f32, least),
        (_, Set::Constant(level, around), _, _) => (0.0, level, around, 0.0f32),
    };
    let needs_kept = role == Role::Miss || role == Role::History || role == Role::Air || constant == 0.0;
    if role != Role::Radiance && !resolve_mask_only && needs_kept && !KEPT.load(Ordering::Relaxed) {
        if role == Role::Miss {
            note_miss(MissNote::NotReady);
        }
        return false;
    }
    if role == Role::Air && air() == 0.0 {
        return false;
    }
    let kc = key_config();
    let hold = room_hold();
    let [outside_level, outside_least] = if matches!(role, Role::Resolve | Role::Air) {
        outside()
    } else {
        [0.0, 0.0]
    };
    let outdoors = role == Role::Resolve && outside_level > 0.0 && views.stencil.is_some();
    let measure_rooms =
        ((kc.key > 0.0 && kc.words.room) || outdoors || hold > 0.0 || need_room_mask) && views.stencil.is_some();
    static SAID: Mutex<(u32, u8)> = Mutex::new((0, 0));
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        let role_bit = 1u8 << (role as u8);
        if said.0 < 8 || (said.1 & role_bit) == 0 {
            said.0 += 1;
            said.1 |= role_bit;
            tracing::info!(
                ?role,
                size = ?views.size,
                depth_size = ?views.depth_size,
                depth_encoding = ?views.depth_encoding,
                level,
                constant,
                least,
                outside_level,
                outside_least,
                day = ?day(),
                key = kc.key,
                stencil = views.stencil.is_some(),
                "a stand-in for the indirect light"
            );
        }
    }
    list.keep(&pass.cells);
    list.keep(&pass.points);
    let [strength, radius] = shade();
    let near = match views.depth_encoding {
        DepthEncoding::ReverseZ => 0.1f32,
        DepthEncoding::LinearMeters => -1.0f32,
    };
    let floats = [level, constant, strength, radius, near, 0.45];
    let mut words = [0u32; WORDS];
    for (to, v) in words.iter_mut().zip(floats) {
        *to = v.to_bits();
    }
    words[6] = views.depth_size[0];
    words[7] = views.depth_size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = most().to_bits();
    words[10] = air().to_bits();
    words[11] = if once() { 1.0f32 } else { 0.0 }.to_bits();
    words[12] = if scrub_violet() { 1.0f32 } else { 0.0 }.to_bits();
    words[13] = if clean() { 1.0f32 } else { 0.0 }.to_bits();
    words[14] = shoulder().to_bits();
    words[15] = around.to_bits();
    words[16] = lamps().to_bits();
    words[17] = if full_cells() { 1.0f32 } else { 0.0 }.to_bits();
    words[18] = least.to_bits();
    words[19] = kc.key.to_bits();
    words[20] = kc.most_gain.to_bits();
    words[21] = if kc.words.inside && views.stencil.is_some() { 1.0f32 } else { 0.0 }.to_bits();
    words[22] = if kc.words.air { 1.0f32 } else { 0.0 }.to_bits();
    words[23] = if kc.words.geo { 1.0f32 } else { 0.0 }.to_bits();
    words[24] = if kc.words.tint { 0.6f32 } else { 0.0 }.to_bits();
    words[25] = if kc.key > 0.0 && kc.words.room { 1.0f32 } else { 0.0 }.to_bits();
    words[26] = outside_level.to_bits();
    words[27] = outside_least.to_bits();
    words[28] = if views.stencil.is_some() { 1.0f32 } else { 0.0 }.to_bits();
    words[29] = hold.to_bits();
    let room_flag = match role {
        Role::History => rhold.is_some_and(|r| r.room),
        _ => spec.is_some_and(|s| s.room),
    };
    words[30] = if room_flag { 1.0f32 } else { 0.0 }.to_bits();
    words[31] = diffuse_floor.to_bits();
    // (VICTORY_AMBIENT_DAY) Outside rooms only: `raise` reads these with
    // `outdoors`, which needs VICTORY_AMBIENT_OUTSIDE and the stencil plane.
    let d = day();
    words[32] = d.from.to_bits();
    words[33] = d.to.to_bits();
    words[34] = if d.geo { 1.0f32 } else { 0.0 }.to_bits();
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
        if let Some(stencil) = views.stencil.or(views.depth) {
            l.SetComputeRootDescriptorTable(5, stencil);
        }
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
                if kc.key > 0.0 || outside()[0] > 0.0 || hold > 0.0 {
                    report_mean(list, pass);
                }
            }
            Role::Air => run(&pass.air, views.size[0].div_ceil(8), views.size[1].div_ceil(8), views.slices.div_ceil(2)),
            Role::Resolve => {
                if resolve_mask_only {
                    run(&pass.inside, 1, 1, 1);
                } else {
                    if constant == 0.0 || air() > 0.0 || outdoors {
                        run(&pass.place, 8, 9, 1);
                        run(&pass.gather, 20, 45, 1);
                    }
                    if measure_rooms {
                        run(&pass.inside, 1, 1, 1);
                    }
                    run(&pass.raise, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
                }
            }
            Role::Miss => {
                run(&pass.place, 8, 9, 1);
                run(&pass.gather, 20, 45, 1);
                run(&pass.reflect, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
            Role::History => {
                run(&pass.history, views.size[0].div_ceil(8), views.size[1].div_ceil(8), 1);
            }
        }
    }
    list.end_meter_deferred(timed);
    true
}

/// Every 5 s (when `VICTORY_AMBIENT_KEY` or `VICTORY_AMBIENT_OUTSIDE` is on):
/// logs the slow mean / room measures from the previous copy and records a new
/// copy into `pass.readback` (`vi-br-port 783b2e11`, `249c9b57`).
#[cfg(windows)]
fn report_mean(list: &HostList, pass: &Pass) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static COPIED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed().as_secs_f32() < 5.0) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    if COPIED.load(Relaxed) {
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy was recorded >=5 s ago and has run; 80 bytes mapped.
        unsafe {
            if pass.readback.Map(0, None, Some(&mut data)).is_ok() {
                let m = std::slice::from_raw_parts(data.cast::<f32>(), 20).to_vec();
                pass.readback.Unmap(0, None);
                let luma_val = luma([m[0], m[1], m[2]]);
                let kc = key_config();
                let geo = m[4];
                let (room_geo, room_share, room_mean, room_seen) = (m[8], m[10], m[12], m[11] > 0.0);
                let room_rgb = [m[16], m[17], m[18]];
                let measured = match (kc.words.room, kc.words.geo) {
                    (true, true) => room_geo,
                    (true, false) => room_mean,
                    (false, true) => geo,
                    (false, false) => luma_val,
                };
                let valid = if kc.words.room { room_seen } else { m[3] > 0.0 };
                let gain = if valid { key_gain(kc.key, kc.most_gain, measured) } else { 1.0 };
                let air_gain = if kc.words.room {
                    whole_gain(gain, if room_seen { room_share } else { 0.0 })
                } else {
                    gain
                };
                // (VICTORY_AMBIENT_DAY: how much of the title's own light
                // texels outside rooms keep.)
                let d = day();
                let day = day_share(if d.geo { geo } else { luma_val }, d);
                tracing::info!(
                    mean = ?[m[0], m[1], m[2]],
                    luma = luma_val,
                    geo,
                    key = kc.key,
                    gain,
                    air_gain,
                    room_share,
                    room_geo,
                    room_mean,
                    room_rgb = ?room_rgb,
                    day,
                    inside_only = kc.words.inside,
                    air_hold = kc.words.air,
                    by_geo = kc.words.geo,
                    by_room = kc.words.room,
                    "the indirect light's stand-in: slow mean of the light around and the key's gain"
                );
            }
        }
    }
    list.keep(&pass.readback);
    let l = &list.list;
    // SAFETY: an open list; `pass.cells` is in UAV state and `pass.readback`
    // stays COPY_DEST.
    unsafe {
        l.ResourceBarrier(&[crate::host::transition(
            &pass.cells,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.CopyBufferRegion(&pass.readback, 0, &pass.cells, CELLS * 16, 16);
        l.CopyBufferRegion(&pass.readback, 16, &pass.cells, (2 * CELLS + 1) * 16, 16);
        // INSIDE (2*CELLS+3), INSIDE_MEAN (2*CELLS+4), ROOM_RGB (2*CELLS+5).
        l.CopyBufferRegion(&pass.readback, 32, &pass.cells, (2 * CELLS + 3) * 16, 48);
        l.ResourceBarrier(&[crate::host::transition(
            &pass.cells,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )]);
    }
    COPIED.store(true, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        assert_eq!(parse(""), Set::Off);
        assert_eq!(parse("off"), Set::Off);
        assert_eq!(parse("0"), Set::Off);
        assert_eq!(parse("0.8"), Set::Estimate(0.8, 0.0));
        assert_eq!(parse("estimate:0.8:0.1"), Set::Estimate(0.8, 0.1));
        assert_eq!(parse("estimate:x:0.1"), Set::Off);
        assert_eq!(parse("constant:0.3"), Set::Constant(0.3, 0.0));
        assert_eq!(parse("constant:0.1:0.5"), Set::Constant(0.1, 0.5));
        assert_eq!(parse("constant:0.1:x"), Set::Constant(0.1, 0.0));
        assert_eq!(parse("constant:nan"), Set::Off);
        assert_eq!(parse_positive("", 4.0), 4.0);
        assert_eq!(parse_positive("0", 4.0), 4.0);
        assert_eq!(parse_positive("2", 4.0), 2.0);
        assert_eq!(parse_positive("1.5", 0.0), 1.5);
        assert_eq!(parse_shade(""), [1.0, 0.6]);
        assert_eq!(parse_shade("0.5, 0.8"), [0.5, 0.8]);
    }

    #[test]
    fn key_and_outside_settings() {
        assert_eq!(parse_key(""), KeyConfig::default());
        assert_eq!(parse_key("off"), KeyConfig::default());
        let plain = parse_key("0.2:8");
        assert_eq!(plain.key, 0.2);
        assert_eq!(plain.most_gain, 8.0);
        assert_eq!(plain.words, KeyWords::default());
        let prison = parse_key("0.2:8:inside:air:geo");
        assert!(prison.words.inside && prison.words.air && prison.words.geo && !prison.words.room);
        // `room` implies `inside`.
        let room = parse_key("0.2:8:room:air:geo:tint");
        assert!(room.words.room && room.words.inside && room.words.air && room.words.geo && room.words.tint);
        // Shorthand `VICTORY_AMBIENT_KEY=room` defaults key=0.2, most_gain=8.0.
        let short = parse_key("room");
        assert_eq!(short.key, 0.2);
        assert_eq!(short.most_gain, 8.0);
        assert!(short.words.room && short.words.inside);
        assert_eq!(key_gain(0.0, 8.0, 0.01), 1.0);
        assert_eq!(key_gain(0.2, 8.0, 0.4), 1.0);
        assert_eq!(key_gain(0.2, 8.0, 0.1), 2.0);
        assert_eq!(key_gain(0.2, 8.0, 0.0002), 8.0);
        assert_eq!(whole_gain(8.0, 0.0), 1.0);
        assert_eq!(whole_gain(8.0, 1.0), 8.0);
        assert_eq!(whole_gain(3.0, 0.5), 2.0);

        assert_eq!(parse_outside(""), [0.0, 0.0]);
        assert_eq!(parse_outside("0"), [0.0, 0.0]);
        assert_eq!(parse_outside("1"), [1.0, 0.0]);
        assert_eq!(parse_outside("1:0.16"), [1.0, 0.16]);
        assert_eq!(parse_outside("x:0.16"), [0.0, 0.0]);
    }

    #[test]
    fn day_settings_and_share() {
        let off = Day::default();
        assert_eq!(parse_day(""), off);
        assert_eq!(parse_day("1"), off);
        assert_eq!(parse_day("2:1"), off);
        assert_eq!(parse_day("x:2"), off);
        assert_eq!(parse_day("0.5:2"), Day { from: 0.5, to: 2.0, geo: false });
        assert_eq!(parse_day("0.15:0.3:geo"), Day { from: 0.15, to: 0.3, geo: true });
        assert_eq!(parse_day(" 0.3 : 0.6 : GEO "), Day { from: 0.3, to: 0.6, geo: true });
        // Unset: the estimate at any hour.
        assert_eq!(day_share(9.0, off), 0.0);
        // Upstream's measures (vi-br-port 61b25179): the opening's street, the
        // diner cutscene, a prison room by night; the boat by day.
        let up = parse_day("0.5:2");
        for night in [0.002, 0.03, 0.12, 0.25, 0.18] {
            assert_eq!(day_share(night, up), 0.0);
        }
        for sun in [2.0, 4.0, 11.0] {
            assert_eq!(day_share(sun, up), 1.0);
        }
        assert!((day_share(1.25, up) - 0.5).abs() < 1e-6);
        // Ours by the log-average (play-20261129-115136, ge-meeyao-next14b-q12-r1):
        // the opening's street 0.005 and the prison's rooms 0.03-0.11 stay on
        // the estimate; the prison yard at sunset 0.31-0.35, the open world
        // 0.3-1.1 and the boat 0.65-2.7 are the title's.
        let geo = parse_day("0.15:0.3:geo");
        for night in [0.005, 0.05, 0.11, 0.15] {
            assert_eq!(day_share(night, geo), 0.0);
        }
        for sun in [0.31, 0.35, 1.1, 2.7] {
            assert_eq!(day_share(sun, geo), 1.0);
        }
    }

    #[test]
    fn day_keeps_the_titles_light_outside() {
        let found = [0.9, 1.6, 1.3];
        let floor = [0.04, 0.039, 0.038];
        // A shade the title lights with the sky: by day it keeps that.
        let was = [0.2, 0.3, 0.45];
        let clean_now = apply_most_cap(was, found, 1.0, true);
        assert_eq!(clean_now, found);
        assert_eq!(day_resolve_pixel(clean_now, was, found, floor, 1.0, 0.0), found);
        let kept = day_resolve_pixel(clean_now, was, found, floor, 1.0, 1.0);
        for i in 0..3 {
            assert!((kept[i] - was[i]).abs() < 1e-5);
        }
        let half = day_resolve_pixel(clean_now, was, found, floor, 1.0, 0.5);
        for i in 0..3 {
            assert!((half[i] - 0.5 * (was[i] + found[i])).abs() < 1e-6);
        }
        // Never under the least light.
        let lit = day_resolve_pixel(clean_now, [0.0; 3], found, floor, 1.0, 1.0);
        for i in 0..3 {
            assert!((lit[i] - floor[i]).abs() < 1e-5);
        }
        // Stale blocks brighter than `most` times the estimate are bounded.
        let block = [20.0, 20.0, 20.0];
        let out = day_resolve_pixel(clean_now, block, found, floor, 1.0, 1.0);
        assert!((luma(out) - luma(found)).abs() < 1e-4);
        let out4 = day_resolve_pixel(clean_now, block, found, floor, 4.0, 1.0);
        assert!((luma(out4) - 4.0 * luma(found)).abs() < 1e-3);
    }

    /// With `VICTORY_AMBIENT_ONCE=1`, `keep` records observed raw luminance in
    /// `cells[i].a` so `VICTORY_AMBIENT_KEY` sees actual room brightness and
    /// settles at the closed-form fixed point `sqrt(albedo * least * key)`
    /// instead of pinning at `most_gain`.
    #[test]
    fn key_with_once_reaches_equilibrium_instead_of_pinning_gain() {
        let (key, most_gain, least, albedo, direct) = (0.18f32, 6.0f32, 0.08f32, 0.5f32, 0.02f32);
        let run_sim = |use_raw_luma: bool| -> (f32, f32) {
            let mut light = direct;
            let mut share = 1.0f32;
            let mut slow_obs = direct;
            let mut slow_once = direct;
            let mut gain = 1.0f32;
            for _ in 0..500 {
                let observed = albedo * light;
                let one_bounce = observed * share;
                slow_obs += (observed - slow_obs) * 0.04;
                slow_once += (one_bounce - slow_once) * 0.04;
                let measured = if use_raw_luma { slow_obs } else { slow_once };
                gain = key_gain(key, most_gain, measured);
                let floor = least * gain;
                let est = 0.8 * slow_once;
                light = direct.max(est.max(floor));
                share = (direct / light.max(1e-6)).clamp(0.0, 1.0);
            }
            (slow_obs, gain)
        };
        let (slow_obs, gain) = run_sim(true);
        let expected_obs = (albedo * least * key).sqrt();
        let expected_gain = key / expected_obs;
        assert!((slow_obs - expected_obs).abs() < 1e-3, "slow_obs={slow_obs}, expected={expected_obs}");
        assert!((gain - expected_gain).abs() < 1e-2, "gain={gain}, expected={expected_gain}");
        assert!(gain > 1.5 && gain < most_gain - 1.0, "gain={gain}");

        // Without raw-luma tracking (`cells[i].a`), `once=1` strips added light
        // from the key meter and pins gain at `most_gain` (over-bright blowout).
        let (_obs_bug, pinned_gain) = run_sim(false);
        assert_eq!(pinned_gain, most_gain);
    }

    #[test]
    fn room_hold_prevents_blackout_when_facing_dark_wall() {
        assert_eq!(parse_room_hold(""), 0.0);
        assert_eq!(parse_room_hold("0"), 0.0);
        assert_eq!(parse_room_hold("0.1"), 0.1);
        assert_eq!(parse_room_hold("2.5"), 1.0);

        // Warm up in a lit room (radiance ~0.25) for 80 frames.
        let lit = [0.30f32, 0.24, 0.18];
        let mut global_mean = lit;
        let mut room_rgb = lit;
        let mut room_obs_luma = luma(lit);
        for _ in 0..80 {
            global_mean = [
                global_mean[0] + (lit[0] - global_mean[0]) * 0.04,
                global_mean[1] + (lit[1] - global_mean[1]) * 0.04,
                global_mean[2] + (lit[2] - global_mean[2]) * 0.04,
            ];
            room_rgb = update_room_rgb(room_rgb, true, lit, 0.95, 0.04, 0.1);
            room_obs_luma += (luma(lit) - room_obs_luma) * 0.04;
        }

        // Now turn directly into a pitch-black wall (screen radiance = 0) for 500 frames.
        let dark_wall = [0.0f32, 0.0, 0.0];
        for frame in 1..=500 {
            global_mean = [
                global_mean[0] + (dark_wall[0] - global_mean[0]) * 0.04,
                global_mean[1] + (dark_wall[1] - global_mean[1]) * 0.04,
                global_mean[2] + (dark_wall[2] - global_mean[2]) * 0.04,
            ];
            room_rgb = update_room_rgb(room_rgb, true, dark_wall, 0.98, 0.04, 0.1);
            let gain = key_gain(0.18, 6.0, room_obs_luma);
            let old_est = room_keyed_estimate(dark_wall, global_mean, room_rgb, true, 0.8, 1.0, 0.0, 1.0, 0.0);
            let new_est = room_keyed_estimate(dark_wall, global_mean, room_rgb, true, 0.8, 1.0, 0.08, gain, 0.1);
            // Update observed luma from a dark wall (albedo 0.4) lit by our stand-in.
            room_obs_luma += (0.4 * luma(new_est) - room_obs_luma) * 0.04;

            if frame == 1 {
                // Old estimate collapses immediately by 80% on frame 1; new holds strong.
                assert!(luma(old_est) < 0.05, "frame 1 old={old_est:?}");
                assert!(luma(new_est) > 0.14, "frame 1 new={new_est:?}");
            }
            if frame == 50 {
                assert!(luma(old_est) < 0.01, "frame 50 old={old_est:?}");
                assert!(luma(new_est) > 0.12, "frame 50 new={new_est:?}");
            }
            // Never collapses to black even after staring at a dark wall for 500 frames.
            assert!(luma(new_est) >= 0.08, "frame {frame}: new_est collapsed to {new_est:?}");
        }

        // Outdoor pixels (is_inside = false) stay unaffected by room_hold & room gain.
        let outdoor_night = [0.01f32, 0.012, 0.02];
        let out_est = room_keyed_estimate(outdoor_night, outdoor_night, lit, false, 0.8, 1.0, 0.0, 1.0, 0.1);
        assert!((luma(out_est) - 0.8 * luma(outdoor_night)).abs() < 1e-4);

        // A tiny doorway sliver (share=0.01) barely moves an established room memory.
        let moved = update_room_rgb(lit, true, dark_wall, 0.01, 0.04, 0.1);
        assert!(luma(moved) > 0.999 * luma(lit));
    }

    #[test]
    fn lift_to_floor_is_continuous_and_noise_free() {
        let floor = [0.10f32, 0.098, 0.094];
        // At pure black, equals floor_light exactly (no noise amplification).
        assert_eq!(lift_to_floor([0.0, 0.0, 0.0], floor), floor);
        // Above floor, returns found unchanged.
        let bright = [0.3, 0.2, 0.4];
        assert_eq!(lift_to_floor(bright, floor), bright);
        // Continuous across the threshold (zero jump / banding).
        let just_below = [0.06f32, 0.095, 0.14]; // luma ~0.0908 < 0.0977
        let scale_edge = (luma(floor) * 0.999) / luma(just_below);
        let near_edge = [just_below[0] * scale_edge, just_below[1] * scale_edge, just_below[2] * scale_edge];
        let lifted = lift_to_floor(near_edge, floor);
        for c in 0..3 {
            assert!((lifted[c] - near_edge[c]).abs() < 5e-4, "discontinuity at ch {c}: {lifted:?} vs {near_edge:?}");
        }
        // Everywhere below floor, luminance is held at floor luminance.
        let mid = [0.02, 0.04, 0.06];
        let lifted_mid = lift_to_floor(mid, floor);
        assert!((luma(lifted_mid) - luma(floor)).abs() < 1e-4);
    }

    #[test]
    fn roles_by_name() {
        assert_eq!(role(b"..CS_ScreenProbes_TemporalResolve_a911b49c_Wrapped.."), Some(Role::Resolve));
        assert_eq!(role(b"..CS_CacheScreenSpaceRadiance_eed2fc35.."), Some(Role::Radiance));
        assert_eq!(role(b"CS_AccumulateLocalLightInscatteringVolume_7e2f5eef"), Some(Role::Air));
        assert_eq!(role(b"..CS_RayMiss_de6b91a6_Wrapped.."), Some(Role::Miss));
        assert_eq!(role(b"..CS_RayMiss_Volumetrics_3c5d8c00_Wrapped.."), None);
        assert_eq!(role(b"..CS_ScreenProbe_RayMiss_80a88544_Wrapped.."), None);
        assert_eq!(role(b"..CS_UpdateHistory_e877ef6e_Wrapped.."), Some(Role::History));
        assert_eq!(role(b"CS_TemporalResolve"), None);
    }

    #[test]
    fn reflect_history_hold_clamps_indoor_glare_and_keeps_highlights_and_outdoors() {
        assert_eq!(parse_reflect_hold(""), None);
        assert_eq!(parse_reflect_hold("0"), None);
        assert_eq!(parse_reflect_hold("0.5"), Some(ReflectHold { cap: 0.5, floor: 0.0, room: false }));
        assert_eq!(parse_reflect_hold("2.5,room"), Some(ReflectHold { cap: 2.5, floor: 0.0, room: true }));
        assert_eq!(parse_reflect_hold("2.0,0.2,room"), Some(ReflectHold { cap: 2.0, floor: 0.2, room: true }));

        let hold = ReflectHold { cap: 2.0, floor: 0.1, room: true };
        let room_rgb = [0.18f32, 0.16, 0.14];
        let glare = [12.0f32, 16.0, 22.0];

        // Indoors: blazing sky/denoiser glare is clamped to 2x room luma, preserving hue ratio.
        let (clamped, wrote) = hold_history_pixel(glare, [0.02; 3], room_rgb, 1.0, hold, 0.08, 1.5, 0.1);
        assert!(wrote);
        assert!((luma(clamped) - 2.0 * luma(room_rgb)).abs() < 1e-4);
        assert!((clamped[2] / clamped[0] - glare[2] / glare[0]).abs() < 1e-4);

        // Indoors: normal SSR highlight within [floor, cap] is left untouched (no rewrite drift).
        let ok = [0.22f32, 0.20, 0.18];
        let (kept, wrote) = hold_history_pixel(ok, [0.02; 3], room_rgb, 1.0, hold, 0.08, 1.5, 0.1);
        assert!(!wrote);
        assert_eq!(kept, ok);

        // Outdoors under `,room`: untouched even when bright.
        let (out, wrote) = hold_history_pixel(glare, [0.02; 3], room_rgb, 0.0, hold, 0.08, 1.5, 0.1);
        assert!(!wrote);
        assert_eq!(out, glare);

        // NaN/Inf in reflection history is scrubbed cleanly.
        let (scrubbed, wrote) = hold_history_pixel([f32::NAN, 1.0, f32::INFINITY], [0.05; 3], room_rgb, 1.0, hold, 0.08, 1.0, 0.1);
        assert!(wrote);
        assert!(scrubbed.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn specular_settings_and_indoor_miss_resolution() {
        assert_eq!(parse_specular(""), None);
        assert_eq!(parse_specular("0"), None);
        assert_eq!(parse_specular("off"), None);
        assert_eq!(parse_specular("1"), Some(Specular { share: 1.0, sky: 0.0, room: false }));
        assert_eq!(parse_specular("0.6, 0.25"), Some(Specular { share: 0.6, sky: 0.25, room: false }));
        assert_eq!(parse_specular("0.6,7"), Some(Specular { share: 0.6, sky: 1.0, room: false }));
        assert_eq!(parse_specular("1,0,room"), Some(Specular { share: 1.0, sky: 0.0, room: true }));
        assert_eq!(parse_specular("0.8:room"), Some(Specular { share: 0.8, sky: 0.0, room: true }));

        let sky_glare = [12.0f32, 18.0, 26.0];
        let room_rgb = [0.16f32, 0.14, 0.12];
        let spec_room = Specular { share: 1.0, sky: 0.0, room: true };

        // Indoor SSR miss facing a dark wall: replaces blazing sky glare (luma ~17)
        // with room-keyed estimate (never sky glare, never pitch black).
        let indoor_miss = specular_miss_resolve(
            sky_glare,
            [0.0, 0.0, 0.0],
            [0.02, 0.02, 0.02],
            room_rgb,
            1.0,
            spec_room,
            0.08,
            2.0,
            0.1,
        );
        assert!(luma(indoor_miss) < 0.5, "sky glare leaked indoors: {indoor_miss:?}");
        assert!(luma(indoor_miss) >= 0.14, "indoor reflection went too dark: {indoor_miss:?}");

        // Outdoor pixel under `,room` keeps the title's sky-cube reflection.
        let outdoor_miss = specular_miss_resolve(
            sky_glare,
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            room_rgb,
            0.0,
            spec_room,
            0.08,
            2.0,
            0.1,
        );
        assert_eq!(outdoor_miss, sky_glare);

        // Non-finite sky input is scrubbed cleanly.
        let nan_out = specular_miss_resolve(
            [f32::NAN, f32::INFINITY, 1.0],
            [0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1],
            room_rgb,
            1.0,
            spec_room,
            0.08,
            1.0,
            0.1,
        );
        assert!(nan_out.iter().all(|v| v.is_finite() && *v >= 0.0));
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

    #[test]
    fn miss_depth_selects_2x_reverse_z_or_1x_linear_and_rejects_dummies() {
        let cand = |slot, offset_dwords, width, height, format| MissDepthCandidate {
            slot,
            offset_dwords,
            width,
            height,
            format,
            is_tex2d: true,
            is_stencil: false,
        };

        // Exact Series S scale 0.667 CS_RayMiss_de6b91a6 table (`ge-meeyao-ambient-walk-r1`):
        // Srv(0,1000) is a 1x1 f28 dummy; Srv(1,88) is 640x360 f42 (packed normal);
        // Srv(1,96) is 640x360 f41 (half-res linear depth in metres).
        let series_s = [
            cand(0, 608, 1, 1, 28),
            cand(0, 1000, 1, 1, 28),
            cand(1, 88, 640, 360, 42),
            cand(1, 96, 640, 360, 41),
        ];
        assert_eq!(
            select_miss_depth(&series_s, (640, 360)),
            Some((3, DepthEncoding::LinearMeters))
        );

        // Series X / water where full-res 2x depth is bound alongside half-res Srv(1,96):
        // prefers 2x MISS_DEPTH (0,1000) as hardware reverse-Z (tolerates +/-1 odd width).
        let series_x = [
            cand(0, 1000, 1281, 720, 40),
            cand(1, 96, 640, 360, 41),
        ];
        assert_eq!(
            select_miss_depth(&series_x, (640, 360)),
            Some((0, DepthEncoding::ReverseZ))
        );

        // Stencil plane at MISS_DEPTH is skipped in favor of 1x half-res linear depth.
        let mut stencil_2x = cand(0, 1000, 1280, 720, 19);
        stencil_2x.is_stencil = true;
        let fallback = [stencil_2x, cand(1, 96, 640, 360, 41)];
        assert_eq!(
            select_miss_depth(&fallback, (640, 360)),
            Some((1, DepthEncoding::LinearMeters))
        );

        // 1x hardware depth format (D32_FLOAT / R32_TYPELESS) stays ReverseZ.
        let hw_1x = [cand(1, 96, 640, 360, 39)];
        assert_eq!(
            select_miss_depth(&hw_1x, (640, 360)),
            Some((0, DepthEncoding::ReverseZ))
        );

        // Non-Texture2D, wrong format, or wrong dimensions are rejected.
        let mut tex1d = cand(1, 96, 640, 360, 41);
        tex1d.is_tex2d = false;
        let bad = [
            tex1d,
            cand(0, 1000, 1, 1, 41),
            cand(0, 500, 320, 180, 41),
            cand(1, 88, 640, 360, 42),
            cand(1, 96, 640, 360, 28),
        ];
        assert_eq!(select_miss_depth(&bad, (640, 360)), None);
    }

    #[test]
    fn depth_decoding_matches_reverse_z_and_linear_meters_sky_test() {
        // Reverse-Z: smaller hardware d is farther; d=0 is sky (>=999.0).
        let near_rz = decode_depth_z(0.05, 0.1, DepthEncoding::ReverseZ);
        let far_rz = decode_depth_z(0.005, 0.1, DepthEncoding::ReverseZ);
        assert!((near_rz - 2.0).abs() < 1e-4);
        assert!((far_rz - 20.0).abs() < 1e-4);
        assert!(far_rz > near_rz);
        assert!(decode_depth_z(0.0, 0.1, DepthEncoding::ReverseZ) >= 999.0);

        // Linear metres (`CS_RayMiss` Srv(1,96)): larger |d| is farther, either sign;
        // ~0 (incl. the 0x0000ffff denormal), >=1000, NaN/Inf are sky.
        let near_lin = decode_depth_z(2.0, -1.0, DepthEncoding::LinearMeters);
        let far_lin = decode_depth_z(20.0, -1.0, DepthEncoding::LinearMeters);
        assert_eq!(near_lin, 2.0);
        assert_eq!(far_lin, 20.0);
        assert!(far_lin > near_lin);
        assert_eq!(decode_depth_z(-20.0, -1.0, DepthEncoding::LinearMeters), 20.0);
        for sky in [0.0f32, -0.0, f32::from_bits(0xffff), 1000.0, -1e7, 1e7, f32::NAN, f32::INFINITY] {
            assert!(
                decode_depth_z(sky, -1.0, DepthEncoding::LinearMeters) >= 999.0,
                "linear sky={sky} must trigger sky skip"
            );
        }
    }

    #[test]
    fn miss_summary_splits_missing_depth_and_image_from_not_ready() {
        let spec = Specular { share: 1.0, sky: 0.0, room: true };
        let line = format_miss_summary(
            spec,
            10.0,
            MissSummary {
                frames: 95,
                ran: 190,
                layers: 1,
                water: 4,
                not_ready: 2,
                missing_depth: 7,
                missing_image: 3,
            },
        );
        assert!(line.contains("VICTORY_AMBIENT_SPECULAR=1,0,room"), "{line}");
        assert!(line.contains("95 frames, 190 dispatches of CS_RayMiss followed (surfaces: opaque)"), "{line}");
        assert!(line.contains("4 of water or the alpha layer, 2 before a frame's light was kept, 7 missing depth, and 3 missing image"), "{line}");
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
