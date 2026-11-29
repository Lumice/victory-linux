//! DXIL emission (decision 0003, step 3): a console vertex, pixel, compute
//! or mesh shader as a PC DXIL container (SM 6.6) that host D3D12 accepts.
//! Compute shaders keep the console's thread-group size; one that depends
//! on the lane layout (cross-lane operations) declares the console's wave
//! size (`WaveSize`), so the host device must support it. On a host of
//! 32-lane waves, a wave64 program that no form in 32-lane waves gives as
//! the console runs it takes the paired form instead (`paired`): a host
//! wave for each console wave, two console lanes a thread, half the threads.
//!
//! What the host binds for a translated shader ([`HostShader`]):
//!
//! * **User data** at `b0, space 0` (32-bit root constants or a constant
//!   buffer, per stage): dword `index` holds a root parameter's value, as
//!   [`UserData`] lists. A root-constant dword is the constant. A
//!   descriptor table is the byte offset of its first descriptor in its
//!   heap: the descriptor index times 32 for CBV/SRV/UAV tables, times 16
//!   for sampler tables (the console's descriptor sizes; the code adds
//!   offsets in those units). The heap bases of dynamic resources are 0
//!   and not listed.
//! * **Descriptors** through SM 6.6 `ResourceDescriptorHeap[]` and
//!   `SamplerDescriptorHeap[]`, at the index the console address gives, so
//!   the host heaps keep the title's descriptor order. The root signature
//!   needs `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and
//!   `SAMPLER_HEAP_DIRECTLY_INDEXED`.
//! * **Immediate samplers** as static samplers `s<n>, space 0`, `n` the
//!   position in [`HostShader::samplers`] (the console sampler words) and
//!   [`HostShader::static_samplers`] (the same decoded into a D3D12 static
//!   sampler description). Comparison sampling (added 2026-11-23): an
//!   immediate sampler it uses has a comparison filter there (bit 0x80);
//!   a heap sampler it uses must be a comparison sampler on the host.
//! * **Root CBVs and root SRVs** (raw buffers) as root descriptors
//!   `b<i>` / `t<i>` in [`ROOT_CBV_SPACE`], `i` the title's root parameter
//!   index ([`HostShader::root_cbvs`], [`HostShader::root_srvs`]); the
//!   address the title sets is the buffer's.
//! * **Vertex fetch** (added 2026-11-23). The title's mesh and
//!   vertex programs fetch vertices themselves with typed-format loads
//!   (`tbuffer_load_format_*`): the format (8_8_8_8 unorm, 16_16 snorm,
//!   2_10_10_10 unorm, 8_8_8_8 and 16_16_16_16 uint...) is in the
//!   instruction, so the translation reads raw bytes and converts them
//!   itself. Their descriptors are built around a root SRV (stride 1, no
//!   record limit): the host binds the root SRV `t<slot>` above with the
//!   address the title sets, nothing more. The vertex index, the stride
//!   and the attribute offset are the shader's own arithmetic on data in
//!   that buffer (per-stream headers), not descriptor fields.
//! * **Buffer views in the heap** are declared by how the shader reads
//!   them: raw (ByteAddressBuffer) for dword loads and stores, atomics and
//!   typed-format loads without an index; structured with the used-resource
//!   entry's stride when indexed; typed with four 32-bit float channels for
//!   `buffer_load_format_*` and `buffer_store_format_*`. The host's view at
//!   that index must be of that kind and start at the console descriptor's
//!   base address (raw: `R32_TYPELESS` with the raw flag), whatever kind the
//!   title's view description says. Typed-format loads from heap
//!   descriptors (1,024 world compute programs, ray-tracing material
//!   resolves) read raw views this way.
//!
//! * **Texture atomics** use a scalar integer UAV. The host binds R32_UINT
//!   for 32-bit operations and R32G32_UINT for 64-bit operations. The latter
//!   require SM 6.6 atomic support on typed and descriptor-heap resources.
//!
//! Entry points: [`translate`] (container bytes as the title passes them
//! at pipeline creation → [`HostShader`]), [`emit`] (the same with the
//! earlier stages already run). The root constants of each stage must
//! cover [`HostShader::user_data_dwords`]. Stability: these types and the
//! binding scheme are what pipeline creation builds on; changes are
//! announced.
//! * **Signatures** as the console container has them (same semantics,
//!   registers and masks), so the input layout and stage linking are the
//!   title's; pixel outputs are plain 32-bit values.
//! * **Mesh shaders** ([`HwStage::Ms`], `ms_6_6`): user data and
//!   descriptors as above (the root constants visible to the mesh stage);
//!   the pipeline is a mesh pipeline (pipeline-state stream, no input
//!   layout) with the title's pixel shader. The thread group is the
//!   console's in lanes (`[numthreads]` in the DXIL), the vertex and
//!   primitive maxima its own, triangles only, no wave size required. The
//!   console numbers groups in x only: the draw path passes the title's
//!   count as `DispatchMesh(x, 1, 1)`. Per-primitive outputs (`PSG1`) are
//!   the console's, without `SV_PrimitiveID` and `SV_CullPrimitive` (the
//!   console never exports them).
//! * **Rectangle lists** ([`rect_list_gs`], `gs_6_6`): the console draws a
//!   rectangle from three vertices; the host has no such topology. A
//!   pipeline the title makes for rectangles (topology type 19) gets a
//!   geometry shader of ours between the translated vertex and pixel
//!   shaders and draws triangle lists with the title's own vertex counts.
//!   It binds nothing.

mod bitcode;
mod container;
#[cfg(test)]
mod desc_table_tests;
#[cfg(all(test, windows))]
mod descriptor_tests;
#[cfg(all(test, windows))]
mod diff_tests;
#[cfg(all(test, windows))]
mod intersect_tests;
#[cfg(all(windows, any(test, feature = "host")))]
pub mod host;
mod idiom;
mod link;
mod lower;
#[cfg(test)]
mod loop_limit_tests;
mod own_bits;
#[cfg(test)]
mod paired_sync_tests;
mod rect;
mod sampler;
mod shader;
mod threading;
#[cfg(windows)]
pub mod validator;
#[cfg(all(test, windows))]
mod valu_tests;
#[cfg(all(test, windows))]
mod waterfall_tests;
#[cfg(all(test, windows))]
mod wave64_tests;
#[cfg(all(test, windows))]
mod folded_tests;
mod wave;

use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, RootType};
use crate::{ShaderError, io, ir, resource, structure};

pub use bitcode::census;
pub use link::{link_mesh, mesh_fits};
pub use sampler::StaticSampler;
pub use lower::set_host_max_wave;
pub use rect::rect_list_gs;
pub use shader::{
    LAUNCH_SPACE, MEMORY_FAULTS, MEMORY_NOTES, MEMORY_PAGES, ROOT_CBV_SPACE, SAMPLER_SPACE, SLOT_FAULTS, SLOT_MEMORY,
    SLOT_STRIDES, SLOT_STRIDES_COUNT, USER_DATA_SPACE, USER_DISPATCH_SPREAD, USER_DISPATCH_THREADS, USER_MEMORY_BASE, USER_ROOT_ADDRESS,
    USER_VIEW_ADDRESS, USER_VIEW_BIAS, mesh_payload_bytes, set_view_heap_limit, view_heap_limit,
};

/// The loop limit without an override: 2^20.
pub const DEFAULT_LOOP_LIMIT: u32 = lower::LOOP_LIMIT;

/// The iteration count after which a translated loop is left, per lane and
/// per entry into the loop: [`DEFAULT_LOOP_LIMIT`].
///
/// With the `diagnostics` feature, `VICTORY_SHADER_LOOP_LIMIT` (decimal or
/// `0x` hex, at least 1) sets it instead. A loop that hits the limit in
/// every lane of a full-screen pass still runs for seconds (2^20 times a
/// 4K screen is about 10^13 iterations); a much lower limit shows whether
/// such loops are what makes a frame slow. The value is part of the
/// translation, so the shader cache must key on it (`victory-gpu`'s does).
pub fn loop_limit() -> u32 {
    static LIMIT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        if cfg!(feature = "diagnostics") {
            parse_loop_limit(std::env::var("VICTORY_SHADER_LOOP_LIMIT").ok().as_deref())
        } else {
            lower::LOOP_LIMIT
        }
    })
}

/// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER` of a console pixel program: the
/// depth and stencil tests (and the depth write) run before the program, as
/// HLSL's `[earlydepthstencil]` asks.
pub(crate) const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
/// `DB_SHADER_CONTROL`'s Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE and
/// STENCIL_OP_VAL_EXPORT_ENABLE: the program writes depth or stencil.
const DEPTH_STENCIL_EXPORT: u32 = 0b111;

#[cfg(test)]
thread_local! {
    /// [`early_depth`] for the tests of one thread.
    static EARLY_DEPTH_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_EARLY_DEPTH=1` (opt-in, off by default): a pixel program whose
/// console code tests depth and stencil before it runs
/// ([`DEPTH_BEFORE_SHADER`]) gets D3D12's early depth-stencil test too
/// (DXIL shader flag ForceEarlyDepthStencil). Without it the host tests after
/// the program wherever the program writes to unordered views or discards, so
/// glass behind opaque character hair can write its depth/motion into the
/// transparent depth/velocity buffer read by later passes.
pub fn early_depth() -> bool {
    #[cfg(test)]
    if let Some(on) = EARLY_DEPTH_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EARLY_DEPTH").is_some_and(|v| v == "1"))
}

/// What a pixel program gets of its console code's early depth test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EarlyDepth {
    /// The console tests after the program (or it is no pixel program).
    NotAsked,
    /// D3D12's early test ([`early_depth`] on).
    Given,
    /// The late test: [`early_depth`] is off.
    Off,
    /// The late test: the program writes depth or stencil, which the early
    /// test would not take.
    Exports,
}

/// [`EarlyDepth`] of a pixel program with `db_shader_control` and these
/// outputs, with [`early_depth`] `on`. Pure, for testing.
pub(crate) fn early_depth_of(
    db_shader_control: u32,
    outputs: &[container::SigElement],
    on: bool,
) -> EarlyDepth {
    if db_shader_control & DEPTH_BEFORE_SHADER == 0 {
        EarlyDepth::NotAsked
    } else if db_shader_control & DEPTH_STENCIL_EXPORT != 0
        // SV_Depth, SV_DepthLessEqual, SV_DepthGreaterEqual, SV_StencilRef.
        || outputs.iter().any(|o| (17..=20).contains(&o.kind))
    {
        EarlyDepth::Exports
    } else if on {
        EarlyDepth::Given
    } else {
        EarlyDepth::Off
    }
}

static EARLY_DEPTH_COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Pixel programs translated since the start whose console code tests depth
/// before them ([`early_depth`]): given D3D12's early test, left with the
/// late one because the switch is off, left with it because they write depth
/// or stencil.
pub fn early_depth_counts() -> [u64; 3] {
    EARLY_DEPTH_COUNTS
        .each_ref()
        .map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
thread_local! {
    /// [`sdwa_sext`] for the tests of one thread.
    static SDWA_SEXT_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_SDWA_SEXT=1` (opt-in, off by default): fixes SDWA 16-bit
/// destination handling (upstream VIctory #3124, fxceless 58de9bf4) so
/// `dst_sel=WORD_0` with `dst_unused=UNUSED_SEXT` (1) copies bit 15 upward
/// into bits 31..16 instead of zero-padding, and rejects reserved
/// `dst_unused=3`.
pub fn sdwa_sext() -> bool {
    #[cfg(test)]
    if let Some(on) = SDWA_SEXT_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SDWA_SEXT").is_some_and(|v| v == "1"))
}

#[cfg(test)]
pub(crate) fn with_sdwa_sext<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = SDWA_SEXT_FOR_TESTS.replace(Some(on));
    let r = f();
    SDWA_SEXT_FOR_TESTS.set(prev);
    r
}

/// `VICTORY_UINT_ATOMIC_VIEWS=1` (opt-in, off by default; needs
/// `VICTORY_DESC_TABLE=1`): the table places of typed buffer UAVs that a
/// program changes with typed atomics are reported in
/// [`HostShader::uint_views`], and every typed access there moves 32-bit
/// integers. The host makes those draws' tables afresh with the title's
/// R32_UINT/SINT view kept as it is (the title's own slot keeps its R32_FLOAT
/// view for every other program).
///
/// Part of the translation: the switch scan in `build.rs` hashes
/// `VICTORY_UINT_ATOMIC_VIEWS` into [`translation_fingerprint`].
pub fn uint_atomic_views() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_UINT_ATOMIC_VIEWS.get() {
        return on && desc_table();
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UINT_ATOMIC_VIEWS").is_some_and(|v| v == "1"))
        && desc_table()
}

#[cfg(test)]
thread_local! {
    static TEST_UINT_ATOMIC_VIEWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`uint_atomic_views`] forced to `on` (tests).
#[cfg(test)]
pub(crate) fn with_uint_atomic_views<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_UINT_ATOMIC_VIEWS.replace(Some(on));
    let r = f();
    TEST_UINT_ATOMIC_VIEWS.set(prev);
    r
}

#[cfg(test)]
thread_local! {
    /// [`half_views`] for the tests of one thread.
    static HALF_VIEWS_FOR_TESTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_HALF_VIEWS=1` (opt-in, off by default; fxceless 58de9bf4 / PR #927):
/// typed buffer accesses that move 16-bit channels (`d16` or whole-dword format
/// loads read only as halves) at fixed table slots use unsigned integer DXIL
/// loads/stores and report those slots in [`HostShader::half_views`] so the host
/// shows 16-bit float/signed buffer views as unsigned twins of the same layout.
pub fn half_views() -> bool {
    #[cfg(test)]
    if let Some(on) = HALF_VIEWS_FOR_TESTS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HALF_VIEWS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
pub(crate) fn with_half_views<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = HALF_VIEWS_FOR_TESTS.replace(Some(on));
    let r = f();
    HALF_VIEWS_FOR_TESTS.set(prev);
    r
}

/// Which of a translated program's group barriers wait for the whole
/// group (`GroupMemoryBarrierWithGroupSync`); the others keep their memory
/// fence and lose the wait. A wait that some thread of the group never
/// reaches is undefined on the host, and NVIDIA's wait is for every
/// thread: the group stands until Windows resets the card. (The console's
/// barrier is the wave's, whatever lanes are live, and a wave that ended
/// is not waited for.) `VICTORY_GROUP_SYNC`:
/// - unset or `2`: every barrier waits, as before.
/// - `1`: the title's `s_barrier` waits only in a block every lane runs,
///   in a program no lane can be cut out of at the iteration limit.
/// - `0`: no barrier waits, neither the title's nor the ones the
///   translation adds (wave64 programs in two host waves exchange through
///   them, so such programs compute wrong values). For one run that tells
///   whether a barrier is what stops the card: with it no run can stand in
///   a barrier.
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn group_sync() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_GROUP_SYNC").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    })
}

/// The clean-up passes that run over a translated program before it is
/// written (`bitcode::opt`): a set of that module's pass bits. Every pass
/// is exact, so the switch is for telling a translator fault from a
/// clean-up fault, and for measuring what the clean-up is worth.
/// `VICTORY_SHADER_OPT`:
/// - unset: every pass.
/// - `0`: none (the module as the lowering made it).
/// - a number (decimal or `0x` hex): those passes; 1 dead code, 2 constants
///   and identities, 4 one instruction for one value, 8 what a branch taken
///   says about its condition, 16 one read for one place within a block,
///   32 a first-lane read of two host waves without the round that asks
///   which half has a lane (where every lane has one).
///
/// Part of the translation: the shader cache keys on it (`victory-gpu`'s
/// does).
pub fn shader_opt() -> u32 {
    static PASSES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PASSES.get_or_init(|| parse_shader_opt(std::env::var("VICTORY_SHADER_OPT").ok().as_deref()))
}

/// Whether descriptors are typed by the console compiler's own table of
/// descriptor loads (`VICTORY_DESC_TABLE=1`; off by default):
/// - typed buffer UAVs (`RWBuffer<uint>`) that the code changes with
///   `buffer_atomic_*` get typed atomic operations, matching the typed view
///   the host keeps in their heap slot (before: raw or structured ones);
/// - a cube or cube array the code samples as a 2D array (layer = 6 x
///   index + face) is sampled as the cube (array) it is, by direction.
///
/// Part of the translation: the switch scan in `build.rs` hashes
/// `VICTORY_DESC_TABLE` into [`translation_fingerprint`].
pub fn desc_table() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DESC_TABLE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESC_TABLE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_DESC_TABLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`desc_table`] forced to `on` (tests).
#[cfg(test)]
pub(crate) fn with_desc_table<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_DESC_TABLE.replace(Some(on));
    let r = f();
    TEST_DESC_TABLE.set(prev);
    r
}

thread_local! {
    /// The descriptor-load table of the program being translated ([`emit`]).
    static DESC_LOADS: std::cell::RefCell<Vec<crate::native::DescLoad>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with `loads` as the program's descriptor-load table.
pub(crate) fn with_desc_loads<R>(loads: Vec<crate::native::DescLoad>, f: impl FnOnce() -> R) -> R {
    let prev = DESC_LOADS.replace(loads);
    let r = f();
    DESC_LOADS.set(prev);
    r
}

/// The descriptor-load table [`with_desc_loads`] set, if [`desc_table`] is on.
pub(crate) fn desc_loads() -> Vec<crate::native::DescLoad> {
    if desc_table() {
        DESC_LOADS.with_borrow(|t| t.clone())
    } else {
        Vec::new()
    }
}

/// The table of `native` in container `c`: the program in its `DXIL` part
/// whose code is `native`'s.
fn desc_loads_of(c: &Container, native: &NativeProgram) -> Vec<crate::native::DescLoad> {
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return Vec::new();
    };
    let (Ok(programs), Ok(tables)) = (
        crate::native_programs(dxil.data),
        crate::native::descriptor_loads(dxil.data),
    ) else {
        return Vec::new();
    };
    programs
        .iter()
        .position(|p| p.code == native.code)
        .and_then(|i| tables.get(i).cloned())
        .unwrap_or_default()
}

/// Idiom recovery for strict-IEEE VALU sequences (`VICTORY_SHADER_IDIOM=1`,
/// off by default so legacy output is unchanged):
/// - `v_div_scale_f32`..`v_div_fmas_f32`..`v_div_fixup_f32` -> single `fdiv`;
/// - `v_min_f32`/`v_max_f32`/`v_min_f16`/`v_max_f16` -> plain DXIL `FMin`/`FMax`
///   when the shader's RDNA2 `MODE.IEEE` bit is off (exact except `-0.0` vs `+0.0`);
/// - `v_med3_f32`/`v_med3_f16` -> `Saturate` on `[0, 1]`, `min(max(x, lo), hi)` on
///   constant bounds (exact including NaN), or 4-op median network;
/// - `v_sin_f32`/`v_cos_f32` -> direct `Sin`/`Cos` when canceling `theta * INV_2PI`,
///   or 4-op range-reduced `sin/cos((x - round_ne(x)) * 2*pi)`.
///
/// Part of the translation: the switch scan in `build.rs` hashes
/// `VICTORY_SHADER_IDIOM` into [`translation_fingerprint`].
pub fn shader_idiom() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_IDIOM.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_IDIOM").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_IDIOM: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_idiom<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_IDIOM.replace(Some(on));
    let r = f();
    TEST_IDIOM.set(prev);
    r
}

/// LLVM 3.7 fast-math flags written on floating-point binary operations
/// (`VICTORY_SHADER_FAST_BITS`, decimal or `0x` hex, masked to `0x1F`):
/// - bit 0 (1): `fast` (unsafe algebra; implies all others — unsafe on NaN/Inf tests)
/// - bit 1 (2): `nnan` (unsafe: shaders propagate/test NaNs)
/// - bit 2 (4): `ninf` (unsafe: shaders divide by 0 / test Inf)
/// - bit 3 (8): `nsz` (no signed zeros)
/// - bit 4 (16): `arcp` (allow reciprocal)
///
/// Unset or `0` leaves legacy output unchanged. `24` (`nsz | arcp`, matching
/// upstream `fxceless` 62a8d51e) is the safe combination that preserves NaN
/// and infinity tests while enabling reciprocal multiplies and signed-zero
/// simplifications when `MODE.IEEE == 0`.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_FAST_BITS` into
/// [`translation_fingerprint`].
pub fn shader_fast_bits() -> u64 {
    #[cfg(test)]
    if let Some(bits) = TEST_FAST_BITS.get() {
        return bits;
    }
    static BITS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| parse_fast_bits(std::env::var("VICTORY_SHADER_FAST_BITS").ok().as_deref()))
}

fn parse_fast_bits(value: Option<&str>) -> u64 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
            Some(hex) => u64::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(0, |b| b & 0x1F)
}

#[cfg(test)]
thread_local! {
    static TEST_FAST_BITS: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_fast_bits<R>(bits: u64, f: impl FnOnce() -> R) -> R {
    let prev = TEST_FAST_BITS.replace(Some(bits & 0x1F));
    let r = f();
    TEST_FAST_BITS.set(prev);
    r
}

/// One latch per loop header (`VICTORY_SHADER_ONE_LATCH=1`, off by default
/// so legacy output is unchanged): a header that several blocks branch back
/// to gets a block of its own that they branch to instead, which joins their
/// values and branches back (`bitcode::Module::one_latch_per_header`). DXC
/// emits loops that way, and dxil-spirv's structuriser (inside vkd3d-proton)
/// relies on it: with two back edges into one header its dominator walks
/// recurse without end, and the pipeline's compile never returns.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_ONE_LATCH`
/// into [`translation_fingerprint`].
pub fn shader_one_latch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_ONE_LATCH").is_some_and(|v| v == "1"))
}

/// Omit synthetic `count_iteration` loop-limit counters on loops whose trip
/// count is provably bounded `<=` the stage's loop limit regardless of memory
/// contents (`VICTORY_SHADER_BOUNDED_LOOPS=1`, off by default so legacy output
/// is unchanged):
/// - constant-step monotone integer induction loops against a constant or
///   upper-bounded limit (no wraparound possible);
/// - monotone 32-bit bitmask-shrinking loops (`m >>= k`, `m <<= k`,
///   `m &= m - 1`, `m = bitset0(ff1(m), m)` -> `<= 32` iterations).
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_BOUNDED_LOOPS`
/// into [`translation_fingerprint`].
pub fn shader_bounded_loops() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BOUNDED_LOOPS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_BOUNDED_LOOPS").is_some_and(|v| v == "1")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_BOUNDED_LOOPS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_bounded_loops<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_BOUNDED_LOOPS.replace(Some(on));
    let r = f();
    TEST_BOUNDED_LOOPS.set(prev);
    r
}

/// Whether the host D3D12 device supports native 16-bit shader operations
/// (`D3D12_FEATURE_DATA_D3D12_OPTIONS4::Native16BitShaderOpsSupported`).
/// Off until the host sets it via [`set_host_native_16bit`].
static HOST_NATIVE_16BIT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Records whether the host D3D12 device supports native 16-bit shader ops.
/// Call once after device creation, before [`translation_fingerprint`].
pub fn set_host_native_16bit(supported: bool) {
    HOST_NATIVE_16BIT.store(supported, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the host D3D12 device supports native 16-bit shader operations.
pub fn host_native_16bit() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HOST_NATIVE_16BIT.get() {
        return on;
    }
    HOST_NATIVE_16BIT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Lower RDNA2 16-bit (`*_f16`, `*_u16`, `*_i16`, `*_b16`) and packed
/// (`v_pk_*`) VALU operations directly to DXIL native `half` / `i16`
/// instructions (`VICTORY_SHADER_NATIVE_16BIT=1`, off by default so legacy
/// output is unchanged). Also requires [`host_native_16bit`] to be true.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_NATIVE_16BIT`
/// into [`translation_fingerprint`], and [`host_native_16bit`] is appended
/// directly.
pub fn shader_native_16bit() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NATIVE_16BIT.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_NATIVE_16BIT").is_some_and(|v| v == "1")
    })
}

pub(crate) fn use_native_16bit() -> bool {
    host_native_16bit() && shader_native_16bit()
}

#[cfg(test)]
thread_local! {
    static TEST_HOST_NATIVE_16BIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_NATIVE_16BIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_native_16bit<R>(host: bool, switch: bool, f: impl FnOnce() -> R) -> R {
    let prev_host = TEST_HOST_NATIVE_16BIT.replace(Some(host));
    let prev_sw = TEST_NATIVE_16BIT.replace(Some(switch));
    let r = f();
    TEST_HOST_NATIVE_16BIT.set(prev_host);
    TEST_NATIVE_16BIT.set(prev_sw);
    r
}

/// Vectorize uniform multi-dword buffer loads and narrow unread raw-load
/// components in `opt::DEAD` (`VICTORY_SHADER_WIDE_SBUF`, default `0` = off):
/// - `0` / unset: legacy per-dword loads (unchanged).
/// - `1`: branchless, unconditionally exact vectorization: 16-byte-aligned
///   dynamic CBV loads (`cbufferLoadLegacy` rows when `low_zero_bits(addr) >= 4`)
///   plus `opt::narrow_raw_loads` (shrinks `rawBufferLoad` masks to the highest
///   extracted component). Never emits unguarded wide `rawBufferLoad` because
///   both heap SRVs and `victory-gpu` root SRVs (`bounded_root_srvs() = true`)
///   are bounded raw views where a straddling wide load zeroes all channels on
///   NVIDIA (`fxceless` b1d777a8).
/// - `2`: `1` plus `getDimensions`-guarded (`bounded = true`) wide
///   `rawBufferLoad` on multi-dword SRV loads in `smem()` and `flat()`.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_WIDE_SBUF` into
/// [`translation_fingerprint`].
pub fn shader_wide_sbuf() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_WIDE_SBUF.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_SHADER_WIDE_SBUF").ok().as_deref().map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

#[cfg(test)]
thread_local! {
    static TEST_WIDE_SBUF: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_wide_sbuf<R>(mode: u8, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WIDE_SBUF.replace(Some(mode));
    let r = f();
    TEST_WIDE_SBUF.set(prev);
    r
}

/// Guard the `SLOT_FAULTS` page-miss store and `page % (MEMORY_FAULTS - 1)`
/// modulo inside `memory()` behind `if (copy == 0 && guard)` instead of
/// unconditionally computing the remainder and storing to the PCIe sink dword 0
/// on every resident-page hit (`VICTORY_SHADER_COND_FAULTS=1`, off by default
/// so legacy output is unchanged).
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_COND_FAULTS`
/// into [`translation_fingerprint`].
pub fn shader_cond_faults() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_COND_FAULTS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_COND_FAULTS").is_some_and(|v| v == "1")
    })
}

/// The threads of a structure-builder program past a `DispatchX` count of
/// threads leave at once, or stay for barriers and do nothing that shows
/// (`VICTORY_THREAD_DIMENSIONS=1`, off unless set; fork pull request #646
/// from fxceless e4245f3c, also victory-nvidia 59e76d10). The host
/// (`victory_gpu::draw`) reads the same switch and turns such a count into
/// groups.
///
/// Part of the translation: `build.rs` hashes `VICTORY_THREAD_DIMENSIONS`
/// into [`translation_fingerprint`].
pub fn thread_dimensions() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_THREAD_DIMENSIONS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Tests' override of [`thread_dimensions`].
    pub(crate) static TEST_THREAD_DIMENSIONS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The structure builder's programs (a spilled user-data table) reach what
/// their root views name as title memory by address (`USER_ROOT_ADDRESS`),
/// through globally coherent views (`VICTORY_BVH_ROOT_ADDRESS=1`, off unless
/// set; victory-nv-lite 2c4b6f5d). The host (`victory_gpu::draw`) answers
/// the address words whatever the switch.
///
/// Part of the translation: `build.rs` hashes `VICTORY_BVH_ROOT_ADDRESS`
/// into [`translation_fingerprint`].
pub fn root_addresses() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ROOT_ADDRESSES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_ROOT_ADDRESS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Tests' override of [`root_addresses`].
    pub(crate) static TEST_ROOT_ADDRESSES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether buffer atomics of the ray-tracing structure builder stand between
/// two UAV fences (`VICTORY_BVH_FENCES=1`, off unless set; victory-nv-lite
/// 222f0be4, on there).
///
/// Part of the translation: `build.rs` hashes `VICTORY_BVH_FENCES` into
/// [`translation_fingerprint`].
pub fn builder_fences() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_FENCES").is_some_and(|v| v == "1"))
}

/// Whether the structure builder's accesses through its root views stay near
/// them, and a size in a structure's header that cannot be one counts as
/// none (`VICTORY_BVH_BOUNDS=1`, off unless set; victory-nv-lite 0fcac3ca,
/// on there). Only acts with `VICTORY_BVH_ROOT_ADDRESS=1`.
///
/// Part of the translation: `build.rs` hashes `VICTORY_BVH_BOUNDS` into
/// [`translation_fingerprint`].
pub fn builder_bounds() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_BOUNDS").is_some_and(|v| v == "1"))
}

/// Stores and atomics through raw title addresses also set their 64 KiB
/// page's written flag after the fault notes (`MEMORY_NOTES`;
/// `VICTORY_MEMORY_NAMED=1`, off unless set; fxceless 9a9091d1). The host
/// (`victory_gpu::memory::named`) reads the same switch: it then declares
/// written and pulls back only those pages, and sizes the notes buffer for
/// the flags.
///
/// Part of the translation: `build.rs` hashes `VICTORY_MEMORY_NAMED` into
/// [`translation_fingerprint`].
pub fn memory_notes() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_MEMORY_NOTES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MEMORY_NAMED").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// Tests' override of [`memory_notes`].
    pub(crate) static TEST_MEMORY_NOTES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    static TEST_COND_FAULTS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_cond_faults<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_COND_FAULTS.replace(Some(on));
    let r = f();
    TEST_COND_FAULTS.set(prev);
    r
}

/// Scope the global UAV fence bit (`mode |= 2`) on `s_barrier` via CFG
/// dataflow instead of forcing `AllMemoryBarrierWithGroupSync` on every
/// `s_barrier` whenever the shader writes a UAV anywhere
/// (`VICTORY_SHADER_SCOPED_BARRIER=1`, off by default so legacy output is
/// unchanged).
///
/// An `s_barrier` keeps the global UAV fence (`1 | 2 | 8`) only when a UAV or
/// global-memory store/atomic can reach it along some CFG path AND a UAV or
/// global-memory access is reachable after it; otherwise it emits a pure
/// threadgroup/LDS barrier (`1 | 8`).
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_SCOPED_BARRIER`
/// into [`translation_fingerprint`].
pub fn shader_scoped_barrier() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SCOPED_BARRIER.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_SCOPED_BARRIER").is_some_and(|v| v == "1")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_SCOPED_BARRIER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_scoped_barrier<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_SCOPED_BARRIER.replace(Some(on));
    let r = f();
    TEST_SCOPED_BARRIER.set(prev);
    r
}

/// Shrink embedded `s_getpc_b64` constant tables (`param == CODE`) to the
/// actually referenced dword subrange (`VICTORY_SHADER_CODE_TABLE=1`, off by
/// default so legacy output is unchanged):
/// - computes the minimum referenced byte offset through `code_join` phis so
///   joined table addresses do not copy 16–18 KiB of leading machine code;
/// - trims unreachable trailing `s_code_end` padding and bounds dynamic
///   indices via interval/known-bits analysis (splitting disjoint clusters if
///   separated by a large gap, and dropping redundant index clamps when
///   in-bounds is proven);
/// - folds constant-offset table reads directly to immediates and marks
///   remaining constant globals `unnamed_addr` (matching DXC), keeping every
///   table well below NVIDIA's 16 KiB constant-bank promotion limit.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_CODE_TABLE`
/// into [`translation_fingerprint`].
pub fn shader_code_table() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CODE_TABLE.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_CODE_TABLE").is_some_and(|v| v == "1")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_CODE_TABLE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_code_table<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_CODE_TABLE.replace(Some(on));
    let r = f();
    TEST_CODE_TABLE.set(prev);
    r
}

/// Wave64-on-wave32 barrier reductions (`VICTORY_SHADER_WAVE64`, default `0` = off):
/// - `0` / unset: legacy output (unchanged).
/// - `barrier` (or `1`): provably exact wave64-on-wave32 barrier reductions:
///   1) coalesce back-to-back 2-dword `exchange_halves` pairs in
///      `v_readfirstlane_b32` (`has` + `mine`) and `float64::sum64` (`lo` + `hi`)
///      into one 4-dword exchange;
///   2) double-buffer (ping-pong) inline `exchange_halves`,
///      `exchange_halves_pair`, and `v_readlane_b32` slots across two 4-dword
///      banks per console wave (when within the 8192-dword TGSM limit),
///      eliminating the trailing `group_sync` of every inline exchange;
///   3) forward CFG dataflow for `split_lds` pre-`ds_*` barriers, omitting
///      barriers when LDS is `Clean`, on Read-After-Read (`ds_read*`), on
///      consecutive writes proven single-thread (`WritesSingleThread(t)`), and
///      on consecutive writes proven cross-thread dword-disjoint over the
///      threadgroup (`WritesDisjoint`).
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_WAVE64` into
/// [`translation_fingerprint`].
pub fn shader_wave64() -> u8 {
    #[cfg(test)]
    if let Some(mode) = TEST_WAVE64.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_SHADER_WAVE64")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") | Some("barrier") => 1,
            _ => 0,
        }
    })
}

#[cfg(test)]
thread_local! {
    static TEST_WAVE64: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_wave64<R>(mode: u8, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WAVE64.replace(Some(mode));
    let r = f();
    TEST_WAVE64.set(prev);
    r
}

/// RDNA 2 half-wave `ds_bpermute_b32` semantics (`VICTORY_SHADER_BPERMUTE_HALF=1`,
/// off by default so legacy output is unchanged; ported from `fxceless` b1d777a8 /
/// Belobug #363 and `marvisak` 0665a0e8):
/// - RDNA 2 ISA §10.4.4 ("LDS Lane-permute Ops", pp. 96-97): in wave64 mode,
///   `ds_bpermute_b32` permutes each 32-lane half independently (lanes 0..31 and
///   32..63 never exchange across halves) and returns 0 for source lanes outside
///   EXEC (both guarded and branch-divergent).
/// - Removes `ds_bpermute_b32` from the half-crossing check (`crosses`), allows
///   it inside two-wave-32 `exchange` shaders, masks source lanes to their own
///   32-lane half, checks active source lanes via `waveActiveBallot`, and runs
///   each half independently in `paired` wave64 mode.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_BPERMUTE_HALF`
/// into [`translation_fingerprint`].
pub fn shader_bpermute_half() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BPERMUTE_HALF.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_BPERMUTE_HALF").is_some_and(|v| v == "1")
    })
}

#[cfg(test)]
thread_local! {
    static TEST_BPERMUTE_HALF: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_bpermute_half<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_BPERMUTE_HALF.replace(Some(on));
    let r = f();
    TEST_BPERMUTE_HALF.set(prev);
    r
}

/// Direct DXIL SM 6.6 quad operations (`dx.op.quadOp` / single `dx.op.quadReadLaneAt` /
/// identity elision) for quad-local pixel and mesh `ds_swizzle_b32` and DPP
/// `quad_perm` reads (`VICTORY_SHADER_QUAD_READ=1`, off by default so legacy output
/// is unchanged; ported from `fxceless` b1d777a8 / Belobug 03629f3f).
///
/// Matches RDNA 2 ISA §6.9 / §13.3.9 (`DPP_QUAD_PERM`), §12.13.1 (`DS_SWIZZLE_B32`
/// quad mode `0x8000..0xC000` and quad-local bitmask mode), and §12.4 (`S_WQM_*`
/// whole-quad mode): quad operations include pixel helper lanes without relying on
/// `waveGetLaneIndex` for identity, broadcast, or X/Y/diagonal swaps.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_QUAD_READ` into
/// [`translation_fingerprint`].
pub fn shader_quad_read() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_QUAD_READ.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_SHADER_QUAD_READ").is_some_and(|v| v == "1")
    })
}

/// Console thread ids in two-by-two blocks for compute programs that take
/// implicit derivatives (`VICTORY_SHADER_DERIV_QUADS=1`, off by default).
///
/// A compute group that samples with an implicit level of detail and has
/// rows (even width and height) is laid out two by two: console lanes 4k to
/// 4k+3 are one 2x2 block of a row pair, blocks running left to right
/// (TuxBox PR #325 measured this on RADV and NVIDIA for D3D12 derivative
/// groups; for the console it is inferred: `CS_DenoiseSpatial` and the
/// `CS_RTShadowTrace32*` family take raw VGPR0/1 as pixel coordinates, enter
/// whole-quad mode and read quad partners with DPP `quad_perm`, which only
/// gives pixel neighbours in that layout). Our host never declares compute
/// derivatives, so its lanes stay row-major and TuxBox's host-side fix does
/// not apply; where the program reads other lanes, though, the thread id we
/// hand it is relabelled from its console lane, row by row. With this
/// switch that relabelling follows the block layout instead, so quad
/// partners are pixel neighbours as on the console. Changes nothing for
/// programs without lane code, without implicit derivatives or with one row.
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_DERIV_QUADS`
/// into [`translation_fingerprint`].
pub fn shader_deriv_quads() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DERIV_QUADS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_DERIV_QUADS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_DERIV_QUADS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_deriv_quads<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_DERIV_QUADS.replace(Some(on));
    let r = f();
    TEST_DERIV_QUADS.set(prev);
    r
}

#[cfg(test)]
thread_local! {
    static TEST_QUAD_READ: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_quad_read<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_QUAD_READ.replace(Some(on));
    let r = f();
    TEST_QUAD_READ.set(prev);
    r
}

/// Whether a pixel shader's helper lane reads its own value on `v_readfirstlane_b32`
/// (`VICTORY_HELPER_OWN`, default ON matching base `meeyao 710b7e46` / upstream
/// `06019553`; set `VICTORY_HELPER_OWN=0` to disable, matching Flamingo `9212c451`).
///
/// RDNA 2 ISA §12.8 (`V_READFIRSTLANE_B32`, p. 137) returns one SGPR from
/// `FindFirst1fromLSB(EXEC)` to every lane including WQM helpers (§12.4); DXIL
/// SM 6.6 `WaveReadLaneFirst` omits helper lanes, which can hang helper-only
/// waterfall loops until `LOOP_LIMIT`, whereas `helper_reads_own` breaks SGPR
/// uniformity when live and helper lanes coexist. Keeping the base's existing
/// default avoids regressing `meeyao-next4` while allowing clean A/B disable.
///
/// Part of the translation: `build.rs` hashes `VICTORY_HELPER_OWN` into
/// [`translation_fingerprint`].
pub fn shader_helper_own() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_HELPER_OWN.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HELPER_OWN").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_HELPER_OWN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_helper_own<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_HELPER_OWN.replace(Some(on));
    let r = f();
    TEST_HELPER_OWN.set(prev);
    r
}

/// Allow a wave64 compute lane-branch region that both reads and writes LDS to
/// run as two 32-lane host waves when the region only raises a single constant
/// LDS flag with no other side effects or live-out registers
/// (`VICTORY_LDS_FLAGS=1`, off by default so legacy output is unchanged; ported
/// from `fxceless` c005a245 / DrTardis1963 1b5c3a1e for `CS_Tiling_Generate_Opaque`
/// `2cc4c197ee29e291`).
///
/// Part of the translation: `build.rs` hashes `VICTORY_LDS_FLAGS` into
/// [`translation_fingerprint`].
pub fn shader_lds_flags() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LDS_FLAGS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_FLAGS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_LDS_FLAGS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_lds_flags<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_LDS_FLAGS.replace(Some(on));
    let r = f();
    TEST_LDS_FLAGS.set(prev);
    r
}

/// In the paired form ([`lower::with_paired_lanes`]) of a thread group that is one console
/// wave, order the wave's LDS accesses with a group barrier (wait plus LDS fence,
/// [`group_sync`]) instead of the LDS fence alone wherever the host threads may have gone
/// apart since the last such barrier: after any branch the lowering made (a write under a
/// lane guard is one), the threads that skipped it can run ahead to a read of what the
/// others are still to write, which the console's lockstep wave never does (`hair-mosaic`
/// triage: `CS_GenerateShadowMasks_HairOnly` `0a5ecfee6b79e13b`, `ds_write_b32` under
/// `s_and_saveexec_b64`, then `ds_read_b32` of the same dword under a wider EXEC).
/// `VICTORY_PAIRED_LDS_SYNC=1`: on; off by default so legacy output is unchanged.
///
/// Part of the translation: `build.rs` hashes `VICTORY_PAIRED_LDS_SYNC` into
/// [`translation_fingerprint`].
pub fn shader_paired_lds_sync() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PAIRED_LDS_SYNC.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAIRED_LDS_SYNC").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_PAIRED_LDS_SYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_paired_lds_sync<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_PAIRED_LDS_SYNC.replace(Some(on));
    let r = f();
    TEST_PAIRED_LDS_SYNC.set(prev);
    r
}

/// `v_writelane_b32` writes its lane whatever EXEC holds, as RDNA 2 ISA §12.12 (opcode 865)
/// says ("Ignores exec mask"); without the switch the lowering keeps the lane's old value
/// where the lane is outside EXEC. `VICTORY_WRITELANE_ALL=1`: on; off by default so legacy
/// output is unchanged.
///
/// Part of the translation: `build.rs` hashes `VICTORY_WRITELANE_ALL` into
/// [`translation_fingerprint`].
pub fn shader_writelane_all() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WRITELANE_ALL.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITELANE_ALL").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_WRITELANE_ALL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_writelane_all<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WRITELANE_ALL.replace(Some(on));
    let r = f();
    TEST_WRITELANE_ALL.set(prev);
    r
}

/// `v_log_f32` close to 1 from a series (TuxBox `5a221d2`, idea only): a host's `log2` is
/// exact only to an absolute error (NVIDIA's about 1e-7 next to 1, millions of units in the
/// last place of so small a result) where the console's is within one unit. For inputs in
/// (0.75, 1.5) the lowering takes 2 atanh((x - 1) / (x + 1)) / ln 2 from its odd series,
/// whose error is relative to the result; elsewhere the host's `log2`.
/// `VICTORY_PRECISE_LOG=1`: on; off by default so legacy output is unchanged.
///
/// Part of the translation: `build.rs` hashes `VICTORY_PRECISE_LOG` into
/// [`translation_fingerprint`].
pub fn precise_log() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PRECISE_LOG.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRECISE_LOG").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_PRECISE_LOG: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_precise_log<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_PRECISE_LOG.replace(Some(on));
    let r = f();
    TEST_PRECISE_LOG.set(prev);
    r
}

/// `v_permlane16_b32` / `v_permlanex16_b32` follow their OP_SEL modifiers (TuxBox `b2f39b3`,
/// idea only): without fetch-inactive (OP_SEL[0]) a source lane outside EXEC supplies nothing
/// and the lane keeps its old destination, or 0 with bound_ctrl (OP_SEL[1]); with
/// fetch-inactive the source lane is read whatever its EXEC bit, as the lowering already does
/// for the lanes in the block (guards are selects). `VICTORY_SHADER_PERMLANE_FI=1`: on; off by
/// default so legacy output is unchanged (every source read as the host has it).
///
/// Part of the translation: `build.rs` hashes `VICTORY_SHADER_PERMLANE_FI` into
/// [`translation_fingerprint`].
pub fn shader_permlane_fi() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PERMLANE_FI.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_PERMLANE_FI").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_PERMLANE_FI: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shader_permlane_fi<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_PERMLANE_FI.replace(Some(on));
    let r = f();
    TEST_PERMLANE_FI.set(prev);
    r
}

/// Branches on an empty or non-empty EXEC or VCC decided for the whole wave, as the console
/// decides them (TuxBox `8724e8f`, idea only): `s_cbranch_vccz` does not change EXEC, so a
/// lane whose VCC bit is clear still runs the block when another lane's is set, where the
/// per-lane form ([`structure::structure`]) has it skip. Compute programs whose thread groups
/// are whole console waves only ([`wave_wide_form`]); a program that does not translate so
/// keeps its per-lane form. `VICTORY_WAVE_WIDE_BRANCHES=1`: on; off by default so legacy output
/// is unchanged.
///
/// Part of the translation: `build.rs` hashes `VICTORY_WAVE_WIDE_BRANCHES` into
/// [`translation_fingerprint`].
pub fn wave_wide_branches() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WAVE_WIDE_BRANCHES.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_WIDE_BRANCHES").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    static TEST_WAVE_WIDE_BRANCHES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_wave_wide_branches<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let prev = TEST_WAVE_WIDE_BRANCHES.replace(Some(on));
    let r = f();
    TEST_WAVE_WIDE_BRANCHES.set(prev);
    r
}

/// `p` (a compute program whose thread groups are whole console waves) with every branch on
/// EXEC or VCC ([`structure::mask_branches`]) taken by the whole wave
/// ([`structure::structure_wide`]): every lane of the wave goes the way the console's wave
/// goes, and EXEC stays each lane's guard past it. Descriptors stay those traced on the lanes'
/// own paths (`res`), as for [`paired`]. None when the program has no such branch, is
/// outside that scope, or does not translate so on this host (for example a console wave64
/// program whose two host waves cannot meet at such a branch): the caller then takes the
/// per-lane form.
fn wave_wide_form(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    res: &resource::Resources,
) -> Option<HostShader> {
    let crate::native::StageIo::Cs(cs) = native.io else {
        return None;
    };
    let wave = if native.wave64 { 64 } else { 32 };
    if cs.threads.iter().product::<u32>() % wave != 0 {
        return None;
    }
    let wide = structure::mask_branches(p);
    if wide.is_empty() {
        return None;
    }
    let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
    let st = match structure::structure_wide(p, &wide) {
        Ok(st) => st,
        Err(e) => {
            if why {
                eprintln!("WAVE-WIDE-BRANCHES not structured: {e}");
            }
            return None;
        }
    };
    // (what an earlier program's lowering on this thread left behind, and this one's)
    lower::take_needs();
    let r = emit_program(c, native, p, &st, io, res);
    lower::take_needs();
    match r {
        Ok((shader, wave)) if wave.is_none_or(|w| w <= lower::host_max_wave()) => {
            if why {
                eprintln!("WAVE-WIDE-BRANCHES {} branches taken wave-wide", wide.len());
            }
            Some(shader)
        }
        Ok((_, wave)) => {
            if why {
                eprintln!("WAVE-WIDE-BRANCHES needs waves of {wave:?}: per lane instead");
            }
            None
        }
        Err(e) => {
            if why {
                eprintln!("WAVE-WIDE-BRANCHES per lane instead: {e}");
            }
            None
        }
    }
}

/// Everything a translation depends on besides the container: the
/// translator's own source (hashed at build time), the value of every
/// `VICTORY_*` switch it reads, the host facts the device hands it (widest
/// wave, view heap limit) and the settings above. The shader cache keys on
/// this instead of on the whole executable, so a rebuild that leaves the
/// translator alone keeps its translations. Call it after the device is made.
pub fn translation_fingerprint() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(env!("VICTORY_SHADER_SOURCE_HASH").as_bytes());
    out.push(u8::from(cfg!(feature = "diagnostics")));
    out.push(u8::from(cfg!(debug_assertions)));
    for name in env!("VICTORY_SHADER_SWITCHES").split(',').filter(|n| !n.is_empty()) {
        out.extend_from_slice(name.as_bytes());
        out.push(b'=');
        if let Some(value) = std::env::var_os(name) {
            out.extend_from_slice(value.as_encoded_bytes());
        }
        out.push(0);
    }
    out.extend_from_slice(&lower::host_max_wave().to_le_bytes());
    out.push(u8::from(host_native_16bit()));
    out.extend_from_slice(&shader::view_heap_limit().to_le_bytes());
    out.extend_from_slice(&loop_limit().to_le_bytes());
    out.push(group_sync());
    out.extend_from_slice(&shader_opt().to_le_bytes());
    out.extend_from_slice(&shader::mesh_payload_bytes().to_le_bytes());
    out.push(u8::from(early_depth()));
    out.push(u8::from(sdwa_sext()));
    out.push(u8::from(half_views()));
    out
}

/// `VICTORY_SHADER_OPT`'s value; every pass when it is unset or
/// unreadable. Pure, for testing.
fn parse_shader_opt(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    parsed.map_or(bitcode::opt::ALL, |n| n & bitcode::opt::ALL)
}

/// `VICTORY_SHADER_LOOP_LIMIT`'s value; the default when it is unset,
/// unreadable or 0. Pure, for testing.
fn parse_loop_limit(value: Option<&str>) -> u32 {
    let parsed = value
        .map(str::trim)
        .and_then(|v| match v.strip_prefix("0x") {
            Some(hex) => u32::from_str_radix(hex, 16).ok(),
            None => v.parse().ok(),
        });
    match parsed {
        Some(n) if n > 0 => n,
        _ => lower::LOOP_LIMIT,
    }
}

/// A translated shader and what the host binds for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShader {
    pub stage: HwStage,
    /// The DXIL container, hashed as D3D12 expects.
    pub dxil: Vec<u8>,
    /// The user-data dwords the shader reads.
    pub user_data: Vec<UserData>,
    /// Immediate samplers: the four sampler words of `s<n>`.
    pub samplers: Vec<[u32; 4]>,
    /// The same samplers decoded, `s<n>` at position n: the static sampler
    /// descriptions the host's root signature declares.
    pub static_samplers: Vec<StaticSampler>,
    /// Root CBVs the shader reads: root parameter indices, each bound as
    /// `b<index>` in [`ROOT_CBV_SPACE`].
    pub root_cbvs: Vec<u8>,
    /// Root SRVs (raw buffers) the shader reads: `t<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_srvs: Vec<u8>,
    /// Root UAVs (raw buffers) the shader reads or writes: `u<index>` in
    /// [`ROOT_CBV_SPACE`].
    pub root_uavs: Vec<u8>,
    /// Heap descriptors that can be selected from root state at bind time.
    pub root_indexed_views: Vec<crate::resource::RootIndexedView>,
    /// Table descriptors (root parameter, dword offset in the table) whose
    /// buffer the shader reads or writes sixteen bits a channel as unsigned
    /// integers (`VICTORY_HALF_VIEWS=1`; empty when off).
    pub half_views: Vec<(u8, u32)>,
    /// Table descriptors (root parameter, dword offset) of typed buffer UAVs
    /// the shader changes with typed atomics (`VICTORY_UINT_ATOMIC_VIEWS=1`
    /// with `VICTORY_DESC_TABLE=1`; empty when off): the host shows their
    /// R32_UINT/SINT views there as they are, where it otherwise makes them
    /// R32_FLOAT, which integer atomics cannot change.
    pub uint_views: Vec<(u8, u32)>,
}

impl HostShader {
    /// Size of the user-data buffer the shader declares, in dwords (a
    /// multiple of 4; 0 when it reads none). Root constants must cover it.
    pub fn user_data_dwords(&self) -> u32 {
        let n = self
            .user_data
            .iter()
            .map(|u| u.index + 1)
            .max()
            .unwrap_or(0);
        n.next_multiple_of(4)
    }
}

/// A dispatch of `(x, y, z)` groups as the host runs it: `(row, asked x, gx,
/// gy, gz)`. Spread across z when `can_spread`, `x` > 65,535 and `z` == 1
/// ([`USER_DISPATCH_SPREAD`]); else `row` 0 and the counts as asked (upstream
/// VIctory pull request #2312's `spread_groups`).
pub fn spread_groups(x: u32, y: u32, z: u32, can_spread: bool) -> (u32, u32, u32, u32, u32) {
    if can_spread && x > 65_535 && z == 1 {
        let rows = x.div_ceil(65_535);
        if rows <= 65_535 {
            let row = x.div_ceil(rows);
            return (row, x, row, y, rows);
        }
    }
    (0, x, x, y, z)
}

/// One dword of user data and the root parameter that fills it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UserData {
    /// Dword in the user-data buffer (the console's user-data index).
    pub index: u32,
    /// Root parameter index in the title's root signature.
    pub slot: u8,
    /// `Constants` or `Table` (see the module notes for the value).
    pub root: RootType,
    /// Dword within the parameter.
    pub dword: u32,
}

/// Translates the vertex, pixel, compute or mesh program of a console
/// shader container.
///
/// A program refused because the first half of an interpolation is read as
/// data is translated once more with first halves evaluated as the pair
/// they start (`lower::with_first_half_pairs`), and only such a program:
/// with that on for every program, 8,551 pixel programs of the title that
/// already translated came out changed (an extra evaluation in each), for
/// the sake of 9 that did not translate.
///
/// With `VICTORY_LIVE_QUADS=1`, a pixel program whose killed lanes, going on
/// with their live quad ([`structure`]), reach a lane test of a constant mask
/// the lowering cannot make is translated once more with them leaving at the
/// kill, as before (`structure::without_live_quads`; Slaktarn700/SlaktarnVI).
pub fn translate(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_paired(container) {
        Err(ShaderError::Unsupported { what, .. })
            if what == lower::CONSTANT_MASK && structure::live_quads_on() =>
        {
            structure::without_live_quads(|| translate_paired(container))
        }
        other => other,
    }
}

fn translate_paired(container: &[u8]) -> Result<HostShader, ShaderError> {
    match translate_plain(container) {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::FIRST_HALF => {
            lower::with_first_half_pairs(|| translate_plain(container))
        }
        other => other,
    }
}

fn translate_plain(container: &[u8]) -> Result<HostShader, ShaderError> {
    let c = Container::parse(container)?;
    let dxil = c
        .part(FourCC::DXIL)
        .ok_or(ShaderError::Malformed("no DXIL part"))?;
    let native = crate::native_programs(dxil.data)?
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms
            )
        })
        .ok_or(ShaderError::Unsupported {
            offset: 0,
            what: "a container without a vertex, pixel, compute or mesh program",
        })?;
    let loads = if desc_table() {
        desc_loads_of(&c, &native)
    } else {
        Vec::new()
    };
    with_desc_loads(loads, || {
        let p = crate::spill::build(&native)?;
        // Structurisation first: tracing per-lane descriptors needs it (its
        // failure is reported after the earlier stages').
        let st = structure::structure(&p);
        let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
        let io = io::raise(&p, &native)?;
        let st = st?;
        if wave_wide_branches()
            && let Some(shader) = wave_wide_form(&c, &native, &p, &io, &res)
        {
            return Ok(shader);
        }
        emit(&c, &native, &p, &st, &io, &res)
    })
}

/// Emits a program whose earlier stages already ran.
pub fn emit(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let loads = if desc_table() {
        desc_loads_of(c, native)
    } else {
        Vec::new()
    };
    with_desc_loads(loads, || emit_untabled(c, native, p, st, io, res))
}

/// [`emit`] once the descriptor-load table is set.
fn emit_untabled(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let r = emit_any(c, native, p, st, io, res);
    if r.is_ok() && !permutes_outside_sections(p) {
        return r;
    }
    // A lane mask parked in two lanes of a VGPR, one of which holds a single scalar at other
    // times, came back as two scalars: once more with the program built so that it comes back
    // as the mask it is ([`ir::with_shared_slots`]). The original's error if that does not
    // translate either.
    if matches!(&r, Err(ShaderError::Unsupported { what, .. }) if *what == "an opaque lane mask") {
        let again = ir::with_shared_slots(|| crate::spill::build(native)).and_then(|q| {
            let st = structure::structure(&q)?;
            let io = io::raise(&q, native)?;
            let res = resource::track(&q, &native.layout, native.stage, Some(&st))?;
            emit_any(c, native, &q, &st, &io, &res)
        });
        if again.is_ok() {
            return again;
        }
    }
    // A whole-wave section that a jump splits (two reductions a branch chooses between that
    // share their end): once more with each such section in one block
    // ([`ir::whole_sections`]), where the simulation follows it. The original's result if that
    // does not translate. Tried for a program that translates too where it permutes lanes
    // outside the sections followed (the title's water optical depth: `v_permlanex16_b32`
    // before the jump): such a permute lowered on its own reads the lanes the host has as they
    // are, where the console's section reads every lane, a lane outside the saved mask with
    // the reduction's identity.
    let mut q = None;
    for _ in 0..4 {
        match ir::whole_sections(q.as_ref().unwrap_or(p)) {
            Some(next) => q = Some(next),
            None => break,
        }
    }
    let Some(q) = q else { return r };
    let again = (|| {
        let st = structure::structure(&q)?;
        let io = io::raise(&q, native)?;
        let res = resource::track(&q, &native.layout, native.stage, Some(&st))?;
        emit_any(c, native, &q, &st, &io, &res)
    })();
    match again {
        Ok(shader) => Ok(shader),
        Err(_) => r,
    }
}

/// Whether a folded program's instruction relies on the console wave's lanes running
/// together: an LDS access (not a lane swizzle or permute, which no memory carries) or a
/// group barrier.
fn shares_lanes(i: &ir::Inst) -> bool {
    let n = i.name();
    n == "s_barrier"
        || matches!(i.fields, crate::gfx10::Fields::Ds { .. }) && !(n.starts_with("ds_swizzle") || n.contains("permute"))
}

/// The branches a folded program takes wave-wide (see [`folded`]): every branch on a lane mask
/// when the program uses LDS or group barriers, else none.
fn folded_wide_branches(p: &ir::Program, st: &structure::Structured) -> std::collections::HashSet<usize> {
    if !p.blocks.iter().flat_map(|b| &b.insts).any(shares_lanes) {
        return std::collections::HashSet::new();
    }
    (0..p.blocks.len()).filter(|&b| st.wave_any.get(b).copied().flatten().is_some()).collect()
}

/// Whether the console code sets EXEC to every lane (`s_or_saveexec_b64 s[0:1], -1`,
/// `s_mov_b64 exec, -1`): lanes that left come back.
fn widens_exec(native: &NativeProgram) -> bool {
    use crate::gfx10::{Fields, Operand};
    let code = native.patched_code();
    let Ok(list) = crate::gfx10::decode(&code) else { return false };
    list.iter().any(|i| {
        let Some(name) = i.name() else { return false };
        let Fields::Sop { dst, src, .. } = i.fields(true) else { return false };
        // (-1 is the inline constant 193)
        src.iter().any(|s| matches!(s, Operand::Const(193)))
            && (name.contains("saveexec") || matches!(dst, Some(Operand::Scalar { code: 126, .. })))
    })
}

/// For finding which folded program does what: `VICTORY_WAVE_FOLDED_ONLY=<text>,<text>...`
/// folds only containers holding one of the texts (a program name, `CS_ShadowRender`...),
/// `VICTORY_WAVE_FOLDED_SKIP=<text>,...` none that hold one.
fn fold_named(c: &Container) -> bool {
    type Texts = std::sync::OnceLock<Option<Vec<String>>>;
    static ONLY: Texts = std::sync::OnceLock::new();
    static SKIP: Texts = std::sync::OnceLock::new();
    let texts = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|v| v.split(',').map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect::<Vec<_>>())
    };
    let holds = |list: &Vec<String>| {
        list.iter().any(|t| {
            let t = t.as_bytes();
            c.parts.iter().any(|p| p.data.windows(t.len()).any(|w| w == t))
        })
    };
    let only = ONLY.get_or_init(|| texts("VICTORY_WAVE_FOLDED_ONLY"));
    let skip = SKIP.get_or_init(|| texts("VICTORY_WAVE_FOLDED_SKIP"));
    only.as_ref().is_none_or(holds) && !skip.as_ref().is_some_and(holds)
}

/// With `VICTORY_WAVE_FOLDED=late` ([`crate::fold::Order::Late`]), whether `c` is folded
/// first all the same: `VICTORY_WAVE_FOLDED_FIRST=<text>,...` names the containers (by a
/// text they hold, as [`fold_named`]). `CS_HairTileClassify` is one: a plain retry takes it,
/// and it moved to the folded form in the run that cleared the hair mosaic.
fn fold_first_named(c: &Container) -> bool {
    static FIRST: std::sync::OnceLock<Vec<Vec<u8>>> = std::sync::OnceLock::new();
    let first = FIRST.get_or_init(|| {
        std::env::var("VICTORY_WAVE_FOLDED_FIRST")
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| t.as_bytes().to_vec())
            .collect()
    });
    first.iter().any(|t| c.parts.iter().any(|p| p.data.windows(t.len()).any(|w| w == t.as_slice())))
}

/// `native` (a console wave64 compute program) folded for a host of 32-lane waves
/// ([`crate::fold`], VIctory-NVIDIA `8f0a0c24`): the wave32 program the rewrite makes, through
/// every stage as any wave32 program goes (its own retries included). The descriptor-load
/// table (`VICTORY_DESC_TABLE`) follows its `s_load`s to their folded offsets.
fn folded(c: &Container, native: &NativeProgram, why: bool) -> Result<HostShader, ShaderError> {
    let (f, info) = crate::fold::fold(native).map_err(|(offset, what)| ShaderError::Unsupported { offset, what })?;
    if why {
        eprintln!(
            "WAVE64-FOLD {} console VGPRs, {} host threads per group, {} bytes of code",
            info.console_vgprs,
            info.host_threads,
            f.code.len()
        );
    }
    // `VICTORY_FOLD_DUMP=<folder>` (with `VICTORY_WAVE_WHY`): the folded code as text
    if why && let Some(dir) = std::env::var_os("VICTORY_FOLD_DUMP") {
        let mut text = String::new();
        for i in crate::gfx10::decode(&f.code).unwrap_or_default() {
            let words: Vec<String> = i.words.iter().map(|w| format!("{w:08X}")).collect();
            text.push_str(&format!("{:06x}: {:<28} {}\n", i.offset, words.join(" "), i.text(false)));
        }
        let name = c.digest.iter().take(8).map(|b| format!("{b:02x}")).collect::<String>();
        let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.fold.txt")), text);
    }
    let p = crate::spill::build(&f)?;
    // The folded code's EXEC branches (`s_cbranch_execz` / `_execnz` on the console wave's
    // EXEC), which the wave takes together where it must (`structure_wide`), as the console
    // does: one host wave is one console wave.
    let exec_branches: std::collections::HashSet<usize> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            matches!(b.exit, ir::Exit::Branch { .. })
                && b.insts.last().is_some_and(|i| matches!(i.name(), "s_cbranch_execz" | "s_cbranch_execnz"))
        })
        .map(|(i, _)| i)
        .collect();
    // ... and, in a program with LDS or barriers, every other branch on a lane mask too (SCC
    // of a mask operation, VCC), which that structure names
    let wide_exec = |what: &str| {
        if why {
            eprintln!("WAVE64-FOLD {what}: {} EXEC branches taken wave-wide", exec_branches.len());
        }
        match structure::structure_wide(&p, &exec_branches) {
            Ok(st) => {
                let more = folded_wide_branches(&p, &st);
                if more.is_subset(&exec_branches) {
                    Ok(st)
                } else {
                    let all: std::collections::HashSet<usize> = exec_branches.union(&more).copied().collect();
                    if why {
                        eprintln!("WAVE64-FOLD LDS or barriers: {} lane-mask branches taken wave-wide", all.len());
                    }
                    structure::structure_wide(&p, &all)
                }
            }
            e => e,
        }
    };
    // A lane that an EXEC branch takes elsewhere per lane (`v_cmpx`, then `s_cbranch_execz` to
    // the end) is gone for the rest of the host's program; a console wave that sets EXEC to
    // every lane again (`s_or_saveexec_b64 s[0:1], -1` before a wave OR, `CS_HairTileClassify`)
    // runs it on and reads it (`v_readlane_b32 s4, v2, 0`): such a program takes its EXEC
    // branches wave-wide. So does one whose lanes would decide them on conditions over both
    // halves' compares too large to follow.
    let st = if widens_exec(native) {
        wide_exec("EXEC set to every lane again")
    } else {
        match structure::structure(&p) {
            Err(ShaderError::Isa { reason: "lane conditions too large", .. }) => wide_exec("lane conditions too large"),
            // Branches on lane masks are the wave's on the console: all 64 lanes write LDS before
            // any reads it, and every thread of the group reaches a group barrier. Taken per lane
            // the host may run divergent paths of one wave at different times (LDS exchanged
            // between them races) and keeps a barrier in a per-lane region as a fence only.
            // A program that uses LDS or barriers takes every branch on a lane mask wave-wide,
            // which one host wave per console wave makes exact.
            Ok(st) => {
                let wide = folded_wide_branches(&p, &st);
                if wide.is_empty() {
                    Ok(st)
                } else {
                    if why {
                        eprintln!("WAVE64-FOLD LDS or barriers: {} lane-mask branches taken wave-wide", wide.len());
                    }
                    structure::structure_wide(&p, &wide)
                }
            }
            Err(e) => Err(e),
        }
    };
    let res = resource::track(&p, &f.layout, f.stage, st.as_ref().ok())?;
    let io = io::raise(&p, &f)?;
    let st = st?;
    // the console program's descriptor-load table, at the folded `s_load` offsets
    let loads = if desc_table() {
        desc_loads_of(c, native)
            .into_iter()
            .filter_map(|mut l| {
                l.offset = u32::try_from(info.smem_at(l.offset as usize)?).ok()?;
                Some(l)
            })
            .collect()
    } else {
        Vec::new()
    };
    with_desc_loads(loads, || lower::with_folded(|| emit_untabled(c, &f, &p, &st, &io, &res)))
}

/// Whether `p` has a `v_permlane16_b32` or `v_permlanex16_b32` that no whole-wave section the
/// simulation follows ([`wave::sections`]) holds.
fn permutes_outside_sections(p: &ir::Program) -> bool {
    let permute = |inst: &ir::Inst| matches!(inst.name(), "v_permlane16_b32" | "v_permlanex16_b32");
    p.blocks.iter().enumerate().any(|(b, block)| {
        if !block.insts.iter().any(permute) {
            return false;
        }
        let sections = wave::sections(p, b);
        let held = |i: usize| sections.iter().any(|(&start, s)| start < i && i < s.end);
        block.insts.iter().enumerate().any(|(i, inst)| permute(inst) && !held(i))
    })
}

/// [`emit`] of `p` as it is.
fn emit_any(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<HostShader, ShaderError> {
    let r = emit_forms(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that no form above gives
    // the host (it still asks for 64-lane waves, or does not translate): once more in the
    // paired form, each console wave run by one host wave (`paired`; `VICTORY_WAVE_PAIRS=0`
    // turns it off).
    let refused = match &r {
        Ok((_, wave)) => *wave == Some(64),
        Err(e) => matches!(e, ShaderError::Unsupported { .. }),
    };
    let wave64_on_32 = native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32;
    // With `VICTORY_WAVE_FOLDED=late`, folded before that paired form (VIctory-NVIDIA
    // `05d1c564` folds such a program as a last resort): the paired form races on LDS
    // around its barriers (the hair mosaic), the folded one is exact.
    if refused && wave64_on_32 && crate::fold::late() && fold_named(c) {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        match folded(c, native, why) {
            Ok(shader) => {
                if why {
                    eprintln!("WAVE64-RETRY folded (last resort): wave Some(32)");
                }
                return Ok(shader);
            }
            Err(e) => {
                if why {
                    eprintln!("WAVE64-RETRY folded (last resort): {e}");
                }
            }
        }
    }
    if refused && wave64_on_32 && pairs_on() {
        let again = paired(c, native, p, io, res);
        if std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            match &again {
                Ok((_, wave)) => eprintln!("WAVE64-RETRY paired lanes: wave {wave:?}"),
                Err(e) => eprintln!("WAVE64-RETRY paired lanes: {e}"),
            }
        }
        if let Ok((shader, _)) = again {
            return Ok(shader);
        }
    }
    r.map(|(shader, _)| shader)
}

#[cfg(test)]
thread_local! {
    /// The `dx.op.barrier` modes of the program [`emit_program`] lowered last on this thread.
    pub(crate) static LAST_BARRIER_MODES: std::cell::RefCell<Vec<u32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether console wave64 compute programs may take the paired form ([`paired`]):
/// `VICTORY_WAVE_PAIRS=0` turns it off (a test can choose for its own thread).
fn pairs_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PAIRS.get() {
        return on;
    }
    std::env::var_os("VICTORY_WAVE_PAIRS").is_none_or(|v| v != "0")
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`pairs_on`], for its thread only.
    static TEST_PAIRS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`emit`] in every form but the paired one, with the wave size the result requires of the
/// host; where an approximate form translates the program, the paired form instead if it
/// does.
fn emit_forms(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    // A pixel program that waits for the pixels it overlaps (POPS): the host orders its views
    // instead (`Shader::ordered`), and the program goes past the wait.
    if native.stage == HwStage::Ps
        && let Some(q) = ir::without_pops_wait(p)
    {
        let st = structure::structure(&q)?;
        let io = io::raise(&q, native)?;
        let res = resource::track(&q, &native.layout, native.stage, Some(&st))?;
        return emit_forms(c, native, &q, &st, &io, &res);
    }
    // (what an earlier program's lowering on this thread left behind)
    lower::take_needs();
    let original = emit_program(c, native, p, st, io, res);
    // A console wave64 compute program on a host of 32-lane waves that
    // still needs 64 lanes, or whose cross-lane code sits where not every
    // lane runs: once more with its early-outs left out
    // ([`ir::without_early_outs`]), which is what usually keeps the whole
    // body from being a block every lane runs.
    let stuck = match &original {
        Ok((_, wave)) => *wave == Some(64),
        Err(ShaderError::Unsupported { what, .. }) => lower::needs_every_lane(what),
        Err(_) => false,
    };
    // (a mask with lanes elsewhere is only helped by the exact forms: not by each half-wave
    // on its own)
    let exact_only = matches!(&original, Err(ShaderError::Unsupported { what, .. }) if *what == lower::MASK_ELSEWHERE);
    if stuck && native.stage == HwStage::Cs && native.wave64 && lower::host_max_wave() == 32 {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        let report = |what: &str, r: &Result<(HostShader, Option<u32>), ShaderError>| {
            if why {
                match r {
                    Ok((_, wave)) => eprintln!("WAVE64-RETRY {what}: wave {wave:?}"),
                    Err(e) => eprintln!("WAVE64-RETRY {what}: {e}"),
                }
            }
        };
        let done = |r: &Result<(HostShader, Option<u32>), ShaderError>| matches!(r, Ok((_, wave)) if *wave != Some(64));
        // Two console lanes per host lane (`crate::fold`, VIctory-NVIDIA `8f0a0c24`), exact
        // wherever the rewrite covers the program, before every other form
        // (`VICTORY_WAVE_FOLDED=1`; off by default here). With `=late` only the containers
        // `VICTORY_WAVE_FOLDED_FIRST` names; the others below (`fold_late`).
        let fold_now = |what: &str| -> Option<(HostShader, Option<u32>)> {
            match folded(c, native, why) {
                Ok(shader) => {
                    if why {
                        eprintln!("WAVE64-RETRY {what}: wave Some(32)");
                    }
                    Some((shader, Some(32)))
                }
                Err(e) => {
                    if why {
                        eprintln!("WAVE64-RETRY {what}: {e}");
                    }
                    None
                }
            }
        };
        let fold_late = crate::fold::late() && fold_named(c);
        if (crate::fold::enabled() || fold_late && fold_first_named(c))
            && fold_named(c)
            && let Some(r) = fold_now("folded")
        {
            return Ok(r);
        }
        // Each host wave as a wave of its own (`lower::with_local_waves`),
        // for programs still stopped where not every lane runs.
        let local_on = std::env::var_os("VICTORY_WAVE_LOCAL").is_none_or(|v| v != "0");
        // Where the wave operations are the allocation idiom
        // ([`idiom::wave_local`]) that is exact. Other programs are taken
        // the same way last of all, each half-wave giving its own results
        // (approximate: a tile-wide result becomes two half-tile ones);
        // `VICTORY_WAVE_LOCAL=idiom` refuses those instead.
        let strict = std::env::var_os("VICTORY_WAVE_LOCAL").is_some_and(|v| v == "idiom");
        let idiom = |p: &ir::Program, st: &structure::Structured| match idiom::wave_local(p, st) {
            Ok(()) => true,
            Err((offset, what)) => {
                if why {
                    eprintln!("WAVE64-RETRY local waves: not the allocation idiom at {offset:#x}: {what}");
                }
                false
            }
        };
        // The program in two other forms: without its early-outs, and
        // without any branch that only skips code no lane is left for.
        // (`VICTORY_SPLIT_WATERFALL=1`: with the waterfall loops proved in `p` carried over,
        // [`resource::carry_waterfall`])
        let carry = resource::split_waterfall();
        let form = |q: Option<ir::Program>| {
            q.and_then(|q| {
                let st = structure::structure(&q).ok()?;
                let io = io::raise(&q, native).ok()?;
                let mut r = resource::track(&q, &native.layout, native.stage, Some(&st)).ok()?;
                if carry {
                    resource::carry_waterfall(p, &res.waterfall, &q, &mut r.waterfall);
                    // Each such loop then runs once: without its back edge (the form as it
                    // is if that does not trace). Only a loop all of whose first-lane reads
                    // are proved: another read there is the first lane's, and the lanes
                    // that differ wait for a later pass.
                    let mut loops: Vec<usize> = r.waterfall.compares.iter().map(|s| s.0).collect();
                    loops.sort_unstable();
                    loops.dedup();
                    loops.retain(|&b| {
                        q.blocks[b].insts.iter().filter(|i| i.name() == "v_readfirstlane_b32").all(|i| {
                            i.writes.first().is_some_and(|w| r.waterfall.reads.contains(&w.1))
                        })
                    });
                    let once = ir::without_retries(&q, &loops).and_then(|once| {
                        let st = structure::structure(&once).ok()?;
                        let io = io::raise(&once, native).ok()?;
                        let mut w = resource::track(&once, &native.layout, native.stage, Some(&st)).ok()?;
                        resource::carry_waterfall(&q, &r.waterfall, &once, &mut w.waterfall);
                        Some((once, st, io, w))
                    });
                    if once.is_some() {
                        return once;
                    }
                }
                Some((q, st, io, r))
            })
        };
        let forms = [
            ("without early-outs", form(ir::without_early_outs(p))),
            ("without skips", form(ir::without_skips(p, false))),
        ];
        for (name, f) in &forms {
            if let Some((p, st, io, res)) = f {
                let again = emit_program(c, native, p, st, io, res);
                report(name, &again);
                if done(&again) {
                    return again;
                }
            }
        }
        // Off unless asked for (`VICTORY_WAVE_WIDE=1`), for a console wave run as two host
        // waves: this form puts group barriers inside branches and loops, and runs 121-124
        // lost the card in a submission of two programs that had just moved to it
        // (`ptfx_CS_lightAtlas_Sprite` and `_Trail`). The 32-lane programs' form below, which
        // has no barrier, stays on.
        let wide_on = std::env::var_os("VICTORY_WAVE_WIDE").is_some_and(|v| v == "1");
        // Where an approximate form below translates the program, the paired form
        // ([`paired`]) is tried first: it runs each console wave as one host wave and gives
        // what the console's 64 lanes compute, at no barrier but the entry's; the approximate
        // form is kept for a program the paired form does not take. Before, the paired form
        // was tried only where no form took the program, and 39 of the title's programs ran
        // approximate, each half-wave counting, ORing or electing over its own 32 lanes
        // (shadow-mask tiles and traces, temporal resolves, irradiance-cache and fallback
        // lighting, light clustering, scattering gathers, decal and fire resolves, the light
        // atlas, lens-flare scans). 36 now take the paired form; the other three (lens-flare
        // scans) were the allocation idiom with a multiply-add (`idiom::wave_local` now knows it)
        // and keep the per-half form, which is exact for them. Only these change: a program
        // an approximate form does not take goes on as before, and the paired form stays
        // last for it (`emit_any`). (`VICTORY_WAVE_PAIRS=0` turns the paired form off here
        // too.)
        let exactly = |approximate: Result<(HostShader, Option<u32>), ShaderError>| {
            if pairs_on() {
                let again = paired(c, native, p, io, res);
                report("paired lanes, before an approximate form", &again);
                if again.is_ok() {
                    return again;
                }
            }
            approximate
        };
        // exact first: each host wave on its own where that is exact (the idiom, every
        // form; no barriers), then the other exact forms; then approximate
        for exact in [true, false] {
            if !exact {
                // `VICTORY_WAVE_FOLDED=late` (VIctory-NVIDIA `05d1c564`): what the plain
                // retries and the exact local-waves idiom above did not take is folded here,
                // before the forms that cost group barriers (deep skips, wave-wide branches),
                // the paired form and the approximate ones. Folded programs cost card time
                // (VIctory-NVIDIA `5c262d7b` turned folding first off for it); with folding off
                // those forms flickered foliage there and raced on LDS here (the hair mosaic).
                if fold_late && let Some(r) = fold_now("folded (before deep skips)") {
                    return Ok(r);
                }
                // Before anything approximate, the exact forms that cost group barriers.
                // Every skip left out that the code after it cannot see
                // ([`ir::without_skips`], `deep`): most of the body is then code every
                // lane runs, where the two host waves can exchange.
                // (`VICTORY_WAVE_DEEP_SKIPS=0` and `VICTORY_WAVE_WIDE=0` turn the two off.)
                let deep_on = std::env::var_os("VICTORY_WAVE_DEEP_SKIPS").is_none_or(|v| v != "0");
                let deep = if deep_on { form(ir::without_skips(p, true)) } else { None };
                if let Some((p, st, io, res)) = &deep {
                    let again = emit_program(c, native, p, st, io, res);
                    report("without skips, scalars followed", &again);
                    if done(&again) {
                        return again;
                    }
                }
                // Still stopped where not every lane runs: the per-lane branches around
                // those places taken as the console takes them, by the whole wave at once
                // ([`widen`]), at two group barriers per such branch.
                if wide_on {
                    let bases = [
                        deep.as_ref().map(|f| &f.0),
                        forms[1].1.as_ref().map(|f| &f.0),
                        forms[0].1.as_ref().map(|f| &f.0),
                        Some(p),
                    ];
                    if let Some(base) = bases.into_iter().flatten().next() {
                        let again = widen(c, native, base, why);
                        report("wave-wide branches", &again);
                        if done(&again) {
                            return again;
                        }
                    }
                }
                if strict {
                    break;
                }
            }
            if !local_on || exact_only {
                continue;
            }
            for (name, f) in &forms {
                if let Some((p, st, io, res)) = f
                    && idiom(p, st) == exact
                {
                    let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                    report(&format!("local waves ({}), {name}", if exact { "idiom" } else { "APPROXIMATE" }), &local);
                    if done(&local) {
                        return if exact { local } else { exactly(local) };
                    }
                }
            }
            if idiom(p, st) == exact {
                let local = lower::with_local_waves(|| emit_program(c, native, p, st, io, res));
                report(if exact { "local waves (idiom)" } else { "local waves (APPROXIMATE)" }, &local);
                if done(&local) {
                    return if exact { local } else { exactly(local) };
                }
            }
        }
        if local_on && !exact_only {
            // Last: every mask and lane read per host wave.
            if !strict {
                for (name, f) in &forms {
                    if let Some((p, st, io, res)) = f {
                        let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                        report(&format!("local waves (APPROXIMATE, any mask), {name}"), &local);
                        if done(&local) {
                            return exactly(local);
                        }
                    }
                }
                let local = lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res));
                report("local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return exactly(local);
                }
            }
        }
        // Last of all (`VICTORY_WAVE_LDS_LOOSE=0` turns it off): LDS read and written inside
        // one lane-branch region, ordered between the two host waves only where the region
        // is entered and left (`lower::with_loose_lds`, approximate). A 32-lane host refuses
        // the 64-lane form outright, which drops every dispatch of the program.
        let loose_on = std::env::var_os("VICTORY_WAVE_LDS_LOOSE").is_none_or(|v| v != "0");
        if loose_on && !strict {
            let bases = [forms[0].1.as_ref(), forms[1].1.as_ref()];
            for (name, f) in [("without early-outs", bases[0]), ("without skips", bases[1])] {
                if let Some((p, st, io, res)) = f {
                    let again = lower::with_loose_lds(|| emit_program(c, native, p, st, io, res));
                    report(&format!("loose LDS (APPROXIMATE), {name}"), &again);
                    if done(&again) {
                        return exactly(again);
                    }
                }
            }
            let again = lower::with_loose_lds(|| emit_program(c, native, p, st, io, res));
            report("loose LDS (APPROXIMATE)", &again);
            if done(&again) {
                return exactly(again);
            }
            if local_on && !exact_only {
                let local = lower::with_loose_lds(|| lower::with_local_waves_any(|| emit_program(c, native, p, st, io, res)));
                report("loose LDS + local waves (APPROXIMATE, any mask)", &local);
                if done(&local) {
                    return exactly(local);
                }
            }
        }
    }
    // SCC of a mask operation joined with a scalar test behind a per-lane skip (the 32-lane
    // trace programs): right once the wave takes that skip together ([`widen`]; the
    // lowering has named the skipped blocks).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. })
            if native.stage == HwStage::Cs
                && what == lower::LANE_MASK
                && std::env::var_os("VICTORY_WAVE_WIDE").is_none_or(|v| v != "0") =>
        {
            let again = widen(c, native, p, std::env::var_os("VICTORY_WAVE_WHY").is_some());
            match again {
                Ok(_) => again,
                Err(_) => emit_program(c, native, p, st, io, res),
            }
        }
        other => other,
    };
    // A descriptor joined from what each way into a block brings, where a way brings what no
    // heap index stands for (the title's terrain programs pick an immediate sampler that
    // clamps or wraps by a uniform condition, each arm setting its own constant): once more
    // with that block copied for each way in ([`split_choices`]).
    let original = match original {
        Err(ShaderError::Unsupported { what, .. }) if what == lower::CHOSEN => {
            split_choices(c, native, p, res).unwrap_or(original)
        }
        other => other,
    };
    // Retry unsupported programs only. Threading can separate an unknown
    // register value from its apparent use on a mutually exclusive path.
    if !matches!(original, Err(ShaderError::Unsupported { .. })) {
        return original;
    }
    let edges = threading::constant_edges(p, st);
    if edges.is_empty() {
        return original;
    }
    let p = ir::thread_edges(p, &edges)?;
    let st = structure::structure(&p)?;
    let io = io::raise(&p, native)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    emit_program(c, native, &p, &st, &io, &res)
}

/// `p` translated with the joins of its descriptors chosen by control flow copied for each way
/// in ([`ir::split_joins`]), so that each copy holds one descriptor; again while the choice
/// moves on to a later join (a use further down), a few times at most. `None` unless a form
/// translates.
fn split_choices(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    res: &resource::Resources,
) -> Option<Result<(HostShader, Option<u32>), ShaderError>> {
    /// The joins where a descriptor is chosen from what a heap index cannot stand for: a way
    /// in that brings neither a loaded descriptor nor an earlier join's choice.
    fn joins(res: &resource::Resources) -> Vec<usize> {
        fn walk(s: &resource::Source, out: &mut Vec<usize>) {
            use resource::Source;
            if let Source::Phi { block, args } = s {
                let other = |a: &Source| !matches!(a, Source::Loaded { .. } | Source::Phi { .. });
                if args.iter().any(other) && !out.contains(block) {
                    out.push(*block);
                }
                for a in args {
                    walk(a, out);
                }
            }
        }
        let mut out = Vec::new();
        for d in &res.descriptors {
            walk(&d.source, &mut out);
        }
        out
    }
    let mut form = ir::split_joins(p, &joins(res))?;
    for _ in 0..4 {
        let st = structure::structure(&form).ok()?;
        let io = io::raise(&form, native).ok()?;
        let res = resource::track(&form, &native.layout, native.stage, Some(&st)).ok()?;
        match emit_program(c, native, &form, &st, &io, &res) {
            Err(ShaderError::Unsupported { what, .. }) if what == lower::CHOSEN => {
                form = ir::split_joins(&form, &joins(&res))?;
            }
            Ok(done) => return Some(Ok(done)),
            Err(_) => return None,
        }
    }
    None
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) with the per-lane
/// branches around its cross-lane code taken wave-wide ([`structure::structure_wide`]): the
/// lowering names the blocks where the two host waves must meet and could not
/// (`lower::take_needs`), the branches whose regions hold them are widened, and so on until
/// it translates or a branch cannot be widened. Only where a thread group is one console
/// wave: with several, the waves of a group would decide differently and a barrier inside
/// such a branch would wait for threads that never come.
fn widen(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    why: bool,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    const NOT: ShaderError = ShaderError::Unsupported {
        offset: 0,
        what: "wave-wide branches in a thread group of several console waves",
    };
    match native.io {
        // (a program whose waves are the host's meets no one: no barrier, any group)
        crate::native::StageIo::Cs(_) if !(native.wave64 && lower::host_max_wave() == 32) => {}
        crate::native::StageIo::Cs(cs) if cs.threads.iter().product::<u32>() == 64 => {}
        crate::native::StageIo::Cs(cs) => {
            if why {
                eprintln!("WAVE64-WIDE not tried: thread groups of {:?}", cs.threads);
            }
            return Err(NOT);
        }
        _ => return Err(NOT),
    }
    let mut wide = std::collections::HashSet::new();
    loop {
        let st = structure::structure_wide(p, &wide)?;
        let io = io::raise(p, native)?;
        let res = resource::track(p, &native.layout, native.stage, Some(&st))?;
        lower::take_needs();
        let r = emit_program(c, native, p, &st, &io, &res);
        let needs = lower::take_needs();
        // (or translated for 64-lane waves still: shared memory read and written where not
        // every lane runs, whose blocks the lowering names too)
        let stuck = matches!(&r, Err(ShaderError::Unsupported { what, .. })
                if lower::needs_every_lane(what) || *what == lower::LANE_MASK && !needs.is_empty())
            || matches!(&r, Ok((_, Some(64)))) && !needs.is_empty();
        if !stuck {
            if why {
                eprintln!("WAVE64-WIDE {} branches taken wave-wide", wide.len());
            }
            return r;
        }
        let more: Vec<usize> = lower::branches_around(&st, &needs)
            .unwrap_or_default()
            .into_iter()
            .filter(|b| !wide.contains(b))
            .collect();
        if more.is_empty() {
            if why {
                eprintln!("WAVE64-WIDE stopped with {} branches wave-wide: a branch around it cannot be", wide.len());
            }
            return r;
        }
        wide.extend(more);
    }
}

/// `p` (a console wave64 compute program on a host of 32-lane waves) in the paired form
/// ([`lower::with_paired_lanes`]): each console wave run by one host wave of 32 lanes, each
/// thread two of its lanes, with every per-lane branch taken by the whole wave as the console
/// takes it ([`structure::structure_wide`]), so that a host wave's threads go the same way and
/// EXEC stays each lane's guard. The program's barriers are reached by whole host waves where
/// the console's waves reach them; the only barriers added are on entry, before the program,
/// where a group of several console waves numbers its waves (`Lower::wave_base`). A thread
/// group whose console waves are not full would need the lanes past its end kept out of every
/// effect: refused.
/// Descriptors and addresses stay those traced on the lanes' own paths (`res`, as for every
/// other form): the per-lane form rests on a lane that reads a scalar after a join having
/// come the way the wave did, and knowing less of a lane's way the wave-wide form would miss
/// some of them (a sampler set in a skip that only a wave with no lane left for it skips).
fn paired(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let crate::native::StageIo::Cs(cs) = native.io else {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "paired lanes outside compute",
        });
    };
    if cs.threads.iter().product::<u32>() % 64 != 0 {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "paired lanes in a thread group that does not fill its console waves",
        });
    }
    // every per-lane branch the wave's; again while that leaves another branch per lane
    let mut wide = std::collections::HashSet::new();
    let st = loop {
        let st = structure::structure_wide(p, &wide)?;
        let lanes: Vec<usize> = (0..st.exits.len())
            .filter(|b| !wide.contains(b))
            .filter(|&b| {
                matches!(st.exits[b], structure::LaneExit::Branch { when, .. }
                    if !st.bools.support(when).iter().all(|a| matches!(a, structure::Atom::Uniform(_))))
            })
            .collect();
        if lanes.is_empty() {
            break st;
        }
        wide.extend(lanes);
    };
    lower::with_paired_lanes(|| emit_program(c, native, p, &st, io, res))
}

/// The translated program, and the wave size it requires of the host.
fn emit_program(
    c: &Container,
    native: &NativeProgram,
    p: &ir::Program,
    st: &structure::Structured,
    io: &io::Io,
    res: &resource::Resources,
) -> Result<(HostShader, Option<u32>), ShaderError> {
    let sig = |fourcc| -> Result<Vec<container::SigElement>, ShaderError> {
        match c.part(fourcc) {
            Some(part) => signature(part.data),
            None => Ok(Vec::new()),
        }
    };
    let pixel = native.stage == HwStage::Ps;
    let mut inputs = sig(FourCC::ISG1)?;
    let mut outputs = sig(FourCC::OSG1)?;
    // Interpolation as DXC declares it by default; pixel inputs that are
    // read get the mode their barycentrics say.
    let interpolated = if pixel { &mut inputs } else { &mut outputs };
    for e in interpolated {
        e.interp = match (e.kind, e.comp) {
            (3, _) => 4,
            // Constant, as DXC declares it (the AMD compiler crashed on a
            // front face without a mode).
            (13, _) => 1,
            // Until a read says which mode (`lower`).
            (28, _) => 2,
            (0 | 6 | 7, 9) => 2,
            (0, _) => 1,
            _ => 0,
        };
    }
    // With a conservative depth output (SV_DepthLessEqual, GreaterEqual) DXIL
    // wants the position centroid (or per sample), as DXC declares it then.
    if pixel && outputs.iter().any(|e| matches!(e.kind, 18 | 19)) {
        for e in inputs.iter_mut().filter(|e| e.kind == 3) {
            e.interp = 5;
        }
    }
    // Per-primitive outputs are constant. The console never exports a
    // primitive id or cull flag a mesh shader writes (it culls with the
    // primitive export), so those rows are left out.
    let mut prims = sig(FourCC::PSG1)?;
    prims.retain(|e| !matches!(e.kind, 10 | 30));
    for e in &mut prims {
        e.interp = 1;
    }
    // A mesh group's id arrives multiplied by max(threads, vertices,
    // primitives) (the code divides by that); the thread count is in PSV0
    // from runtime info version 2 on.
    // shortcut: older containers fall back to the group's lane count, right
    // when the HLSL group fills its waves (the title's do).
    let mesh_stride = match &native.io {
        crate::native::StageIo::Ms(ms) => {
            let psv = c.part(FourCC::PSV0).map(|p| p.data);
            let threads = psv
                .filter(|d| crate::dxbc::u32_at(d, 0).is_ok_and(|n| n >= 48))
                .and_then(|d| crate::dxbc::u32_at(d, 4 + 36).ok());
            threads.map_or(ms.threads, |t| {
                t.max(ms.max_vertices).max(ms.max_primitives)
            })
        }
        _ => 0,
    };
    let ieee_mode = c
        .part(FourCC::DXIL)
        .and_then(|p| crate::native::float_mode_of(p.data, native.stage))
        .is_some_and(|m| m & (1 << 9) != 0);
    // (as `lower` decides it, counted for a program that translates)
    let early = match &native.io {
        crate::native::StageIo::Ps {
            db_shader_control, ..
        } => early_depth_of(*db_shader_control, &outputs, early_depth()),
        _ => EarlyDepth::NotAsked,
    };
    let l = lower::lower(&lower::Parts {
        native,
        p,
        st,
        io,
        res,
        inputs,
        outputs,
        prims,
        mesh_stride,
        ieee_mode,
    })?;
    let counted = match early {
        EarlyDepth::NotAsked => None,
        EarlyDepth::Given => Some(0),
        EarlyDepth::Off => Some(1),
        EarlyDepth::Exports => Some(2),
    };
    if let Some(n) = counted {
        EARLY_DEPTH_COUNTS[n].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(test)]
    LAST_BARRIER_MODES.set(l.inspect.barrier_modes.clone());
    let wave_size = l.wave_size;
    let shader = HostShader {
        stage: native.stage,
        dxil: l.dxil,
        user_data: l.user_data,
        static_samplers: l
            .samplers
            .iter()
            .enumerate()
            .map(|(n, &w)| {
                let mut s = StaticSampler::from_words(w);
                if l.cmp_samplers >> n & 1 != 0 {
                    s.filter |= 0x80;
                }
                s
            })
            .collect(),
        samplers: l.samplers,
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views.clone(),
        half_views: l.half_views,
        uint_views: l.uint_views,
    };
    Ok((shader, wave_size))
}

/// The rows of an `ISG1`/`OSG1` part.
fn signature(part: &[u8]) -> Result<Vec<container::SigElement>, ShaderError> {
    use crate::dxbc::u32_at;
    let count = u32_at(part, 0)? as usize;
    let base = u32_at(part, 4)? as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = base + 32 * i;
        let name_at = u32_at(part, at + 4)? as usize;
        let name = part
            .get(name_at..)
            .and_then(|s| s.split(|&b| b == 0).next())
            .ok_or(ShaderError::Malformed("signature name out of bounds"))?;
        let mask = *part
            .get(at + 24)
            .ok_or(ShaderError::Malformed("truncated"))?;
        if u32_at(part, at + 28)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a minimum-precision signature element",
            });
        }
        if u32_at(part, at)? != 0 {
            return Err(ShaderError::Unsupported {
                offset: 0,
                what: "a signature element of another stream",
            });
        }
        let kind = match u32_at(part, at + 12)? {
            0 => 0,
            1 => 3,
            2 => 6,
            3 => 7,
            4 => 4,
            5 => 5,
            6 => 1,
            7 => 10,
            8 => 2,
            9 => 13,
            10 => 12,
            64 => 16,
            65 => 17,
            66 => 14,
            67 => 19,
            68 => 18,
            69 => 20,
            70 => 15,
            23 => 28, // barycentrics
            25 => 30, // cull primitive
            _ => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: "a system value in the signature",
                });
            }
        };
        // 16-bit elements are declared 32-bit; reading or writing one
        // converts (16-bit values travel packed on the console).
        let raw = u32_at(part, at + 16)?;
        let comp = match (kind, raw) {
            // DXIL declares the front face a uint (the validator insists).
            (13, _) => 5,
            (_, 1 | 4) => 5,
            (_, 2 | 5) => 4,
            (_, 3 | 6) => 9,
            (_, c) => {
                return Err(ShaderError::Unsupported {
                    offset: 0,
                    what: match c {
                        0 => "a signature element of unknown type",
                        _ => "a 64-bit signature element",
                    },
                });
            }
        };
        let register = u32_at(part, at + 20)?;
        out.push(container::SigElement {
            name: String::from_utf8_lossy(name).into_owned(),
            index: u32_at(part, at + 8)?,
            kind,
            comp,
            interp: 0,
            row: (register != u32::MAX).then_some(register),
            col: mask.trailing_zeros().min(3) as u8,
            cols: mask.count_ones().max(1) as u8,
            usage: 0,
            half: (4..=6).contains(&raw),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::bitcode::Attr;
    use super::lower::LOOP_LIMIT;
    use super::parse_loop_limit;

    #[test]
    fn the_clean_up_switch_parses_or_runs_every_pass() {
        let all = super::bitcode::opt::ALL;
        assert_eq!(parse_shader_opt(None), all);
        assert_eq!(parse_shader_opt(Some("0")), 0);
        assert_eq!(parse_shader_opt(Some(" 1 ")), 1);
        assert_eq!(parse_shader_opt(Some("0x1")), 1);
        assert_eq!(parse_shader_opt(Some("0xffffffff")), all);
        assert_eq!(parse_shader_opt(Some("on")), all);
    }

    #[test]
    fn the_loop_limit_switch_parses_or_falls_back() {
        assert_eq!(parse_loop_limit(None), LOOP_LIMIT);
        assert_eq!(parse_loop_limit(Some("4096")), 4096);
        assert_eq!(parse_loop_limit(Some(" 0x1000 ")), 4096);
        assert_eq!(parse_loop_limit(Some("1")), 1);
        for bad in ["", "0", "-5", "lots", "0x", "4294967296"] {
            assert_eq!(parse_loop_limit(Some(bad)), LOOP_LIMIT, "{bad:?}");
        }
    }
    use super::container::SigElement;
    use super::shader::Shader;
    use super::*;
    use crate::native::{ComputeIo, StageIo};

    /// A pixel shader writing SV_StencilRef (channel y of `exp mrtz`).
    /// DXC sets ShaderFlags.StencilRef (bit 11) for a pixel shader whose
    /// output signature has SV_StencilRef, and the feature bit
    /// D3D_SHADER_FEATURE_STENCIL_REF (0x200) in SFI0; the validator checks
    /// both against the module.
    #[test]
    fn a_stencil_export_declares_the_stencil_ref_feature() {
        let words = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_0285,    // v_mov_b32 v1, 5
            0xF800_1883,
            0x0000_0100, // exp mrtz v0, v1, off, off done vm
            0xBF81_0000,
        ];
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let el = |name: &str, kind, comp| SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp,
            interp: 0,
            row: None,
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let osg1 =
            container::signature(&[el("SV_Depth", 17, 9), el("SV_StencilRef", 20, 5)], false);
        let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
        // dxil.dll, where there is one, checks the flags against the module.
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut out.dxil.clone()).unwrap();
        }
        let host = Container::parse(&out.dxil).unwrap();
        let sfi0 = host.part(FourCC::SFI0).unwrap().data;
        let features = u64::from_le_bytes(sfi0.try_into().unwrap());
        assert_ne!(features & 0x200, 0, "SFI0 {features:#x}: no StencilRef");
    }

    /// Which pixel programs keep the console's early depth test: those whose
    /// `DB_SHADER_CONTROL` asks for it and that write neither depth nor
    /// stencil, with the switch on.
    #[test]
    fn early_depth_is_given_where_the_console_tests_before_the_program() {
        let el = |kind| SigElement {
            name: "X".into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        };
        let target = [el(16)];
        let glass = 0x1450;
        assert_eq!(early_depth_of(glass, &target, true), EarlyDepth::Given);
        assert_eq!(early_depth_of(glass, &target, false), EarlyDepth::Off);
        assert_eq!(early_depth_of(0x50, &target, true), EarlyDepth::NotAsked);
        assert_eq!(early_depth_of(0, &target, true), EarlyDepth::NotAsked);
        assert_eq!(early_depth_of(glass | 1, &target, true), EarlyDepth::Exports);
        assert_eq!(early_depth_of(glass | 4, &target, true), EarlyDepth::Exports);
        for kind in 17..=20 {
            assert_eq!(
                early_depth_of(glass, &[el(16), el(kind)], true),
                EarlyDepth::Exports
            );
        }
    }

    /// A pixel program whose console code tests depth before it declares
    /// D3D12's early depth-stencil test (ShaderFlags bit 3) with
    /// `VICTORY_EARLY_DEPTH` on, and not with it off nor where the console
    /// tests after it.
    #[test]
    fn the_consoles_early_depth_test_is_declared_with_the_switch() {
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_EARLY_DEPTH"),
            "VICTORY_EARLY_DEPTH must be in VICTORY_SHADER_SWITCHES"
        );
        let translate = |db_shader_control: u32, on: bool| {
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(Some(on)));
            let words = [
                0x7E00_02F2u32, // v_mov_b32 v0, 1.0
                0xF800_180F,
                0x0000_0000, // exp mrt0, v0, v0, v0, v0 done vm
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 1,
                layout: vec![],
                used: vec![],
                io: StageIo::Ps {
                    inputs: vec![],
                    input_addr: 0,
                    db_shader_control,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let target = SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            let osg1 = container::signature(&[target], false);
            let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
            let c = Container::parse(&bytes).unwrap();
            let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let outputs = signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
            let lowered = lower::lower(&lower::Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs,
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap();
            let fp = translation_fingerprint();
            let before = early_depth_counts();
            let out = emit(&c, &native, &p, &st, &io, &res).unwrap();
            let after = early_depth_counts();
            EARLY_DEPTH_FOR_TESTS.with(|c| c.set(None));
            (lowered.early_depth, out.dxil, fp, before, after)
        };
        let (given, dxil, fp_on, before, after) = translate(0x1450, true);
        assert!(given, "asked for and switched on: declared");
        assert!(after[0] > before[0], "counted as given");
        let (off, _, fp_off, before, after) = translate(0x1450, false);
        assert!(!off, "switched off: the late test, as before");
        assert!(after[1] > before[1], "counted as left late");
        assert_ne!(fp_on, fp_off, "early depth switch joins translation_fingerprint");
        let (late, _, _, _, _) = translate(0, true);
        assert!(!late, "the console tests after the program: the late test");
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil.clone()).unwrap();
        }
        let _ = dxil;
    }

    /// A wave64 compute program that writes only EXEC's high dword
    /// (`s_mov_b32 exec_hi, 0`) before a vector instruction. The new mask was
    /// opaque and keyed by the unchanged low dword, so building its lane bit
    /// needed the mask's own value: lowering recursed until the stack
    /// overflowed, which takes the whole process down (found by
    /// random-input testing). Now that low dword, seen with two high
    /// dwords, has no mask, and the instruction fails like any other that
    /// cannot be expressed: its result is missing, and only a side effect
    /// that uses it would stop the translation.
    #[test]
    fn an_exec_high_write_does_not_overflow_the_stack() {
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, v0; s_endpgm
        let words = [0xBEFF_0380u32, 0x7E02_0300, 0xBF81_0000];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 2,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        if let Err(e) = emit(&c, &native, &p, &st, &io, &res) {
            assert!(e.to_string().contains("its own value"), "{e}");
        }
    }

    /// A wave64 compute program: `body`, then a store of v1 to a UAV.
    fn stores_v1(body: &[u32]) -> Result<(), ShaderError> {
        use crate::native::RootParam;
        use crate::{ResourceType, RootType, UsedResource};
        // s_mov_b32 s1, 0; s_load_dwordx4 s[8:11], s[0:1], 0
        let mut words = vec![0xBE81_0380, 0xF408_0200, 0xFA00_0000];
        words.extend_from_slice(body);
        // v_lshlrev_b32 v3, 2, v0; buffer_store_dword v1, v3, s[8:11], 0 offen;
        // s_endpgm
        words.extend_from_slice(&[0x3406_0082, 0xE070_1000, 0x8002_0103, 0xBF81_0000]);
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 4,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2,
                threads: [64, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        let container = crate::dxbc::build(&[]);
        let c = Container::parse(&container).unwrap();
        emit(&c, &native, &p, &st, &io, &res).map(|_| ())
    }

    /// The high dword of a wave64 mask rewritten alone (`s_mov_b32 vcc_hi`
    /// or `exec_hi`): lanes 32-63 took the mask the low dword was first
    /// written with (the compare's, EXEC's on entry). Now the store refuses;
    /// without the write it translates.
    #[test]
    fn a_mask_whose_high_dword_is_rewritten_is_refused() {
        // v_cmp_eq_u32 vcc, 0, v0; v_mov_b32 v2, 11; v_cndmask_b32 v1, 0, v2, vcc
        let select = [0x7D84_0080, 0x7E04_028B, 0x0202_0480];
        // The same with v_add_co_ci_u32 v1, vcc, 0, v2, vcc.
        let carry = [0x7D84_0080, 0x7E04_028B, 0x5002_0480];
        // v_mov_b32 v1, 7
        let mov = [0x7E02_0287];
        for body in [&select[..], &carry, &mov] {
            stores_v1(body).unwrap();
        }
        // s_mov_b32 vcc_hi, 0 after the compare.
        let select_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x0202_0480];
        let carry_hi = [0x7D84_0080, 0xBEEB_0380, 0x7E04_028B, 0x5002_0480];
        // s_mov_b32 exec_hi, 0; v_mov_b32 v1, 7, then the same after
        // s_mov_b64 s[2:3], exec.
        let exec_hi = [0xBEFF_0380, 0x7E02_0287];
        let exec_hi_saved = [0xBE82_047E, 0xBEFF_0380, 0x7E02_0287];
        for body in [&select_hi[..], &carry_hi, &exec_hi, &exec_hi_saved] {
            assert!(stores_v1(body).is_err(), "{body:x?}");
        }
    }

    /// `ds_bpermute_b32` stores nothing: each lane reads the lane its address
    /// names. It stopped as "LDS the program does not allocate" (sticky lips)
    /// or "an LDS operation" (the checkerboard shadow masks).
    #[test]
    fn a_backward_permute_reads_the_lane_its_address_names() {
        // v_mov_b32 v2, 11; ds_bpermute_b32 v1, v0, v2
        stores_v1(&[0x7E04_028B, 0xDACC_0000, 0x0100_0200]).unwrap();
    }

    /// A carry-in reading a join of compares after a divergent branch. A
    /// lane that skipped the inner compare has VCC clear there (VOPC clears
    /// inactive lanes), not the first compare's bit, so the join is no
    /// per-lane phi: lowering refuses it.
    #[test]
    fn a_carry_in_from_a_divergent_join_is_refused() {
        let body = [
            0x7E04_028B, // v_mov_b32 v2, 11
            0x7D84_0080, // v_cmp_eq_u32 vcc, 0, v0
            0xBE82_376A, // s_andn1_saveexec_b64 s[2:3], vcc
            0xBF88_0001, // s_cbranch_execz 1
            0x7D84_0081, // v_cmp_eq_u32 vcc, 1, v0
            0x88FE_027E, // s_or_b64 exec, exec, s[2:3]
            0x5002_0480, // v_add_co_ci_u32 v1, vcc, 0, v2, vcc
        ];
        let e = stores_v1(&body).unwrap_err().to_string();
        assert!(e.contains("a carry-in from an untracked mask"), "{e}");
    }

    /// A pixel shader writing a constant colour.
    #[cfg(windows)]
    fn constant_color() -> Vec<u8> {
        let mut s = Shader::new(true);
        s.outputs.push(SigElement {
            name: "SV_Target".into(),
            index: 0,
            kind: 16,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 15,
            half: false,
        });
        let b = s.entry;
        for (c, v) in [1.0f32, 0.5, 0.25, 1.0].into_iter().enumerate() {
            let args = [
                s.m.i32(0),
                s.m.i32(0),
                s.m.i8(c as u8),
                s.m.f32(v.to_bits()),
            ];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
        s.m.terminate(b, super::bitcode::Term::Ret);
        s.finish()
    }

    #[test]
    #[cfg(windows)]
    fn stub_pipeline_is_created() {
        let Ok(host) = super::host::Host::new(false) else {
            eprintln!("no SM 6.6 device; skipped");
            return;
        };
        let ps = super::HostShader {
            stage: crate::HwStage::Ps,
            dxil: constant_color(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            uint_views: Vec::new(),
        };
        let file = |var: &str, stage| {
            std::env::var(var).ok().map(|p| super::HostShader {
                stage,
                dxil: std::fs::read(p).unwrap(),
                user_data: Vec::new(),
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                uint_views: Vec::new(),
            })
        };
        let ps = file("VICTORY_REF_PS", crate::HwStage::Ps).unwrap_or(ps);
        let vs = file("VICTORY_REF_VS", crate::HwStage::Vs)
            .unwrap_or_else(|| super::host::stub_vs(&ps).unwrap());
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut vs.dxil.clone()).unwrap();
        }
        host.pipeline(&vs, &ps).unwrap();
        // The runtime checks the container hash: no hash or a wrong one is
        // refused. (Recent runtimes also take sixteen 0x01 bytes, a bypass
        // value; ours works with older ones too.)
        let mut wrong = ps.dxil[4..20].to_vec();
        wrong[0] ^= 1;
        for digest in [&[0u8; 16][..], &wrong] {
            let mut other = ps.clone();
            other.dxil[4..20].copy_from_slice(digest);
            assert!(
                host.pipeline(&vs, &other).is_err(),
                "digest {digest:02x?} accepted"
            );
        }
    }

    #[test]
    #[cfg(windows)]
    fn constant_color_validates() {
        let mut c = constant_color();
        let path = super::validator::Validator::default_path();
        let Ok(mut v) = super::validator::Validator::load(path.as_deref()) else {
            eprintln!("no dxil.dll; skipped");
            return;
        };
        let ours = c[4..20].to_vec();
        v.validate(&mut c).unwrap();
        assert_eq!(c[4..20], ours[..], "our hash differs from the validator's");
    }

    /// A pixel shader interpolating at sample positions (PERSP_SAMPLE
    /// barycentrics, `SPI_PS_INPUT_ADDR` bit 0) runs at sample frequency:
    /// DXC's PSV0 says so in PSInfo.SampleFrequency (runtime info byte 1)
    /// whenever an input is interpolated per sample.
    #[test]
    fn sample_interpolated_inputs_set_psv_sample_frequency() {
        let words = [
            0xC808_0000u32, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,    // v_interp_p2_f32 v2, v1, attr0.x
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            0xBF81_0000,
        ];
        let psv_of = |input_addr: u32| {
            let native = super::NativeProgram {
                stage: super::HwStage::Ps,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: crate::native::StageIo::Ps {
                    inputs: vec![crate::native::PsInput {
                        usage: crate::native::Usage::Generic,
                        row: 0,
                        mask: 0b1111,
                        attr: 0,
                        flat: false,
                        fp16: false,
                        pack2: false,
                        row2: 0,
                    }],
                    input_addr,
                    db_shader_control: 0,
                    patches: vec![],
                },
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let el = |name: &str, kind, usage| SigElement {
                name: name.into(),
                index: 0,
                kind,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage,
                half: false,
            };
            let isg1 = super::container::signature(&[el("TEXCOORD", 0, 0)], true);
            let osg1 = super::container::signature(&[el("SV_Target", 16, 15)], false);
            let bytes =
                crate::dxbc::build(&[(super::FourCC::ISG1, &isg1), (super::FourCC::OSG1, &osg1)]);
            let c = super::Container::parse(&bytes).unwrap();
            let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let res =
                crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = crate::io::raise(&p, &native).unwrap();
            let out = super::emit(&c, &native, &p, &st, &io, &res).unwrap();
            // dxil.dll, where there is one, checks PSV0 against the module.
            #[cfg(windows)]
            if let Ok(mut v) = super::validator::Validator::load(
                super::validator::Validator::default_path().as_deref(),
            ) {
                v.validate(&mut out.dxil.clone()).unwrap();
            }
            let host = super::Container::parse(&out.dxil).unwrap();
            host.part(super::FourCC::PSV0).unwrap().data.to_vec()
        };
        // Runtime info starts after its size; PSInfo is {DepthOutput, SampleFrequency}.
        let center = psv_of(1 << 1);
        assert_eq!(center[4 + 1], 0, "center interpolation is per pixel");
        let sample = psv_of(1 << 0);
        assert_eq!(sample[4 + 1], 1, "PSInfo.SampleFrequency");
    }

    /// A pixel shader reading channel z of an input whose element starts at
    /// w. Looking the channel up subtracted the element's first channel
    /// before checking the channel lies in it, so in a build with overflow
    /// checks (tests, debug) any read below an element that starts at z or
    /// w panicked, whichever row it was in (found by random-input testing).
    #[test]
    fn reading_a_channel_below_an_input_element_does_not_underflow() {
        // v_interp_mov_f32 v3, p0, attr0.z; s_endpgm
        let words = [0xC80E_0202u32, 0xBF81_0000];
        let native = super::NativeProgram {
            stage: super::HwStage::Ps,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: crate::native::StageIo::Ps {
                inputs: vec![crate::native::PsInput {
                    usage: crate::native::Usage::Generic,
                    row: 0,
                    mask: 0b1000,
                    attr: 0,
                    flat: false,
                    fp16: false,
                    pack2: false,
                    row2: 0,
                }],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let w_only = SigElement {
            name: "TEXCOORD".into(),
            index: 0,
            kind: 0,
            comp: 9,
            interp: 0,
            row: Some(0),
            col: 3,
            cols: 1,
            usage: 0,
            half: false,
        };
        let isg1 = super::container::signature(&[w_only], true);
        let bytes = crate::dxbc::build(&[(super::FourCC::ISG1, &isg1)]);
        let c = super::Container::parse(&bytes).unwrap();
        let p = crate::ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        // Translated or refused with a reason; it must not panic.
        let _ = super::emit(&c, &native, &p, &st, &io, &res);
    }

    #[test]
    fn valu_div_f32_sequence_executes_on_gpu() {
        let words: &[u32] = &[
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0x340E_0083, // v_lshlrev_b32 v7, 3, v0
            0xE034_1000,
            0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
            0xD56D_6A03,
            0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
            0xD56D_1008,
            0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
            0x7E08_5503, // v_rcp_f32 v4, v3
            0xD54B_0005,
            0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
            0xD54B_0004,
            0x0412_0905, // v_fma_f32 v4, v5, v4, v4
            0x100A_0908, // v_mul_f32 v5, v8, v4
            0xD54B_0006,
            0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
            0xD56F_0004,
            0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
            0xD55F_0001,
            0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
            0x340E_0082, // v_lshlrev_b32 v7, 2, v0
            0xE070_1000,
            0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let native = super::NativeProgram {
            stage: super::HwStage::Cs,
            wave64: false,
            vgprs: 9,
            layout: vec![
                crate::RootParam {
                    root: crate::RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 4,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                crate::RootParam {
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 4,
                    slot: 1,
                },
            ],
            used: vec![
                crate::UsedResource {
                    kind: crate::ResourceType::Srv,
                    root: crate::RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
                crate::UsedResource {
                    kind: crate::ResourceType::Uav,
                    root: crate::RootType::Table,
                    table_offset_dwords: 8,
                    lower_bound: 0,
                    stride: 4,
                    dwords: 4,
                    user_data: 4,
                    slot: 1,
                },
            ],
            io: crate::native::StageIo::Cs(crate::native::ComputeIo {
                rsrc2: 5 << 1,
                threads: [7, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
            ieee_mode: false,
        })
        .unwrap();
        let mut dxil = l.dxil;
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut dxil).unwrap();
        }
        #[cfg(windows)]
        if let Ok(host) = super::host::Host::new(false) {
            let cs = super::HostShader {
                stage: super::HwStage::Cs,
                dxil,
                user_data: l.user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: l.root_cbvs,
                root_srvs: l.root_srvs,
                root_uavs: l.root_uavs,
                root_indexed_views: Vec::new(),
                half_views: l.half_views,
                uint_views: l.uint_views,
            };
            let (root, pso) = host.compute_pipeline(&cs).unwrap();
            let inputs: Vec<u32> = [
                7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35,
            ]
            .into_iter()
            .map(f32::to_bits)
            .collect();
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &super::host::Dispatch {
                        roots: vec![(0, super::host::Root::Constants(vec![0, 0, 0, 0, 0]))],
                        views: &[
                            super::host::View::Buffer {
                                data: &inputs,
                                stride: super::host::Stride::Raw,
                            },
                            super::host::View::RawUav(64),
                        ],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap();
            let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
            assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "got {:?}", got);
            assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits());
            assert!(
                (got[2] - 1e-35).abs() <= 1e-40,
                "lane 2 got {:?} ({:#x})",
                got[2],
                out[0][2]
            );
            assert!(
                (got[3] - 10.0).abs() < 1e-5,
                "lane 3 got {:?} ({:#x})",
                got[3],
                out[0][3]
            );
            assert_eq!(out[0][4], 0xFFC0_0000);
            assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits());
            assert!(
                (got[6] - (-1.0)).abs() < 1e-6,
                "lane 6 got {:?} ({:#x})",
                got[6],
                out[0][6]
            );
        }
    }
}

#[cfg(test)]
mod atomic_tests {
    use super::*;
    use crate::native::{ComputeIo, RootParam, StageIo};

    #[test]
    fn heap_texture_atomic_widths() {
        // A synthetic compute shader loads a 2D UAV from a root table,
        // compares or adds at (0, 0), then uses the returned register(s).
        for (opcode, mask, wide) in [
            (16u32, 3, false),
            (16, 15, true),
            (17, 1, false),
            (17, 3, true),
        ] {
            let words = [
                0xBE81_0380, // s_mov_b32 s1, 0 (table address high)
                0xF40C_0200,
                0xFA00_0000, // s_load_dwordx8 s[8:15], s[0:1], 0
                0x7E00_0280,
                0x7E02_0280, // v0, v1 = coordinates
                0x7E04_0281,
                0x7E06_0282,
                0x7E08_0283,
                0x7E0A_0284, // v2..v5 = 1..4
                0xF000_2008 | opcode << 18 | mask << 8,
                0x0002_0200,
                // Use the old value in a second atomic at the same location.
                0xF044_0008 | (if wide { 3 } else { 1 }) << 8,
                0x0002_0200,
                0xBF81_0000,
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 6,
                layout: vec![RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                }],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 2,
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let bytes = crate::dxbc::build(&[]);
            let shader = emit(
                &Container::parse(&bytes).unwrap(),
                &native,
                &p,
                &structure::structure(&p).unwrap(),
                &io::raise(&p, &native).unwrap(),
                &resource::track(&p, &native.layout, native.stage, None).unwrap(),
            )
            .unwrap();
            let container = Container::parse(&shader.dxil).unwrap();
            let features = u64::from_le_bytes(
                container
                    .part(FourCC::SFI0)
                    .unwrap()
                    .data
                    .try_into()
                    .unwrap(),
            );
            let required = 0x1040_8000; // heap atomics, typed atomics, Int64Ops
            assert_eq!(features & required, if wide { required } else { 0 });
            #[cfg(windows)]
            if let Ok(mut v) =
                validator::Validator::load(validator::Validator::default_path().as_deref())
            {
                v.validate(&mut shader.dxil.clone()).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod barycentric_tests {
    use super::container::SigElement;
    use super::*;
    use crate::native::{PsInput, ResourceType, RootParam, RootType, StageIo, Usage, UsedResource};

    /// `SPI_PS_INPUT_ADDR` bits: PERSP_CENTER, LINEAR_CENTER.
    const PERSP_CENTER: u32 = 1 << 1;
    const LINEAR_CENTER: u32 = 1 << 5;

    /// `exp mrt0, v<r>, v<r>, v<r>, v<r> done vm`.
    fn exp_mrt0(r: u32) -> [u32; 2] {
        [0xF800_180F, r * 0x0101_0101]
    }

    /// VOP2 `v_add_f32 v<dst>, v<a>, v<b>`.
    fn v_add_f32(dst: u32, a: u32, b: u32) -> u32 {
        3 << 25 | dst << 17 | b << 9 | (256 + a)
    }

    fn element(name: &str, kind: u8, row: u32) -> SigElement {
        SigElement {
            name: name.into(),
            index: 0,
            kind,
            comp: 9,
            interp: 0,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: false,
        }
    }

    /// Translates a pixel program with the input VGPRs `input_addr`
    /// enables and one float4 TEXCOORD0 attribute (attr 0, row 0).
    fn pixel(words: &[u32], input_addr: u32) -> Result<HostShader, ShaderError> {
        pixel_of(words, input_addr, false, Vec::new(), Vec::new())
    }

    /// [`pixel`] with TEXCOORD0 a 16-bit attribute when `fp16` (one value in the low half of
    /// each dword), and the root parameters `layout` and used resources `used`.
    fn pixel_of(
        words: &[u32],
        input_addr: u32,
        fp16: bool,
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
    ) -> Result<HostShader, ShaderError> {
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout,
            used,
            io: StageIo::Ps {
                inputs: vec![PsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1111,
                    attr: 0,
                    flat: false,
                    fp16,
                    pack2: false,
                    row2: 0,
                }],
                input_addr,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let isg1 = container::signature(&[element("TEXCOORD", 0, 0)], true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        emit(&c, &native, &p, &st, &io, &res)
    }

    /// The translation's `SFI0` features and `ISG1` rows.
    fn parts(shader: &HostShader) -> (u64, Vec<SigElement>) {
        let c = Container::parse(&shader.dxil).unwrap();
        let sfi0 = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
        (
            u64::from_le_bytes(sfi0),
            signature(c.part(FourCC::ISG1).unwrap().data).unwrap(),
        )
    }

    fn validate(shader: &HostShader) {
        #[cfg(windows)]
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            v.validate(&mut shader.dxil.clone()).unwrap();
        }
        let _ = shader;
    }

    /// Custom interpolation reads I and J (v0, v1 with PERSP_CENTER) as
    /// plain floats: they are channels y and z of `SV_Barycentrics`, the
    /// weights of vertices 1 and 2.
    #[test]
    fn barycentrics_read_as_values_are_sv_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        let bary: Vec<_> = inputs.iter().filter(|e| e.kind == 28).collect();
        assert_eq!(bary.len(), 1, "{inputs:?}");
        assert_eq!((bary[0].index, bary[0].col, bary[0].cols), (0, 0, 3));
        // Not packed: the validator wants packing location -1.
        assert_eq!(bary[0].row, None);
        // Only y and z (I and J) are read.
        let isg1 = Container::parse(&shader.dxil).unwrap();
        let isg1 = isg1.part(FourCC::ISG1).unwrap().data;
        let rw: Vec<u8> = (0..2).map(|k| isg1[8 + 32 * k + 25]).collect();
        assert!(rw.contains(&0b110), "{rw:?}");
        validate(&shader);
    }

    /// `VICTORY_NAN_GUARD=1` (Neptune 25fbf69, via Slaktarn700/SlaktarnVI): a float colour
    /// export is tested for NaN and infinity; off, the export is as it was.
    #[test]
    fn the_nan_guard_changes_only_colour_exports_it_is_asked_for() {
        let [e0, e1] = exp_mrt0(2);
        let words = [v_add_f32(2, 0, 1), e0, e1, 0xBF81_0000];
        let with = |on: bool| {
            let was = lower::TEST_NAN_GUARD.replace(Some(on));
            let shader = pixel(&words, PERSP_CENTER);
            lower::TEST_NAN_GUARD.set(was);
            shader.unwrap()
        };
        let (off, on) = (with(false), with(true));
        assert_ne!(off.dxil, on.dxil, "no NaN guard on the colour export");
        assert_eq!(off.dxil, with(false).dxil, "off is deterministic");
        validate(&on);
    }

    /// A 16-bit result written over a first interpolation half's register
    /// (`v_fma_mixlo_f16` keeps the other half): the second half evaluates the pair, and
    /// what the first half leaves in the half kept is no number the code reads.
    #[test]
    fn a_half_written_over_a_first_interpolation_half_translates() {
        let [e0, e1] = exp_mrt0(4);
        let words = [
            0xD742_0002,
            0x0002_0000, // v_interp_p1ll_f16 v2, v0, attr0.x
            0xD75A_0003,
            0x040A_0200, // v_interp_p2_f16 v3, v1, attr0.x, v2
            0xCC21_0002,
            0x0A01_E503, // v_fma_mixlo_f16 v2, sel_lo(v3), 1.0, 0
            0x7E08_1702, // v_cvt_f32_f16 v4, v2
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel_of(&words, PERSP_CENTER, true, Vec::new(), Vec::new()).unwrap();
        validate(&shader);
    }

    /// A level-of-detail query of a 2D array texture: the layer is no coordinate of the
    /// level, and DXIL wants it undefined (the validator refused three of the title's
    /// deferred programs: "out of bound coord must be undef").
    #[test]
    fn a_level_query_of_an_array_leaves_the_layer_out() {
        // A table of textures at s0, one of samplers at s1.
        let table = |user_data| RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let range = |kind, dwords, user_data| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords,
            user_data,
            slot: user_data,
        };
        let [e0, e1] = exp_mrt0(4);
        let words = [
            0xBE82_0300, // s_mov_b32 s2, s0
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0101,
            0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], null
            0xBE8C_0301, // s_mov_b32 s12, s1
            0xBE8D_0380, // s_mov_b32 s13, 0
            0xF408_0406,
            0xFA00_0000, // s_load_dwordx4 s[16:19], s[12:13], null
            0x7E04_0280, // v_mov_b32 v2, 0 (layer 0)
            0xF180_0328,
            0x0081_0400, // image_get_lod v[4:5], v[0:2], s[4:11], s[16:19] dmask:0x3 2D array
            e0,
            e1,
            0xBF81_0000,
        ];
        let layout = vec![table(0), table(1)];
        let used = vec![range(ResourceType::Srv, 8, 0), range(ResourceType::Sampler, 4, 1)];
        let shader = pixel_of(&words, PERSP_CENTER, false, layout, used).unwrap();
        validate(&shader);
    }

    /// A pixel program ordered by primitive (POPS, the title's pedestrian cut-out
    /// programs): it takes part in the ordering, waits for the overlapping waves to leave
    /// the section, reads and writes a texture, and says it is done. The wait goes; the
    /// texture is a rasterizer-ordered view.
    #[test]
    fn an_ordered_pixel_program_writes_through_a_rasterizer_ordered_view() {
        let [e0, e1] = exp_mrt0(4);
        let words = [
            0xBE82_0300, // s_mov_b32 s2, s0
            0xBE83_0380, // s_mov_b32 s3, 0
            0xF40C_0101,
            0xFA00_0000, // s_load_dwordx8 s[4:11], s[2:3], null
            0xBA80_1019,
            0x0000_0001, // s_setreg_imm32_b32 hwreg(HW_REG_POPS_PACKER, 0, 3), 1
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0xBF85_0004, // s_cbranch_scc1 -> past the wait
            0xBF8E_FFFF, // s_sleep 0xffff
            0x810C_01EF, // s_add_i32 s12, src_pops_exiting_wave_id, s1
            0xBF0A_0C01, // s_cmp_lt_u32 s1, s12
            0xBF84_FFFC, // s_cbranch_scc0 -> s_sleep
            0x7E04_0280, // v_mov_b32 v2, 0
            0x7E06_0280, // v_mov_b32 v3, 0
            0xF000_3F08,
            0x0001_0402, // image_load v[4:7], v[2:3], s[4:11] dmask:0xf 2D unorm glc
            0xF020_3F08,
            0x0001_0402, // image_store v[4:7], v[2:3], s[4:11] dmask:0xf 2D unorm glc
            0xBF90_0007, // s_sendmsg(MSG_ORDERED_PS_DONE)
            e0,
            e1,
            0xBF81_0000,
        ];
        let param = |root, sgprs, user_data| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot: user_data,
        };
        let layout = vec![param(RootType::Table, 1, 0), param(RootType::Constants, 1, 1)];
        let used = vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }];
        let shader = pixel_of(&words, PERSP_CENTER, false, layout, used).unwrap();
        let (features, _) = parts(&shader);
        assert_ne!(features & 0x1000, 0, "no rasterizer-ordered views");
        validate(&shader);
    }

    /// Two kinds of barycentrics read directly: one element per mode.
    #[test]
    fn two_barycentric_modes_get_two_elements() {
        // v0-v1 perspective i, j; v2-v3 linear i, j.
        let [e0, e1] = exp_mrt0(4);
        let words = [v_add_f32(4, 0, 3), e0, e1, 0xBF81_0000];
        let shader = pixel(&words, PERSP_CENTER | LINEAR_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        let mut indices: Vec<u32> = inputs
            .iter()
            .filter(|e| e.kind == 28)
            .map(|e| e.index)
            .collect();
        indices.sort();
        assert_eq!(indices, [0, 1], "{inputs:?}");
        validate(&shader);
    }

    /// I and J only fed to `v_interp_*` stay host interpolation: no
    /// barycentrics are declared.
    #[test]
    fn interpolation_alone_declares_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_eq!(features & 0x2_0000, 0);
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        validate(&shader);
    }

    /// Both: the attribute is interpolated and J is used as a value.
    #[test]
    fn interpolation_and_a_barycentric_value_together() {
        let [e0, e1] = exp_mrt0(3);
        let words = [
            0xC808_0000,        // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001,        // v_interp_p2_f32 v2, v1, attr0.x
            v_add_f32(3, 2, 1), // v3 = attribute + j
            e0,
            e1,
            0xBF81_0000,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        validate(&shader);
    }
    /// The `PSV0` interpolation mode of TEXCOORD0 (row 0, x-w, float).
    fn texcoord_mode(shader: &HostShader) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let row = [1, 0, 0x44, 0, 3];
        let at = psv.windows(5).position(|w| w == row).unwrap();
        psv[at + 5]
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// An interpolation whose i is computed (`v_mul_f32 v3, 0.5, v0`) reads
    /// the attribute's vertices: TEXCOORD0 becomes constant, read with
    /// `attributeAtVertex`; i and j are `SV_Barycentrics` values.
    #[test]
    fn computed_barycentrics_read_the_vertices() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x1006_00F0, // v_mul_f32 v3, 0.5, v0
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// Weights from constants alone: the vertices, no `SV_Barycentrics`.
    #[test]
    fn constant_weights_need_no_barycentrics() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0x7E06_02F0, // v_mov_b32 v3, 0.5
            0xC808_0003, // v_interp_p1_f32 v2, v3, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (features, inputs) = parts(&shader);
        assert_ne!(features & 0x2_0000, 0, "no Barycentrics feature");
        assert!(inputs.iter().all(|e| e.kind != 28), "{inputs:?}");
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The same attribute interpolated with the loaded i and j and with a
    /// computed j: both from its vertices, the first weighed with
    /// `SV_Barycentrics`.
    #[test]
    fn computed_and_loaded_barycentrics_on_one_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC810_0100, // v_interp_p1_f32 v4, v0, attr0.y
            0xC811_0101, // v_interp_p2_f32 v4, v1, attr0.y
            0x1006_02F0, // v_mul_f32 v3, 0.5, v1
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0003, // v_interp_p2_f32 v2, v3, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        let (_, inputs) = parts(&shader);
        assert_eq!(inputs.iter().filter(|e| e.kind == 28).count(), 1);
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
    }

    /// The `PSV0` interpolation mode of the element at `row`, `col` with `cols` columns and
    /// signature component type `comp` (1 u32, 3 f32).
    fn mode_at(shader: &HostShader, row: u8, col: u8, cols: u8, comp: u8) -> u8 {
        let c = Container::parse(&shader.dxil).unwrap();
        let psv = c.part(FourCC::PSV0).unwrap().data;
        let element = [1, row, 0x40 | col << 4 | cols, 0, comp];
        let at = psv.windows(5).position(|w| w == element).unwrap();
        psv[at + 5]
    }

    /// A program of `stage` with the signature parts `isg1`, `osg1` and stage data `io`.
    fn translate_with(
        stage: HwStage,
        words: &[u32],
        io: StageIo,
        isg1: &[SigElement],
        osg1: &[SigElement],
    ) -> HostShader {
        let native = NativeProgram {
            stage,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let isg1 = container::signature(isg1, true);
        let osg1 = container::signature(osg1, false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let st = structure::structure(&p).unwrap();
        emit(&c, &native, &p, &st, &io, &res).unwrap()
    }

    fn packed(name: &str, kind: u8, comp: u8, row: u32, col: u8, cols: u8) -> SigElement {
        SigElement {
            col,
            cols,
            comp,
            ..element(name, kind, row)
        }
    }

    /// VS_Transform_VfxVBuffer_AlphaClip's register 1: a float2 the console declared
    /// `nointerpolation` beside a uint2. The float's default, linear, packed two modes into
    /// the register (refused by the validator); it takes the uint's.
    #[test]
    fn a_vertex_output_beside_an_integer_takes_its_mode() {
        use crate::native::VsOutput;
        let words = [
            0x7E02_02F2, // v_mov_b32 v1, 1.0
            0x7E04_0287, // v_mov_b32 v2, 7
            0xF800_020F,
            0x0202_0101, // exp param0, v1, v1, v2, v2
            0xF800_08CF,
            0x0101_0101, // exp pos0, v1, v1, v1, v1 done
            S_ENDPGM,
        ];
        let io = StageIo::Vs {
            inputs: vec![],
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
        };
        let osg1 = [
            element("SV_Position", 3, 0),
            packed("TEXCOORD", 0, 9, 1, 0, 2),
            SigElement {
                index: 14,
                ..packed("TEXCOORD", 0, 5, 1, 2, 2)
            },
        ];
        let shader = translate_with(HwStage::Vs, &words, io, &[], &osg1);
        assert_eq!(mode_at(&shader, 1, 0, 2, 3), 1, "the float2");
        assert_eq!(mode_at(&shader, 1, 2, 2, 1), 1, "the uint2");
        validate(&shader);
    }

    /// The pixel side of that register: the program reads the uint2 at its provoking vertex
    /// (`v_interp_mov`, constant) and never the float2, whose default would be linear.
    #[test]
    fn an_unread_pixel_input_takes_the_mode_of_its_register() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC80A_0202, // v_interp_mov_f32 v2, p0, attr0.z
            e0,
            e1,
            S_ENDPGM,
        ];
        let io = StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0b1100,
                attr: 0,
                flat: true,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let isg1 = [
            packed("TEXCOORD", 0, 9, 0, 0, 2),
            SigElement {
                index: 14,
                ..packed("TEXCOORD", 0, 5, 0, 2, 2)
            },
        ];
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let shader = translate_with(HwStage::Ps, &words, io, &isg1, &[target]);
        assert_eq!(mode_at(&shader, 0, 0, 2, 3), 1, "the float2");
        assert_eq!(mode_at(&shader, 0, 2, 2, 1), 1, "the uint2");
        validate(&shader);
    }

    /// PS_PropFoliageDeferred_Fire_ExportDepth's register 9: a float the program never reads
    /// beside the front face (constant).
    #[test]
    fn an_unread_pixel_input_beside_the_front_face_is_constant() {
        let words = [
            0x7E04_02F2, // v_mov_b32 v2, 1.0
            0xF800_180F,
            0x0202_0202, // exp mrt0, v2, v2, v2, v2 done vm
            S_ENDPGM,
        ];
        let io = StageIo::Ps {
            inputs: vec![],
            input_addr: 1 << 12,
            db_shader_control: 0,
            patches: vec![],
        };
        let isg1 = [
            packed("TEXCOORD", 0, 9, 0, 0, 1),
            packed("SV_IsFrontFace", 13, 5, 0, 1, 1),
        ];
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let shader = translate_with(HwStage::Ps, &words, io, &isg1, &[target]);
        assert_eq!(mode_at(&shader, 0, 0, 1, 3), 1, "the float");
        validate(&shader);
    }

    /// P10 of an attribute the program interpolates is P1 - P0.
    #[test]
    fn p10_of_an_interpolated_attribute() {
        let [e0, e1] = exp_mrt0(2);
        let words = [
            0xC808_0000, // v_interp_p1_f32 v2, v0, attr0.x
            0xC809_0001, // v_interp_p2_f32 v2, v1, attr0.x
            0xC812_0000, // v_interp_mov_f32 v4, p10, attr0.x
            v_add_f32(2, 2, 4),
            e0,
            e1,
            S_ENDPGM,
        ];
        let shader = pixel(&words, PERSP_CENTER).unwrap();
        assert_eq!(texcoord_mode(&shader), 1);
        validate(&shader);
        // Alone, what the hardware holds is not known.
        let [e0, e1] = exp_mrt0(4);
        let words = [0xC812_0000, e0, e1, S_ENDPGM];
        assert!(pixel(&words, PERSP_CENTER).is_err());
    }

    /// A pixel program with TEXCOORD0..2 in rows 0..2 that reads only attribute 2's z
    /// (`v_interp_mov_f32 v2, p0, attr2.z`), translated with `linked` (`link_mesh`'s pixel
    /// side).
    fn linked_pixel(linked: link::Linked) -> Result<HostShader, ShaderError> {
        let [e0, e1] = exp_mrt0(2);
        let words = [0xC80A_0A02, e0, e1, S_ENDPGM];
        let input = |row: u8| PsInput {
            usage: Usage::Generic,
            row,
            mask: 0b1111,
            attr: row,
            flat: true,
            fp16: false,
            pack2: false,
            row2: row,
        };
        let native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![input(0), input(1), input(2)],
                input_addr: 0,
                db_shader_control: 0,
                patches: vec![],
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let texcoord = |i: u32| SigElement {
            index: i,
            ..element("TEXCOORD", 0, i)
        };
        let mut target = element("SV_Target", 16, 0);
        target.usage = 15;
        let isg1 = container::signature(&[texcoord(0), texcoord(1), texcoord(2)], true);
        let osg1 = container::signature(&[target], false);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &isg1), (FourCC::OSG1, &osg1)]);
        let c = Container::parse(&bytes).unwrap();
        let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
        let res = resource::track(&p, &native.layout, native.stage, None)?;
        let io = io::raise(&p, &native)?;
        let st = structure::structure(&p)?;
        link::with_linked(linked, || emit(&c, &native, &p, &st, &io, &res))
    }

    /// `link_mesh`'s pixel side: the inputs the program never reads leave its signature, the
    /// one it reads keeps its row and is read as the signature's first element now; leaving
    /// out an input it reads is refused.
    #[test]
    fn a_linked_pixel_program_declares_only_the_inputs_it_reads() {
        let rows = |s: &HostShader| -> Vec<(u32, Option<u32>)> {
            let c = Container::parse(&s.dxil).unwrap();
            let isg1 = signature(c.part(FourCC::ISG1).unwrap().data).unwrap();
            isg1.iter().map(|e| (e.index, e.row)).collect()
        };
        let whole = linked_pixel(link::Linked::default()).unwrap();
        assert_eq!(rows(&whole), [(0, Some(0)), (1, Some(1)), (2, Some(2))]);
        let unread = vec![("TEXCOORD".to_owned(), 0), ("texcoord".to_owned(), 1)];
        let linked = linked_pixel(link::Linked {
            inputs: unread,
            outputs: Vec::new(),
        })
        .unwrap();
        assert_eq!(rows(&linked), [(2, Some(2))]);
        // (dxil.dll checks each read against the element its id names)
        validate(&whole);
        validate(&linked);
        let read = linked_pixel(link::Linked {
            inputs: vec![("TEXCOORD".to_owned(), 2)],
            outputs: Vec::new(),
        });
        assert!(
            matches!(&read, Err(ShaderError::Unsupported { what, .. }) if *what == "an input left out of a linked pipeline read"),
            "{:?}",
            read.err()
        );
    }

    /// The other side, for a stage whose outputs a pixel program reads: an output left out is
    /// neither stored nor declared, the others keep their rows and are stored to their element
    /// as the signature numbers it now (SV_Position 0, TEXCOORD1 1).
    #[test]
    fn a_linked_stage_stores_only_the_outputs_it_keeps() {
        use crate::native::VsOutput;
        let words = [
            0x7E02_02F2, // v_mov_b32 v1, 1.0
            0x7E04_0287, // v_mov_b32 v2, 7
            0xF800_020F,
            0x0202_0101, // exp param0, v1, v1, v2, v2
            0xF800_021F,
            0x0101_0101, // exp param1, v1, v1, v1, v1
            0xF800_08CF,
            0x0101_0101, // exp pos0, v1, v1, v1, v1 done
            S_ENDPGM,
        ];
        let output = |row: u8, param: u8| VsOutput {
            usage: Usage::Generic,
            row,
            param,
            fp16: false,
            pack2: false,
        };
        let io = StageIo::Vs {
            inputs: vec![],
            outputs: vec![output(1, 0), output(2, 1)],
        };
        let osg1 = [
            element("SV_Position", 3, 0),
            element("TEXCOORD", 0, 1),
            SigElement {
                index: 1,
                ..element("TEXCOORD", 0, 2)
            },
        ];
        let linked = link::Linked {
            inputs: Vec::new(),
            outputs: vec![("TEXCOORD".to_owned(), 0)],
        };
        let shader = link::with_linked(linked, || translate_with(HwStage::Vs, &words, io, &[], &osg1));
        let c = Container::parse(&shader.dxil).unwrap();
        let out = signature(c.part(FourCC::OSG1).unwrap().data).unwrap();
        let rows: Vec<(&str, u32, Option<u32>)> = out.iter().map(|e| (e.name.as_str(), e.index, e.row)).collect();
        assert_eq!(rows, [("SV_Position", 0, Some(0)), ("TEXCOORD", 1, Some(2))]);
        validate(&shader);
    }

    #[test]
    fn spread_groups_splits_oversized_x_and_keeps_valid_or_disabled_dispatches() {
        // Within 65,535: unspread.
        assert_eq!(spread_groups(65_535, 1, 1, true), (0, 65_535, 65_535, 1, 1));
        assert_eq!(spread_groups(100, 2, 1, true), (0, 100, 100, 2, 1));
        // Disabled: unspread even when x > 65,535.
        assert_eq!(spread_groups(115_200, 1, 1, false), (0, 115_200, 115_200, 1, 1));
        // z != 1: cannot reuse z, stays unspread.
        assert_eq!(spread_groups(115_200, 1, 2, true), (0, 115_200, 115_200, 1, 2));
        // Oversized 1D / 2D (z == 1): spread evenly across z.
        assert_eq!(spread_groups(65_536, 1, 1, true), (32_768, 65_536, 32_768, 1, 2));
        assert_eq!(spread_groups(65_537, 1, 1, true), (32_769, 65_537, 32_769, 1, 2));
        assert_eq!(spread_groups(77_000, 1, 1, true), (38_500, 77_000, 38_500, 1, 2));
        assert_eq!(spread_groups(104_000, 1, 1, true), (52_000, 104_000, 52_000, 1, 2));
        assert_eq!(spread_groups(115_200, 1, 1, true), (57_600, 115_200, 57_600, 1, 2));
        assert_eq!(spread_groups(200_000, 3, 1, true), (50_000, 200_000, 50_000, 3, 4));
        // Beyond 65,535 * 65,535: cannot fit rows in z.
        assert_eq!(spread_groups(u32::MAX, 1, 1, true), (0, u32::MAX, u32::MAX, 1, 1));
    }

    #[test]
    fn compute_reading_group_id_x_requests_adjacent_spread_user_data() {
        use crate::native::{ComputeIo, RootParam};
        use crate::{ResourceType, UsedResource};
        // Minimal compute shader reading s6 (groupId.x via TGID_X_EN) and storing to a raw UAV.
        let words: Vec<u32> = vec![
            0xBE80_0000 | (5 << 16) | (0x03 << 8) | 0x80,          // s_mov_b32 s5, 0
            (0x3D << 26) | (0x02 << 18) | (8 << 6) | (4 >> 1),     // s_load_dwordx4 s[8:11], s[4:5], 0
            125 << 25,
            0x7E00_0000 | (1 << 17) | (0x001 << 9) | 6,            // v_mov_b32 v1, s6 (groupId.x)
            0x3404_0282,                                            // v_lshlrev_b32 v2, 2, v1
            0x7E00_0000 | (3 << 17) | (0x001 << 9) | 129,          // v_mov_b32 v3, 1
            0xBF8C_C07F,                                            // s_waitcnt lgkmcnt(0)
            (0x38 << 26) | (0x1C << 18) | (1 << 12),               // buffer_store_dword v3, v2, s[8:11], 0 offen
            (0x80 << 24) | ((8 >> 2) << 16) | (3 << 8) | 2,
            S_ENDPGM,
        ];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let make_native = |tgid_x: bool| NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (6 << 1) | if tgid_x { 1 << 7 } else { 0 },
                threads: [1, 1, 1],
            }),
            code: if tgid_x {
                code.clone()
            } else {
                // Does not read groupId.x: writes v0 (thread id) instead of s6.
                let no_gid: Vec<u32> = vec![
                    0xBE80_0000 | (5 << 16) | (0x03 << 8) | 0x80,
                    (0x3D << 26) | (0x02 << 18) | (8 << 6) | (4 >> 1),
                    125 << 25,
                    0x7E00_0000 | (1 << 17) | (0x001 << 9) | 256,
                    0x3404_0282,
                    0x7E00_0000 | (3 << 17) | (0x001 << 9) | 129,
                    0xBF8C_C07F,
                    (0x38 << 26) | (0x1C << 18) | (1 << 12),
                    (0x80 << 24) | ((8 >> 2) << 16) | (3 << 8) | 2,
                    S_ENDPGM,
                ];
                no_gid.iter().flat_map(|w| w.to_le_bytes()).collect()
            },
        };
        let lower_one = |native: &NativeProgram| {
            let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
            let io = io::raise(&p, native).expect("io::raise");
            lower::lower(&lower::Parts {
                native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: Vec::new(),
                outputs: Vec::new(),
                prims: Vec::new(),
                mesh_stride: 0,
                ieee_mode: false,
            })
            .expect("lower")
        };
        let spread = RootType::Other(USER_DISPATCH_SPREAD);
        let with_gid = lower_one(&make_native(true));
        let row = with_gid.user_data.iter().find(|u| u.root == spread && u.dword == 0).expect("row dword");
        let asked = with_gid.user_data.iter().find(|u| u.root == spread && u.dword == 1).expect("asked dword");
        assert_eq!(asked.index, row.index + 1, "spread words must be adjacent for root-constant command signature");
        let without_gid = lower_one(&make_native(false));
        assert!(
            !without_gid.user_data.iter().any(|u| u.root == spread),
            "compute shader without GroupId(0) must not request USER_DISPATCH_SPREAD"
        );
    }

    #[test]
    fn code_table_option_trims_joined_table_and_trailing_padding() {
        use crate::native::{ComputeIo, RootParam};
        use crate::{ResourceType, UsedResource};
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_CODE_TABLE"),
            "VICTORY_SHADER_CODE_TABLE must be in translation_fingerprint switches"
        );
        // Compute shader with 128 bytes of leading NOPs, then a `code_join` phi
        // merging two `s_getpc_b64 + const_offset` paths into a dynamic load from
        // an 8-dword embedded constant table followed by 16 trailing `s_code_end`
        // dwords (same shape as CS_InterpolateStrands / CS_ReconstructRaymarchClassified).
        let mut words: Vec<u32> = vec![0xBF80_0000; 32]; // 32 x s_nop 0 (128 bytes of leading code)
        let getpc_idx = words.len();
        words.extend_from_slice(&[
            0xBE82_1F00,                                            // s_getpc_b64 s[2:3]
            0x8002_FF02,                                            // s_add_u32 s2, s2, lit
            0,                                                      // literal: byte delta to table (patched below)
            0x8203_8003,                                            // s_addc_u32 s3, s3, 0
            0xBE80_0000 | (5 << 16) | (0x03 << 8) | 0x80,           // s_mov_b32 s5, 0
            (0x3D << 26) | (0x02 << 18) | (8 << 6) | (4 >> 1),      // s_load_dwordx4 s[8:11], s[4:5], 0
            125 << 25,
            0x3602_0087,                                            // v_and_b32 v1, 7, v0
            0x3402_0282,                                            // v_lshlrev_b32 v1, 2, v1
            0x360C_0083,                                            // v_and_b32 v6, 3, v0
            0x340C_0C82,                                            // v_lshlrev_b32 v6, 2, v6
            0xBF06_8006,                                            // s_cmp_eq_u32 s6, 0
            0xBF85_0005,                                            // s_cbranch_scc1 +5 (to second path)
            0xD70F_0402,                                            // v_add_co_u32 v2, s4, v1, s2
            0x0000_0501,
            0xD528_0403,                                            // v_add_co_ci_u32 v3, s4, 0, s3, s4
            0x0010_0680,
            0xBF82_0004,                                            // s_branch +4 (to join)
            0xD70F_0402,                                            // v_add_co_u32 v2, s4, v6, s2
            0x0000_0506,
            0xD528_0403,                                            // v_add_co_ci_u32 v3, s4, 0, s3, s4
            0x0010_0680,
            0xDC30_8000,                                            // global_load_dword v4, v[2:3], null
            0x047D_0002,
            0x340A_0082,                                            // v_lshlrev_b32 v5, 2, v0
            0xBF8C_C07F,                                            // s_waitcnt lgkmcnt(0)
            (0x38 << 26) | (0x1C << 18) | (1 << 12),                // buffer_store_dword v4, v5, s[8:11], 0 offen
            (0x80 << 24) | ((8 >> 2) << 16) | (4 << 8) | 5,
            S_ENDPGM,
        ]);
        // Fix up the exact byte delta from after s_getpc_b64 to the table start.
        let after_getpc_bytes = (getpc_idx + 1) * 4;
        let table_start_bytes = words.len() * 4;
        words[getpc_idx + 2] = (table_start_bytes - after_getpc_bytes) as u32;
        // 8-dword constant table + 16 trailing s_code_end dwords.
        for k in 0..8u32 {
            words.push(0x1111_0000 + k);
        }
        words.extend(std::iter::repeat_n(0xBF9F_0000u32, 16));
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (6 << 1) | (1 << 7),
                threads: [64, 1, 1],
            }),
            code,
        };
        let lower_and_opt = |on: bool| {
            with_shader_code_table(on, || {
                let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
                let st = structure::structure(&p).expect("structure");
                let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
                let io = io::raise(&p, &native).expect("io::raise");
                lower::lower(&lower::Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    prims: Vec::new(),
                    mesh_stride: 0,
                    ieee_mode: false,
                })
                .expect("lower")
            })
        };
        let legacy = lower_and_opt(false);
        let trimmed = lower_and_opt(true);
        // Legacy copies from byte 0 through all trailing s_code_end padding.
        assert_eq!(legacy.census.priv_mem_bytes, native.code.len() as u32);
        assert!(!legacy.all_priv_unnamed);
        // Trimmed keeps only the 8 referenced table dwords (32 bytes) and marks unnamed_addr.
        assert_eq!(trimmed.census.priv_mem_bytes, 8 * 4);
        assert!(trimmed.all_priv_unnamed);
        let empty_sig = container::signature(&[], true);
        let bytes = crate::dxbc::build(&[(FourCC::ISG1, &empty_sig), (FourCC::OSG1, &empty_sig)]);
        let c = Container::parse(&bytes).unwrap();
        let host = with_shader_code_table(true, || {
            let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            emit(&c, &native, &p, &st, &io, &res).unwrap()
        });
        validate(&host);
    }
}
