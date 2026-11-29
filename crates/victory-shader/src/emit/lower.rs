//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "intersect.rs"]
pub(super) mod intersect;

/// Descriptors whose dwords the code reads as numbers (`descriptor_data`), a child module so it
/// shares the emitter's state.
#[path = "descriptor_data.rs"]
mod descriptor_data;

/// 64-bit floats (the water volumetrics' wave sums of doubles, taken back as floats), a child
/// module so it shares the emitter's state.
#[path = "float64.rs"]
mod float64;

/// Format loads that move 16-bit halves without the d16 form, a child
/// module so it shares the emitter's state.
#[path = "halves.rs"]
mod halves;

/// `VICTORY_THREAD_TICKET=1`: console threads of 2-D groups of several host waves from a group
/// counter (VIctory-NVIDIA 854f57ff), a child module so it shares the emitter's state.
#[path = "ticket.rs"]
mod ticket;
#[cfg(test)]
pub(super) use ticket::TEST_TICKET;

/// Threads past a `DispatchX` thread count (`USER_DISPATCH_THREADS`), a
/// child module so it shares the emitter's state (fork pull request #646,
/// from fxceless e4245f3c).
#[path = "dispatch_threads.rs"]
mod dispatch_threads;
// Opt-in ports from Slaktarn700/SlaktarnVI (VICTORY_NAN_GUARD, VICTORY_LIMIT_EXITS).
#[path = "slaktarn.rs"]
mod slaktarn;
#[cfg(test)]
pub(super) use slaktarn::{TEST_LIMIT_EXITS, TEST_NAN_GUARD};

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is used for comparisons.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    /// See [`super::HostShader::half_views`].
    pub half_views: Vec<(u8, u32)>,
    /// See [`super::HostShader::uint_views`].
    pub uint_views: Vec<(u8, u32)>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Whether the program declares D3D12's early depth-stencil test.
    #[cfg(test)]
    pub early_depth: bool,
    /// Post-optimisation census (tests only).
    #[cfg(test)]
    pub census: super::bitcode::census::Census,
    /// Whether every address-space-0 global carries `unnamed_addr` (tests only).
    #[cfg(test)]
    pub all_priv_unnamed: bool,
    /// Post-optimisation intrinsic call counts (tests only).
    #[cfg(test)]
    pub inspect: super::shader::TestInspect,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
    /// Initial RDNA2 `MODE.IEEE` bit (bit 9) from the FSSM record.
    pub ieee_mode: bool,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::new();
    loop {
        match Lower::new(parts, &bad).run() {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    /// The console compiler's descriptor-load table by `s_load` offset
    /// (`VICTORY_DESC_TABLE=1`, [`super::desc_loads`]).
    table: HashMap<u32, crate::native::DescLoad>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// Native 16-bit cached halves `(ssa_value, high_half)` when `native_16bit` is on.
    half_floats: HashMap<(Value, bool), V>,
    half_ints: HashMap<(Value, bool), V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    /// Whether the page [`Lower::memory`] last looked for has a copy
    /// (victory-nvidia 59e76d10: a node test there hits nothing).
    page_there: Option<V>,
    /// In the instruction being lowered: the host copy its root view's bytes
    /// are in ([`Lower::root_memory`]; victory-nv-lite 2c4b6f5d).
    root_copy: Option<V>,
    /// The DXIL block the program's body begins in: `s.entry`, or after
    /// the threads past a `DispatchX` thread count have left
    /// ([`Self::dispatch_threads_prologue`]). EXEC on entry is read there.
    body_entry: usize,
    /// Whether this thread is within a `DispatchX` thread count, where its
    /// threads past the count stay for the group's barriers or the halves'
    /// exchange: memory accesses, ballots and wave reductions leave the
    /// others out ([`Self::dispatch_threads_prologue`]).
    partial_active: Option<V>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    /// Table descriptors read or written sixteen bits a channel
    /// ([`super::HostShader::half_views`]): root parameter, dword offset.
    half_views: std::collections::BTreeSet<(u8, u32)>,
    /// [`Self::places_read_as_halves`], found before the code is lowered.
    halves_only: std::collections::BTreeSet<(u8, u32)>,
    /// Table places the program changes with typed atomics
    /// ([`super::HostShader::uint_views`], `VICTORY_UINT_ATOMIC_VIEWS=1`):
    /// every typed access there moves 32-bit integers.
    uint_places: std::collections::BTreeSet<(u8, u32)>,
    samplers: Vec<[u32; 4]>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// Under `VICTORY_SHADER_SCOPED_BARRIER=1`: the exact `s_barrier` sites
    /// that require the global UAV fence bit (`2`) because a UAV/global write
    /// can reach the barrier and a UAV/global access is reachable after it.
    uav_barriers: Option<HashSet<Site>>,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// With `console_lanes`, a group that takes implicit derivatives and has rows
    /// (`VICTORY_SHADER_DERIV_QUADS=1`): its console group size; the thread id is
    /// relabelled from the console lane in two-by-two blocks ([`block_thread`]).
    deriv_blocks: Option<[u32; 3]>,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// 64-bit float wave sums made (their two dwords), by the terms' dwords, mask and the
    /// block made in: a section's result asks for each dword on its own.
    sums64: HashMap<(Value, Value, Value, usize), [V; 2]>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves).
    split_lds: bool,
    /// Under `VICTORY_SHADER_WAVE64=barrier`: the exact `(block, inst)` `ds_*` sites
    /// that require a pre-access `split_lds` barrier (`None` = legacy: every `ds_*`).
    split_lds_barriers: Option<HashSet<Site>>,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and whether the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)>,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// Layout & sync strategy for `exchange` LDS slots (`VICTORY_SHADER_WAVE64=barrier`).
    exchange_mode: ExchangeMode,
    /// Current uniform ping-pong bank parity (`0` or `1`) in `ExchangeMode::PingPongPair`.
    exchange_parity: Option<V>,
    /// Per-IR-block entry phi for `exchange_parity` when a block has multiple predecessors.
    exchange_parity_phi: Vec<Option<V>>,
    /// Per-IR-block exit value of `exchange_parity`.
    exchange_parity_out: Vec<Option<V>>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: HashSet<Value>,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// A folded program ([`with_folded`]): per IR block whether every lane runs it.
    every_lane: Option<Vec<bool>>,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    /// `VICTORY_THREAD_TICKET=1` ([`ticket`]): console lanes in a 2-D group of several host
    /// waves (not `halves`), the LDS dword of the counter the waves take their console threads
    /// from; with it, `wave_base` and this thread's rank among its wave's active lanes.
    ticket: Option<u32>,
    wave_base: Option<V>,
    wave_rank: Option<V>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Under `VICTORY_SHADER_CODE_TABLE=1`: cached `(first_byte, dedup_dwords)`
    /// of the embedded code table so constant-index reads fold without emitting
    /// a global array.
    code_bounds: Option<(u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The program tests rays against tree nodes (`image_bvh*`): its loops
    /// are cut at [`TRACE_LOOP_LIMIT`].
    traces: bool,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// `VICTORY_LIMIT_EXITS`: loop headers whose back edge only counts, and per IR block
    /// whose closing branch keeps such a loop's limit, the header and the successor that
    /// leaves the loop ([`Self::find_forced_exits`]).
    counted_only: HashSet<usize>,
    forced_exits: HashMap<usize, (usize, usize)>,
    /// The paired form ([`with_paired_lanes`]): what the lowering keeps per lane for the other
    /// console lane of this thread, and whether the lane being lowered is the upper one (its
    /// console lane the host lane plus 32).
    twin: Option<Box<LaneState>>,
    upper: bool,
    /// The paired form: whether the last LDS access of the IR block being lowered wrote (none
    /// at its start), for the fences between accesses ([`Self::paired_inst`]).
    lds_last: Option<bool>,
    /// The paired form of a group that is one console wave, under
    /// `VICTORY_PAIRED_LDS_SYNC=1` ([`super::shader_paired_lds_sync`]): the accesses
    /// [`Self::paired_inst`] orders get a group barrier where the threads may have gone apart.
    paired_sync: bool,
    /// With `paired_sync`: the DXIL block holding the last group barrier `paired_inst` made.
    /// Code after it in that same block is straight-line, so the threads have not gone apart.
    lds_synced_at: Option<usize>,
    /// The paired form: scalars each lane has its own of (a waterfall loop's first-lane reads
    /// and what is computed from them), on which no branch takes both lanes of a thread.
    lane_scalars: HashSet<Value>,
    /// Linked for one pipeline ([`super::link`]): per input and output element, whether it
    /// is left out (empty when not linking).
    drop_in: Vec<bool>,
    drop_out: Vec<bool>,
    /// Whether `VICTORY_SHADER_IDIOM=1` idiom recovery is enabled.
    idiom: bool,
    /// Effective RDNA2 `MODE.IEEE` (bit 9): true if set in FSSM or written via `s_setreg*`.
    ieee_mode: bool,
    /// Byte offsets (`inst.machine.offset`) of `v_div_fixup_f32` proven to close
    /// a full RDNA2 IEEE f32 division sequence (`v_div_scale`..`v_div_fmas`..`v_div_fixup`).
    div_idioms: HashSet<usize>,
    /// Whether native 16-bit DXIL types (`half`/`i16`) are enabled (host capability + switch).
    native_16bit: bool,
    /// SSA values read by native 16-bit ALU/packed/compare ops, so f32->f16
    /// conversions only emit `fptrunc`+`half` when a 16-bit consumer uses them
    /// (avoiding `fptrunc`+`bitcast`+`zext` bloat on isolated `d16` stores/exports).
    uses_16bit: HashSet<Value>,
}

/// What the lowering keeps per console lane, for the paired form ([`with_paired_lanes`]): each
/// host thread runs two lanes of one console wave, and what a lane runs is lowered once for
/// each with this state exchanged between them ([`Lower::swap_lanes`]): the values (scalar ones
/// too, the same in both), the lane booleans and their joins, the handles of descriptors a lane
/// may have its own of, the phis still to fill.
#[derive(Default)]
struct LaneState {
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    half_floats: HashMap<(Value, bool), V>,
    half_ints: HashMap<(Value, bool), V>,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    lane_fail: HashMap<Value, Why>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    strides: HashMap<(usize, Site, u8), V>,
    clane: Option<V>,
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 20;

/// Iterations after which a loop of a program that tests rays against tree
/// nodes is left, unless [`super::loop_limit`] names a limit for all.
///
/// A ray's walk of a well-formed tree visits some hundreds of nodes at
/// most. The title's shadow-mask rays ran to the compute limit of 4,096: the
/// trees of moving objects are built by the title's builder, which is off,
/// so a walk into one follows whatever its memory holds. At 4,096 the
/// shadow mask took 11.7 ms of the card a frame, at 1,024 2.4 ms (timing
/// runs of the opening of the gameplay, RTX 5090); a ray stopped either way
/// leaves the program as killed, as before.
pub(super) const TRACE_LOOP_LIMIT: u32 = 1 << 10;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
/// A lane test of a constant mask where host lanes are not the console's
/// (`structure::without_live_quads` retries such a program).
pub(super) const CONSTANT_MASK: Why = "a constant lane mask";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";
/// A descriptor joined from the ways into a block, where one of them brings what a heap index
/// cannot stand for (an immediate sampler, say), or comes from later in the program.
pub(super) const CHOSEN: Why = "a descriptor chosen by control flow";

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions(st)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let mut pdom: Vec<Vec<u64>> = (0..n).map(|b| if succ[b].is_empty() { let mut v = vec![0; words]; v[b / 64] |= 1 << (b % 64); v } else { full.clone() }).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if succ[b].is_empty() {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if st.wide.contains(&d) || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))) {
            continue; // a wave-wide or uniform branch: all lanes go the same way
        }
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b] || pdom[d][b / 64] >> (b % 64) & 1 == 1 {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(super) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(super) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(super) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
/// shortcut: a value joined by a phi counts only where every predecessor is a block all lanes
/// run (no lane branch can have split the arriving lanes); loop-carried values never do.
fn lane_uniform(p: &Program, st: &Structured, all: &[bool]) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let mut same: HashSet<Value> = HashSet::new();
    for b in crate::ir::reverse_postorder(&p.blocks) {
        let block = &p.blocks[b];
        let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| same.contains(a)) {
                same.insert(phi.value);
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.name();
            let ops: Vec<Operand> = match &inst.fields {
                Fields::Valu(v)
                    if v.dpp.is_none()
                        && v.sdwa.is_none()
                        && !name.starts_with("v_mbcnt")
                        && !name.starts_with("v_cmpx")
                        && !name.contains("lane") =>
                {
                    v.src.clone()
                }
                _ => continue,
            };
            if st.guards[b][i].is_some() {
                continue; // lanes outside EXEC keep another value
            }
            let alike = ops.iter().all(|op| match *op {
                Operand::Vector { reg, .. } => {
                    // every dword of the operand the instruction reads from that register on
                    let read: Vec<Value> =
                        inst.reads.iter().filter(|r| matches!(r.0, Reg::V(x) if x >= reg)).map(|r| r.1).collect();
                    !read.is_empty() && read.iter().all(|x| same.contains(x))
                }
                // a scalar is one value; a lane mask is not, unless a compare of such values made it
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).is_none_or(|x| !is_mask(x) || same.contains(&x))
                }
                _ => true,
            });
            if alike {
                same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
            }
        }
    }
    same
}

/// The paired form: scalar values each console lane has its own of in the lowering, a waterfall
/// loop's first-lane reads (the lane's own dword, `resource::Waterfall`) and what scalar code
/// and joins make of them.
fn lane_scalars(p: &Program, res: &Resources) -> HashSet<Value> {
    let mut own: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    if own.is_empty() {
        return own;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = own.len();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) && phi.args.iter().any(|a| own.contains(a)) {
                    own.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && inst.reads.iter().any(|r| own.contains(&r.1))
                {
                    own.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if own.len() == before {
            return own;
        }
    }
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`super::group_sync`]).
fn meeting_mode() -> u32 {
    if super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
fn lds_meetings(p: &crate::ir::Program, st: &Structured, all: &[bool]) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for i in &block.insts {
            let name = i.name();
            if !matches!(i.fields, Fields::Ds { .. }) || name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
            }
        }
    }
    // A region that reads and writes LDS is still taken when it only raises flags
    // (`lds_flag_region`): a read that misses the other host wave's write changes nothing
    // the region leaves behind (fxceless c005a245 / DrTardis1963 1b5c3a1e;
    // VICTORY_LDS_FLAGS=1: on, off by default).
    let flags_on = super::shader_lds_flags();
    let unflagged: Vec<usize> = (0..n)
        .filter(|&r| reads[r] && writes[r])
        .filter(|&r| {
            let blocks: Vec<usize> = (0..n)
                .filter(|&b| !all[b] && find(&mut region, b) == r)
                .collect();
            !(flags_on && lds_flag_region(p, st, &blocks))
        })
        .collect();
    if !unflagged.is_empty() && !LDS_LOOSE.get() {
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Whether a lane-branch region (`blocks`, see [`lds_meetings`]) that both reads and writes
/// LDS only raises flags, so that it may run as two host waves with group barriers at its
/// edges alone. The console runs such a region as one wave, where a lane's read sees every
/// write before it; split in two, a read may miss the other half's write. That changes nothing
/// the region leaves behind when:
/// - every LDS access in it is a dword-aligned `ds_read_b32` or `ds_write_b32` at a constant
///   address, and every write stores the same constant;
/// - one address at most is both read and written in it (the flag), and every write a lane
///   can reach after one of its reads goes to that flag;
/// - it has no other effect (no store, atomic, export, message or barrier);
/// - no value it computes is used after it.
///
/// A missed write only makes a lane go on as if the flag were still down; whatever that lane
/// writes is the flag's own constant, which the write it missed has already put there. So the
/// flag ends up raised exactly when some lane raises it, as on the console, and no other word
/// or register depends on when it was seen.
fn lds_flag_region(p: &Program, st: &Structured, blocks: &[usize]) -> bool {
    let inside: HashSet<usize> = blocks.iter().copied().collect();
    // where each value is written: (block, instruction)
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def.insert(v, (b, i));
            }
        }
    }
    let inline = |op: &Operand| -> Option<u32> {
        match *op {
            Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
            Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
            Operand::Literal(x) => Some(x),
            _ => None,
        }
    };
    // a VGPR value a `v_mov_b32` of a constant wrote, unguarded or under the same guard as `at`
    let constant = |v: Option<Value>, at: (usize, usize)| -> Option<u32> {
        let (b, i) = *def.get(&v?)?;
        let inst = &p.blocks[b].insts[i];
        if inst.name() != "v_mov_b32" {
            return None;
        }
        let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
        let same = guard.is_none() || (b == at.0 && guard == st.guards[at.0][at.1]);
        let Fields::Valu(valu) = &inst.fields else {
            return None;
        };
        if !same || valu.dpp.is_some() || valu.sdwa.is_some() {
            return None;
        }
        inline(valu.src.first()?)
    };
    // every LDS access: (block, index, is_read, address)
    let mut access: Vec<(usize, usize, bool, u32)> = Vec::new();
    let mut stored: Option<u32> = None;
    for &b in blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let name = inst.name();
            if name.contains("store")
                || name.contains("atomic")
                || name.starts_with("exp")
                || name.starts_with("s_sendmsg")
                || name == "s_barrier"
            {
                return false;
            }
            let Fields::Ds {
                addr,
                data,
                offset0,
                offset1,
                gds,
                ..
            } = &inst.fields
            else {
                if name.starts_with("ds_") {
                    return false;
                }
                continue;
            };
            if name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            let is_read = match name {
                "ds_read_b32" => true,
                "ds_write_b32" => false,
                _ => return false,
            };
            if *gds {
                return false;
            }
            let Some(Operand::Vector { reg, .. }) = *addr else {
                return false;
            };
            let Some(base) = constant(inst.read(Reg::V(reg)), (b, i)) else {
                return false;
            };
            let at = base.wrapping_add(u32::from(*offset0) | u32::from(*offset1) << 8);
            // Require 4-byte alignment so distinct byte addresses cannot overlap in LDS.
            if at & 3 != 0 {
                return false;
            }
            if !is_read {
                let Some(&Operand::Vector { reg, .. }) = data.first() else {
                    return false;
                };
                let Some(k) = constant(inst.read(Reg::V(reg)), (b, i)) else {
                    return false;
                };
                if stored.is_some_and(|s| s != k) {
                    return false;
                }
                stored = Some(k);
            }
            access.push((b, i, is_read, at));
        }
    }
    let read_at: HashSet<u32> = access.iter().filter(|a| a.2).map(|a| a.3).collect();
    let written_at: HashSet<u32> = access.iter().filter(|a| !a.2).map(|a| a.3).collect();
    let flags: Vec<u32> = read_at.intersection(&written_at).copied().collect();
    if flags.len() > 1 {
        return false;
    }
    if let Some(&flag) = flags.first() {
        // the blocks of the region a lane can reach from `b` along one edge or more
        let succ = |b: usize| -> Vec<usize> {
            match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch {
                    taken, not_taken, ..
                } => vec![taken, not_taken],
                LaneExit::End | LaneExit::Indirect => Vec::new(),
            }
        };
        for &(rb, ri, is_read, _) in &access {
            if !is_read {
                continue;
            }
            let mut seen: HashSet<usize> = HashSet::new();
            let mut work: Vec<usize> = succ(rb)
                .into_iter()
                .filter(|t| inside.contains(t))
                .collect();
            while let Some(b) = work.pop() {
                if seen.insert(b) {
                    work.extend(succ(b).into_iter().filter(|t| inside.contains(t)));
                }
            }
            let after = access.iter().any(|&(wb, wi, w_read, at)| {
                !w_read && at != flag && ((wb == rb && wi > ri) || seen.contains(&wb))
            });
            if after {
                return false;
            }
        }
    }
    // Nothing the region computes is used after it: no register it writes is live, lane by
    // lane, where a lane leaves it. A lane's own write kills a register for that lane (an
    // unguarded instruction that writes the whole dword); what an instruction reads of a VGPR
    // only for the lanes outside EXEC (the old value of the one it writes) is no use.
    let succ = |b: usize| -> Option<Vec<usize>> {
        match st.exits[b] {
            LaneExit::Jump(t) => Some(vec![t]),
            LaneExit::Branch {
                taken, not_taken, ..
            } => Some(vec![taken, not_taken]),
            LaneExit::End => Some(Vec::new()),
            LaneExit::Indirect => None,
        }
    };
    let n = st.exits.len().min(p.blocks.len());
    if (0..n).any(|b| succ(b).is_none()) {
        return false;
    }
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let covers = |ops: &[Operand], r: Reg| {
        let Reg::V(x) = r else { return false };
        ops.iter().any(|op| {
            matches!(*op, Operand::Vector { reg, dwords }
                if (reg..reg + u16::from(dwords.max(1))).contains(&x))
        })
    };
    // per instruction: the registers it reads for its lanes, and those it writes in full
    let effect = |b: usize, i: usize| -> (Vec<Reg>, Vec<Reg>) {
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let partial = name.contains("16")
            || name.contains("mac")
            || name.contains("lane")
            || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some() || v.sdwa.is_some());
        // the operands it reads explicitly, where its old destination is not one of them
        let sources: Option<Vec<Operand>> = match &inst.fields {
            Fields::Valu(v) if !partial => Some(v.src.clone()),
            Fields::Ds { addr, data, .. } if !partial => {
                Some(addr.iter().copied().chain(data.iter().copied()).collect())
            }
            Fields::Buffer { addr, data, .. }
                if !partial && !name.contains("store") && !name.contains("atomic") =>
            {
                let _ = data;
                Some(vec![*addr])
            }
            Fields::Image { addr, .. }
                if !partial && !name.contains("store") && !name.contains("atomic") =>
            {
                Some(addr.clone())
            }
            _ => None,
        };
        let mut reads = Vec::new();
        for &(r, _) in &inst.reads {
            if exec(r) {
                continue;
            }
            let old_only = matches!(r, Reg::V(_))
                && inst.write(r).is_some()
                && sources.as_ref().is_some_and(|src| !covers(src, r));
            if !old_only {
                reads.push(r);
            }
        }
        let whole = st
            .guards
            .get(b)
            .and_then(|g| g.get(i))
            .copied()
            .flatten()
            .is_none();
        let kills: Vec<Reg> = if whole
            && (sources.is_some()
                || !matches!(
                    inst.fields,
                    Fields::Valu(_)
                        | Fields::Ds { .. }
                        | Fields::Buffer { .. }
                        | Fields::Image { .. }
                )) {
            inst.writes
                .iter()
                .map(|w| w.0)
                .filter(|&r| !exec(r) && !(partial && matches!(r, Reg::V(_))))
                .collect()
        } else {
            Vec::new()
        };
        (reads, kills)
    };
    let mut live_in: Vec<HashSet<Reg>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for b in (0..n).rev() {
            let mut live: HashSet<Reg> = HashSet::new();
            for t in succ(b).unwrap_or_default() {
                if let Some(l) = live_in.get(t) {
                    live.extend(l.iter().copied());
                }
            }
            for i in (0..p.blocks[b].insts.len()).rev() {
                let (reads, kills) = effect(b, i);
                for r in kills {
                    live.remove(&r);
                }
                live.extend(reads);
            }
            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let written: HashSet<Reg> = blocks
        .iter()
        .flat_map(|&b| {
            p.blocks[b]
                .insts
                .iter()
                .flat_map(|i| i.writes.iter().map(|w| w.0))
        })
        .filter(|&r| !exec(r))
        .collect();
    let mut leaks: Vec<(usize, Reg)> = Vec::new();
    for &b in blocks {
        for t in succ(b).unwrap_or_default() {
            if inside.contains(&t) {
                continue;
            }
            for r in &live_in[t] {
                if written.contains(r) {
                    leaks.push((t, *r));
                }
            }
        }
    }
    if std::env::var_os("VICTORY_WAVE_DUMP").is_some() {
        eprintln!(
            "WAVE64-LDS-FLAGS blocks={blocks:?} flag={flags:?} stored={stored:?} leaks={leaks:?}"
        );
    }
    leaks.is_empty()
}

/// Whether an image instruction takes implicit derivatives on the console: the
/// sample family without an explicit level or gradients (`_l`, `_lz`, `_d`, `_cd`),
/// and `image_get_lod`. Gathers are left out (HLSL's `Gather` reads the top level).
fn implicit_derivative(name: &str) -> bool {
    if name == "image_get_lod" {
        return true;
    }
    let Some(rest) = name.strip_prefix("image_sample") else {
        return false;
    };
    rest.split('_')
        .filter(|p| !p.is_empty())
        .all(|p| !matches!(p, "l" | "lz" | "d" | "cd"))
}

/// The console group size when a compute group taking implicit derivatives (`takes`) is
/// laid out in two-by-two blocks: it has rows (or layers) and an even width and height
/// (TuxBox PR #325's condition).
fn derivative_blocks([x, y, z]: [u32; 3], takes: bool) -> Option<[u32; 3]> {
    (takes && (y > 1 || z > 1) && x % 2 == 0 && y % 2 == 0).then_some([x, y, z])
}

/// The thread (x, y, z) at console lane order `l` of a group `[x, y, _]` laid out in
/// two-by-two blocks: lanes 4k..4k+3 are one block of a row pair, (0,0) (1,0) (0,1)
/// (1,1), blocks left to right, then row pairs, then layers. The inverse of TuxBox's
/// `((z * (Y/2) + y/2) * (X/2) + x/2) * 4 + (y & 1) * 2 + (x & 1)`; what
/// `Lower::thread_component` emits.
#[cfg_attr(not(test), allow(dead_code))]
fn block_thread(l: u32, [x, y, _]: [u32; 3]) -> [u32; 3] {
    let (hx, hy) = (x / 2, y / 2);
    let q = l >> 2;
    [(q % hx) << 1 | (l & 1), ((q / hx) % hy) << 1 | ((l >> 1) & 1), q / (hx * hy)]
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::new(), HashSet::new());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_folded`].
    static FOLDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_loose_lds`].
    static LDS_LOOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_paired_lanes`].
    static PAIRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with LDS reads and writes inside one lane-branch region accepted
/// ([`lds_meetings`]): the two host waves of a console wave meet only where
/// such a region is entered and left. APPROXIMATE: a value one half writes and
/// the other half reads inside the region may be read stale. The last resort
/// for console wave64 programs a 32-lane host would otherwise refuse.
pub(super) fn with_loose_lds<R>(f: impl FnOnce() -> R) -> R {
    let was = LDS_LOOSE.replace(true);
    let r = f();
    LDS_LOOSE.set(was);
    r
}

/// Runs `f` with console wave64 compute programs on 32-lane hosts lowered in the paired form:
/// each console wave is one host wave of 32 lanes, and host lane n runs console lanes n and
/// n + 32. The group has half the console's threads; each thread runs what a lane does twice,
/// once for each of its lanes, in the order of the console's instructions, so the wave's lanes
/// stay together as on the console: what one writes to LDS, the next instruction of another
/// reads (a fence between the accesses keeps the host compiler from reordering them; no thread
/// waits for another). Cross-lane operations reach any of the 64 lanes through the host wave's
/// own operations on either half (lane n + 32 is lane n's upper half), and a lane mask is the
/// two ballots. The caller makes every per-lane branch one the wave takes together, as the
/// console does (`structure::structure_wide`): the wave goes where some lane has to, and EXEC
/// stays each lane's guard. So control flow is the same in every thread of a host wave, and
/// the program's barriers are reached as on the console.
// shortcut: D3D12 orders no groupshared accesses of two threads without a group barrier; the
// host is taken to run a wave's threads in step where they all go the same way (as for the
// console's 32-lane programs that share LDS within a wave), the fences only keeping its
// compiler from moving one thread's accesses past each other.
pub(super) fn with_paired_lanes<R>(f: impl FnOnce() -> R) -> R {
    let was = PAIRED.replace(true);
    let r = f();
    PAIRED.set(was);
    r
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(super) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_ANY.replace(true);
    let r = with_local_waves(f);
    LOCAL_ANY.set(was);
    r
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(super) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    let was = LOCAL_WAVES.replace(true);
    let r = f();
    LOCAL_WAVES.set(was);
    r
}

/// Lowers a folded program (`crate::fold`, VIctory-NVIDIA `8f0a0c24`): one host wave is one
/// console wave, so a mask written in a block every lane runs is a ballot of every console
/// lane's bit, whatever lanes it holds outside EXEC ([`Lower::mask_dword`]).
pub(super) fn with_folded<R>(f: impl FnOnce() -> R) -> R {
    let was = FOLDED.replace(true);
    let r = f();
    FOLDED.set(was);
    r
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(super) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::own_bits`]).
fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(super) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(super) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    let before = FIRST_HALF_PAIRS.replace(true);
    let result = translate();
    FIRST_HALF_PAIRS.set(before);
    result
}

pub(super) fn host_max_wave() -> u32 {
    #[cfg(test)]
    if let Some(lanes) = TEST_HOST_WAVE.get() {
        return lanes;
    }
    HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
thread_local! {
    /// A test's host wave size, for its thread only ([`set_host_max_wave`] is the process's).
    pub(super) static TEST_HOST_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

pub(super) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::new(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::new();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::new();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

/// `s_setreg*` of `HW_REG_POPS_PACKER` (hardware register 25): how a pixel program takes part
/// in POPS, the console's ordering of the view accesses of overlapping pixels by primitive.
fn sets_pops_packer(i: &Inst) -> bool {
    matches!(i.name(), "s_setreg_b32" | "s_setreg_imm32_b32")
        && matches!(i.fields, Fields::Sop { imm: Some(imm), .. } if imm & 0x3F == 25)
}

/// `s_setreg*` touching `HW_REG_MODE` (hardware register 1) bit 9 (`MODE.IEEE`).
/// RDNA2 ISA §3.5 Table 4, §12.2 `S_SETREG_B32` / `S_SETREG_IMM32_B32`:
/// `hwreg = imm[5:0]`, `offset = imm[10:6]`, `size = imm[15:11] + 1`.
fn sets_mode_ieee(i: &Inst) -> bool {
    matches!(i.name(), "s_setreg_b32" | "s_setreg_imm32_b32")
        && matches!(i.fields, Fields::Sop { imm: Some(imm), .. } if {
            let hwreg = imm & 0x3F;
            let off = (imm >> 6) & 0x1F;
            let width = ((imm >> 11) & 0x1F) + 1;
            hwreg == 1 && off <= 9 && off + width > 9
        })
}

/// Finds `v_div_fixup_f32` instruction byte offsets that complete the standard
/// RDNA2 IEEE-754 single-precision division sequence (`v_div_scale_f32` ->
/// `v_rcp_f32` -> Newton-Raphson `v_fma_f32` -> `v_mul_f32` -> `v_fma_f32` ->
/// `v_div_fmas_f32` -> `v_div_fixup_f32`; RDNA2 ISA §12.12 pp. 171, 175–176).
fn find_div_idioms(p: &Program) -> HashSet<usize> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Key {
        Val(Value),
        Const(u32),
    }

    let has_fixup = p
        .blocks
        .iter()
        .any(|b| b.insts.iter().any(|i| i.name() == "v_div_fixup_f32"));
    if !has_fixup {
        return HashSet::new();
    }

    let mut def_of: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        for (i, inst) in blk.insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def_of.insert(w, (b, i));
            }
        }
    }

    let inst_of = |v: Value| -> Option<&Inst> {
        let &(b, i) = def_of.get(&v)?;
        Some(&p.blocks[b].insts[i])
    };
    let op_key = |inst: &Inst, k: usize| -> Option<Key> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        match *v.src.get(k)? {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(Key::Val),
            Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code)).map(Key::Val),
            Operand::Scalar { .. } => Some(Key::Const(0)),
            Operand::Const(c) => crate::resource::inline(c).map(Key::Const),
            Operand::Literal(x) => Some(Key::Const(x)),
            Operand::Attr { .. } => None,
        }
    };
    let clean = |inst: &Inst| -> bool {
        matches!(
            &inst.fields,
            Fields::Valu(v)
                if v.abs == 0 && v.neg == 0 && v.omod == 0 && !v.clamp && v.dpp.is_none() && v.sdwa.is_none()
        )
    };
    let is_div_scale = |v: Value, target: Key, den: Key, num: Key| -> bool {
        let Some(inst) = inst_of(v) else { return false };
        inst.name() == "v_div_scale_f32"
            && clean(inst)
            && op_key(inst, 0) == Some(target)
            && op_key(inst, 1) == Some(den)
            && op_key(inst, 2) == Some(num)
    };
    let is_neg_d_fma = |inst: &Inst, d_s: Key, other: Key, addend: Key| -> bool {
        if inst.name() != "v_fma_f32" {
            return false;
        }
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        if v.abs != 0 || v.omod != 0 || v.clamp || v.dpp.is_some() || v.sdwa.is_some() {
            return false;
        }
        if op_key(inst, 2) != Some(addend) || (v.neg & 4) != 0 {
            return false;
        }
        let (k0, k1) = (op_key(inst, 0), op_key(inst, 1));
        (k0 == Some(d_s) && k1 == Some(other) && v.neg == 1)
            || (k1 == Some(d_s) && k0 == Some(other) && v.neg == 2)
    };
    let is_rcp_chain = |mut r: Value, d_s: Key| -> bool {
        for _ in 0..4 {
            let Some(inst) = inst_of(r) else { return false };
            if matches!(inst.name(), "v_rcp_f32" | "v_rcp_iflag_f32")
                && clean(inst)
                && op_key(inst, 0) == Some(d_s)
            {
                return true;
            }
            if inst.name() == "v_fma_f32" && clean(inst) {
                let (Some(k0), Some(k1), Some(Key::Val(prev))) =
                    (op_key(inst, 0), op_key(inst, 1), op_key(inst, 2))
                else {
                    return false;
                };
                let err_val = if k0 == Key::Val(prev) {
                    match k1 {
                        Key::Val(e) => e,
                        _ => return false,
                    }
                } else if k1 == Key::Val(prev) {
                    match k0 {
                        Key::Val(e) => e,
                        _ => return false,
                    }
                } else {
                    return false;
                };
                let Some(err_inst) = inst_of(err_val) else {
                    return false;
                };
                if !is_neg_d_fma(err_inst, d_s, Key::Val(prev), Key::Const(1.0f32.to_bits())) {
                    return false;
                }
                r = prev;
                continue;
            }
            return false;
        }
        false
    };

    let mut out = HashSet::new();
    for blk in &p.blocks {
        for inst in &blk.insts {
            if inst.name() != "v_div_fixup_f32" {
                continue;
            }
            let Fields::Valu(v) = &inst.fields else {
                continue;
            };
            if v.abs != 0 || v.neg != 0 || v.dpp.is_some() || v.sdwa.is_some() {
                continue;
            }
            let (Some(Key::Val(q1)), Some(den), Some(num)) =
                (op_key(inst, 0), op_key(inst, 1), op_key(inst, 2))
            else {
                continue;
            };
            let Some(fmas) = inst_of(q1) else { continue };
            if fmas.name() != "v_div_fmas_f32" || !clean(fmas) {
                continue;
            }
            // VCC must come from a matching `v_div_scale_f32(_, den, num)`.
            let Some(vcc_val) = fmas.read(Reg::S(crate::ir::VCC)) else {
                continue;
            };
            let Some(vcc_def) = inst_of(vcc_val) else {
                continue;
            };
            if vcc_def.name() != "v_div_scale_f32"
                || !clean(vcc_def)
                || op_key(vcc_def, 1) != Some(den)
                || op_key(vcc_def, 2) != Some(num)
            {
                continue;
            }
            // q0 = n_s * r
            let Some(Key::Val(q0_val)) = op_key(fmas, 2) else {
                continue;
            };
            let Some(q0_inst) = inst_of(q0_val) else {
                continue;
            };
            if q0_inst.name() != "v_mul_f32" || !clean(q0_inst) {
                continue;
            }
            let (Some(Key::Val(m0)), Some(Key::Val(m1))) = (op_key(q0_inst, 0), op_key(q0_inst, 1))
            else {
                continue;
            };
            let (n_s, r) = if is_div_scale(m0, num, den, num) {
                (m0, m1)
            } else if is_div_scale(m1, num, den, num) {
                (m1, m0)
            } else {
                continue;
            };
            // fmas(r, rem, q0) or fmas(rem, r, q0)
            let rem_val = match (op_key(fmas, 0), op_key(fmas, 1)) {
                (Some(Key::Val(a)), Some(Key::Val(c))) if a == r => c,
                (Some(Key::Val(a)), Some(Key::Val(c))) if c == r => a,
                _ => continue,
            };
            let Some(rem_inst) = inst_of(rem_val) else {
                continue;
            };
            // rem = fma(-d_s, q0, n_s)
            let d_s = match (op_key(rem_inst, 0), op_key(rem_inst, 1)) {
                (Some(Key::Val(d)), Some(Key::Val(q))) if q == q0_val => d,
                (Some(Key::Val(q)), Some(Key::Val(d))) if q == q0_val => d,
                _ => continue,
            };
            if !is_div_scale(d_s, den, den, num) {
                continue;
            }
            if !is_neg_d_fma(rem_inst, Key::Val(d_s), Key::Val(q0_val), Key::Val(n_s)) {
                continue;
            }
            if !is_rcp_chain(r, Key::Val(d_s)) {
                continue;
            }
            out.insert(inst.machine.offset);
        }
    }
    out
}

/// Returns loop headers in `p` whose iteration count is mathematically bounded
/// to `<= stage_limit` on every execution regardless of buffer/memory contents.
/// Never includes the entry block (`order[0]`).
fn find_bounded_loops(
    p: &Program,
    st: &Structured,
    order: &[usize],
    rpo: &[usize],
    stage_limit: u32,
) -> HashSet<usize> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CmpOp {
        LtU,
        LeU,
        GtU,
        GeU,
        LtS,
        LeS,
        GtS,
        GeS,
        Eq,
        Ne,
    }
    impl CmpOp {
        fn negate(self) -> Self {
            match self {
                Self::LtU => Self::GeU,
                Self::LeU => Self::GtU,
                Self::GtU => Self::LeU,
                Self::GeU => Self::LtU,
                Self::LtS => Self::GeS,
                Self::LeS => Self::GtS,
                Self::GtS => Self::LeS,
                Self::GeS => Self::LtS,
                Self::Eq => Self::Ne,
                Self::Ne => Self::Eq,
            }
        }
        fn swap(self) -> Self {
            match self {
                Self::LtU => Self::GtU,
                Self::LeU => Self::GeU,
                Self::GtU => Self::LtU,
                Self::GeU => Self::LeU,
                Self::LtS => Self::GtS,
                Self::LeS => Self::GeS,
                Self::GtS => Self::LtS,
                Self::GeS => Self::LeS,
                Self::Eq => Self::Eq,
                Self::Ne => Self::Ne,
            }
        }
    }
    #[derive(Clone, Copy)]
    enum OpVal {
        Val(Value),
        Const(u32),
    }

    // Collect loop headers first; skip all work if the program has no loops.
    let headers: Vec<usize> = order
        .iter()
        .copied()
        .skip(1)
        .filter(|&b| {
            p.blocks[b]
                .preds
                .iter()
                .any(|&q| rpo[q] != usize::MAX && rpo[b] <= rpo[q])
        })
        .collect();
    if headers.is_empty() {
        return HashSet::new();
    }

    let idom = crate::ir::idoms(&p.blocks, order, rpo);
    let dominates = |a: usize, mut b: usize| -> bool {
        while b != a {
            let next = idom[b];
            if next == b || next == usize::MAX {
                return false;
            }
            b = next;
        }
        true
    };

    let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut def_block: HashMap<Value, usize> = HashMap::new();
    for &b in order {
        for phi in &p.blocks[b].phis {
            def_block.insert(phi.value, b);
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            for &(_, w) in &inst.writes {
                def_inst.insert(w, (b, i));
                def_block.insert(w, b);
            }
        }
    }

    let read_op = |inst: &Inst, op: &Operand| -> Option<OpVal> {
        match *op {
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(OpVal::Val),
            Operand::Scalar { code, .. } if code != NULL => {
                inst.read(Reg::S(code)).map(OpVal::Val)
            }
            Operand::Scalar { .. } => Some(OpVal::Const(0)),
            Operand::Const(c) => crate::resource::inline(c).map(OpVal::Const),
            Operand::Literal(x) => Some(OpVal::Const(x)),
            Operand::Attr { .. } => None,
        }
    };

    // Resolve a constant u32 value through plain moves and integer unary/binary folds.
    fn const_u32(
        p: &Program,
        def_inst: &HashMap<Value, (usize, usize)>,
        ov: OpVal,
        depth: u8,
    ) -> Option<u32> {
        let v = match ov {
            OpVal::Const(k) => return Some(k),
            OpVal::Val(v) => v,
        };
        if depth == 0 {
            return None;
        }
        let &(b, i) = def_inst.get(&v)?;
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let read = |op: &Operand| -> Option<OpVal> {
            match *op {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(OpVal::Val),
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).map(OpVal::Val)
                }
                Operand::Scalar { .. } => Some(OpVal::Const(0)),
                Operand::Const(c) => crate::resource::inline(c).map(OpVal::Const),
                Operand::Literal(x) => Some(OpVal::Const(x)),
                Operand::Attr { .. } => None,
            }
        };
        match &inst.fields {
            Fields::Sop { src, imm, .. } => match name {
                "s_mov_b32" => const_u32(p, def_inst, read(src.first()?)?, depth - 1),
                "s_movk_i32" => Some(i32::from((*imm)? as i16) as u32),
                _ => None,
            },
            Fields::Valu(vf)
                if name == "v_mov_b32"
                    && vf.abs == 0
                    && vf.neg == 0
                    && !vf.clamp
                    && vf.omod == 0
                    && vf.dpp.is_none()
                    && vf.sdwa.is_none() =>
            {
                const_u32(p, def_inst, read(vf.src.first()?)?, depth - 1)
            }
            _ => None,
        }
    }

    // Provable unsigned upper bound of `ov` regardless of memory contents.
    fn max_u32(
        p: &Program,
        def_inst: &HashMap<Value, (usize, usize)>,
        ov: OpVal,
        depth: u8,
    ) -> Option<u32> {
        if let Some(k) = const_u32(p, def_inst, ov, depth) {
            return Some(k);
        }
        let OpVal::Val(v) = ov else { return None };
        if depth == 0 {
            return None;
        }
        let &(b, i) = def_inst.get(&v)?;
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let read = |op: &Operand| -> Option<OpVal> {
            match *op {
                Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map(OpVal::Val),
                Operand::Scalar { code, .. } if code != NULL => {
                    inst.read(Reg::S(code)).map(OpVal::Val)
                }
                Operand::Scalar { .. } => Some(OpVal::Const(0)),
                Operand::Const(c) => crate::resource::inline(c).map(OpVal::Const),
                Operand::Literal(x) => Some(OpVal::Const(x)),
                Operand::Attr { .. } => None,
            }
        };
        match &inst.fields {
            Fields::Sop { src, .. } => match name {
                "s_mov_b32" => max_u32(p, def_inst, read(src.first()?)?, depth - 1),
                "s_and_b32" => {
                    let a = max_u32(p, def_inst, read(src.first()?)?, depth - 1);
                    let b = max_u32(p, def_inst, read(src.get(1)?)?, depth - 1);
                    match (a, b) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    }
                }
                "s_min_u32" => {
                    let a = max_u32(p, def_inst, read(src.first()?)?, depth - 1);
                    let b = max_u32(p, def_inst, read(src.get(1)?)?, depth - 1);
                    match (a, b) {
                        (Some(x), Some(y)) => Some(x.min(y)),
                        (Some(x), None) | (None, Some(x)) => Some(x),
                        (None, None) => None,
                    }
                }
                "s_lshr_b32" => {
                    let sh = const_u32(p, def_inst, read(src.get(1)?)?, depth - 1)? & 31;
                    if sh == 0 {
                        max_u32(p, def_inst, read(src.first()?)?, depth - 1)
                    } else {
                        let base = max_u32(p, def_inst, read(src.first()?)?, depth - 1)
                            .unwrap_or(u32::MAX);
                        Some(base >> sh)
                    }
                }
                "s_bfe_u32" => {
                    let k = const_u32(p, def_inst, read(src.get(1)?)?, depth - 1)?;
                    let w = (k >> 16) & 0x7F;
                    (w < 32).then(|| if w == 0 { 0 } else { (1u32 << w) - 1 })
                }
                "s_bcnt1_i32_b32" => Some(32),
                "s_bcnt1_i32_b64" => Some(64),
                _ => None,
            },
            Fields::Valu(vf)
                if vf.abs == 0
                    && vf.neg == 0
                    && !vf.clamp
                    && vf.omod == 0
                    && vf.dpp.is_none()
                    && vf.sdwa.is_none() =>
            {
                match name {
                    "v_mov_b32" | "v_readfirstlane_b32" => {
                        max_u32(p, def_inst, read(vf.src.first()?)?, depth - 1)
                    }
                    "v_and_b32" | "v_min_u32" => {
                        let a = max_u32(p, def_inst, read(vf.src.first()?)?, depth - 1);
                        let b = max_u32(p, def_inst, read(vf.src.get(1)?)?, depth - 1);
                        match (a, b) {
                            (Some(x), Some(y)) => Some(x.min(y)),
                            (Some(x), None) | (None, Some(x)) => Some(x),
                            (None, None) => None,
                        }
                    }
                    "v_lshrrev_b32" => {
                        let sh = const_u32(p, def_inst, read(vf.src.first()?)?, depth - 1)? & 31;
                        if sh == 0 {
                            max_u32(p, def_inst, read(vf.src.get(1)?)?, depth - 1)
                        } else {
                            let base = max_u32(p, def_inst, read(vf.src.get(1)?)?, depth - 1)
                                .unwrap_or(u32::MAX);
                            Some(base >> sh)
                        }
                    }
                    "v_bfe_u32" => {
                        let w = const_u32(p, def_inst, read(vf.src.get(2)?)?, depth - 1)? & 31;
                        Some(if w == 0 { 0 } else { (1u32 << w) - 1 })
                    }
                    "v_mbcnt_lo_u32_b32" => Some(32),
                    "v_mbcnt_hi_u32_b32" => Some(64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    // Returns true iff `(b == want_branch)` implies `(target == target_val)`.
    let bdd_implies = |b: Bool, want_branch: bool, target: Atom, target_val: bool| -> bool {
        fn can_reach(
            bools: &crate::structure::Bools,
            node: Bool,
            want: bool,
            target: Atom,
            forced: bool,
            seen: &mut HashSet<Bool>,
        ) -> bool {
            if node == Bool::FALSE {
                return !want;
            }
            if node == Bool::TRUE {
                return want;
            }
            if seen.len() >= 512 {
                // Bail out conservatively (pretend reachable -> not implied).
                return true;
            }
            if !seen.insert(node) {
                return false;
            }
            let Some((atom, lo, hi)) = bools.node(node) else {
                return true;
            };
            if atom == target {
                let next = if forced { hi } else { lo };
                can_reach(bools, next, want, target, forced, seen)
            } else {
                can_reach(bools, lo, want, target, forced, seen)
                    || can_reach(bools, hi, want, target, forced, seen)
            }
        }
        let mut seen = HashSet::new();
        !can_reach(&st.bools, b, want_branch, target, !target_val, &mut seen)
    };

    // Match an update instruction `next_v` as `phi_val + step` (non-zero i32).
    let const_step = |next_v: Value, phi_val: Value| -> Option<i32> {
        let &(ub, ui) = def_inst.get(&next_v)?;
        let inst = &p.blocks[ub].insts[ui];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { dst, src, imm } => match name {
                "s_addk_i32" => {
                    let cur = read_op(inst, dst.as_ref()?)?;
                    let OpVal::Val(cv) = cur else { return None };
                    let k = i32::from((*imm)? as i16);
                    (cv == phi_val && k != 0).then_some(k)
                }
                "s_add_i32" | "s_add_u32" => {
                    let (a, b) = (read_op(inst, src.first()?)?, read_op(inst, src.get(1)?)?);
                    match (a, b) {
                        (OpVal::Val(v), other) | (other, OpVal::Val(v)) if v == phi_val => {
                            let k = const_u32(p, &def_inst, other, 4)? as i32;
                            (k != 0).then_some(k)
                        }
                        _ => None,
                    }
                }
                "s_sub_i32" | "s_sub_u32" => {
                    let (a, b) = (read_op(inst, src.first()?)?, read_op(inst, src.get(1)?)?);
                    let OpVal::Val(v) = a else { return None };
                    if v != phi_val {
                        return None;
                    }
                    let k = const_u32(p, &def_inst, b, 4)? as i32;
                    let neg = k.checked_neg()?;
                    (neg != 0).then_some(neg)
                }
                _ => None,
            },
            Fields::Valu(vf)
                if vf.abs == 0
                    && vf.neg == 0
                    && !vf.clamp
                    && vf.omod == 0
                    && vf.dpp.is_none()
                    && vf.sdwa.is_none() =>
            {
                match name {
                    "v_add_nc_u32" | "v_add_co_u32" => {
                        let (a, b) =
                            (read_op(inst, vf.src.first()?)?, read_op(inst, vf.src.get(1)?)?);
                        match (a, b) {
                            (OpVal::Val(v), other) | (other, OpVal::Val(v)) if v == phi_val => {
                                let k = const_u32(p, &def_inst, other, 4)? as i32;
                                (k != 0).then_some(k)
                            }
                            _ => None,
                        }
                    }
                    "v_sub_nc_u32" | "v_sub_co_u32" => {
                        let (a, b) =
                            (read_op(inst, vf.src.first()?)?, read_op(inst, vf.src.get(1)?)?);
                        let OpVal::Val(v) = a else { return None };
                        if v != phi_val {
                            return None;
                        }
                        let k = const_u32(p, &def_inst, b, 4)? as i32;
                        let neg = k.checked_neg()?;
                        (neg != 0).then_some(neg)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };

    // Match a monotone 32-bit bitmask-shrinking update on `phi_val` -> max trips <= 32.
    let bitmask_shrink_trips = |next_v: Value, phi_val: Value| -> Option<u64> {
        let &(ub, ui) = def_inst.get(&next_v)?;
        let inst = &p.blocks[ub].insts[ui];
        let name = inst.name();
        let is_phi_minus_one = |ov: OpVal| -> bool {
            let OpVal::Val(v) = ov else { return false };
            const_step(v, phi_val) == Some(-1)
        };
        let is_firstbit_of_phi = |ov: OpVal| -> bool {
            let OpVal::Val(v) = ov else { return false };
            let Some(&(fb, fi)) = def_inst.get(&v) else {
                return false;
            };
            let finst = &p.blocks[fb].insts[fi];
            match &finst.fields {
                Fields::Sop { src, .. }
                    if matches!(finst.name(), "s_ff1_i32_b32" | "s_flbit_i32_b32") =>
                {
                    matches!(read_op(finst, src.first().unwrap_or(&Operand::Literal(0))), Some(OpVal::Val(x)) if x == phi_val)
                }
                Fields::Valu(vf)
                    if matches!(finst.name(), "v_ffbl_b32" | "v_ffbh_u32")
                        && vf.dpp.is_none()
                        && vf.sdwa.is_none() =>
                {
                    matches!(read_op(finst, vf.src.first().unwrap_or(&Operand::Literal(0))), Some(OpVal::Val(x)) if x == phi_val)
                }
                _ => false,
            }
        };
        match &inst.fields {
            Fields::Sop { dst, src, .. } => match name {
                "s_lshr_b32" | "s_lshl_b32" => {
                    let OpVal::Val(v) = read_op(inst, src.first()?)? else {
                        return None;
                    };
                    if v != phi_val {
                        return None;
                    }
                    let sh = const_u32(p, &def_inst, read_op(inst, src.get(1)?)?, 4)? & 31;
                    (sh > 0).then(|| 32u64.div_ceil(u64::from(sh)))
                }
                "s_and_b32" => {
                    let (a, b) = (read_op(inst, src.first()?)?, read_op(inst, src.get(1)?)?);
                    let ok = matches!(a, OpVal::Val(v) if v == phi_val) && is_phi_minus_one(b)
                        || matches!(b, OpVal::Val(v) if v == phi_val) && is_phi_minus_one(a);
                    ok.then_some(32)
                }
                "s_bitset0_b32" => {
                    let cur = read_op(inst, dst.as_ref()?)?;
                    let bit = read_op(inst, src.first()?)?;
                    (matches!(cur, OpVal::Val(v) if v == phi_val) && is_firstbit_of_phi(bit))
                        .then_some(32)
                }
                "s_andn2_b32" => {
                    let (a, b) = (read_op(inst, src.first()?)?, read_op(inst, src.get(1)?)?);
                    if !matches!(a, OpVal::Val(v) if v == phi_val) {
                        return None;
                    }
                    // s_andn2_b32 m, (1 << ff1(m))
                    let OpVal::Val(mask_v) = b else { return None };
                    let &(mb, mi) = def_inst.get(&mask_v)?;
                    let minst = &p.blocks[mb].insts[mi];
                    if minst.name() == "s_lshl_b32"
                        && let Fields::Sop { src: msrc, .. } = &minst.fields
                        && const_u32(p, &def_inst, read_op(minst, msrc.first()?)?, 4) == Some(1)
                        && is_firstbit_of_phi(read_op(minst, msrc.get(1)?)?)
                    {
                        return Some(32);
                    }
                    None
                }
                _ => None,
            },
            Fields::Valu(vf)
                if vf.abs == 0
                    && vf.neg == 0
                    && !vf.clamp
                    && vf.omod == 0
                    && vf.dpp.is_none()
                    && vf.sdwa.is_none() =>
            {
                match name {
                    "v_lshrrev_b32" | "v_lshlrev_b32" => {
                        let OpVal::Val(v) = read_op(inst, vf.src.get(1)?)? else {
                            return None;
                        };
                        if v != phi_val {
                            return None;
                        }
                        let sh = const_u32(p, &def_inst, read_op(inst, vf.src.first()?)?, 4)? & 31;
                        (sh > 0).then(|| 32u64.div_ceil(u64::from(sh)))
                    }
                    "v_and_b32" => {
                        let (a, b) =
                            (read_op(inst, vf.src.first()?)?, read_op(inst, vf.src.get(1)?)?);
                        let ok = matches!(a, OpVal::Val(v) if v == phi_val) && is_phi_minus_one(b)
                            || matches!(b, OpVal::Val(v) if v == phi_val) && is_phi_minus_one(a);
                        ok.then_some(32)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    };

    // Decode a comparison or nonzero-SCC instruction defining `v`.
    let decode_cmp = |v: Value| -> Option<(OpVal, CmpOp, OpVal)> {
        let &(cb, ci) = def_inst.get(&v)?;
        let inst = &p.blocks[cb].insts[ci];
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, imm, .. } => {
                if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
                    if op.ends_with("64") {
                        return None;
                    }
                    let (a, b) = if name.starts_with("s_cmpk_") {
                        let k = if op.ends_with("_i32") {
                            i32::from((*imm)? as i16) as u32
                        } else {
                            u32::from((*imm)?)
                        };
                        (read_op(inst, src.first()?)?, OpVal::Const(k))
                    } else {
                        (read_op(inst, src.first()?)?, read_op(inst, src.get(1)?)?)
                    };
                    let signed = op.ends_with("_i32");
                    let cop = match op.get(..2)? {
                        "eq" => CmpOp::Eq,
                        "lg" => CmpOp::Ne,
                        "lt" => if signed { CmpOp::LtS } else { CmpOp::LtU },
                        "le" => if signed { CmpOp::LeS } else { CmpOp::LeU },
                        "gt" => if signed { CmpOp::GtS } else { CmpOp::GtU },
                        "ge" => if signed { CmpOp::GeS } else { CmpOp::GeU },
                        _ => return None,
                    };
                    return Some((a, cop, b));
                }
                // RDNA2 ISA §12.1: bitwise & shift SOP2 instructions write SCC = (result != 0).
                if matches!(
                    name,
                    "s_and_b32" | "s_andn2_b32" | "s_lshr_b32" | "s_lshl_b32"
                ) && inst.write(Reg::Scc) == Some(v)
                {
                    let res = inst
                        .writes
                        .iter()
                        .find(|(r, _)| matches!(r, Reg::S(_)))
                        .map(|&(_, w)| w)?;
                    return Some((OpVal::Val(res), CmpOp::Ne, OpVal::Const(0)));
                }
                None
            }
            Fields::Valu(vf)
                if vf.abs == 0
                    && vf.neg == 0
                    && !vf.clamp
                    && vf.omod == 0
                    && vf.dpp.is_none()
                    && vf.sdwa.is_none() =>
            {
                let rest = name
                    .strip_prefix("v_cmp_")
                    .or_else(|| name.strip_prefix("v_cmpx_"))?;
                if rest.ends_with("64") || rest.ends_with("_f32") || rest.ends_with("_f16") {
                    return None;
                }
                let signed = rest.ends_with("_i32");
                if !signed && !rest.ends_with("_u32") {
                    return None;
                }
                let cop = match rest.get(..2)? {
                    "eq" => CmpOp::Eq,
                    "ne" | "lg" => CmpOp::Ne,
                    "lt" => if signed { CmpOp::LtS } else { CmpOp::LtU },
                    "le" => if signed { CmpOp::LeS } else { CmpOp::LeU },
                    "gt" => if signed { CmpOp::GtS } else { CmpOp::GtU },
                    "ge" => if signed { CmpOp::GeS } else { CmpOp::GeU },
                    _ => return None,
                };
                let (a, b) = (read_op(inst, vf.src.first()?)?, read_op(inst, vf.src.get(1)?)?);
                Some((a, cop, b))
            }
            _ => None,
        }
    };

    let mut bounded = HashSet::new();
    let limit = u64::from(stage_limit);
    for h in headers {
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| rpo[q] != usize::MAX && rpo[h] <= rpo[q])
            .collect();
        if latches.is_empty() || !latches.iter().all(|&q| dominates(h, q)) {
            continue;
        }
        // Natural loop body.
        let mut body: HashSet<usize> = HashSet::new();
        body.insert(h);
        let mut stack = latches.clone();
        while let Some(u) = stack.pop() {
            if body.insert(u) {
                for &pred in &p.blocks[u].preds {
                    if rpo[pred] != usize::MAX && !body.contains(&pred) {
                        stack.push(pred);
                    }
                }
            }
        }
        // Single-entry check.
        let reducible = body.iter().all(|&u| {
            u == h
                || p.blocks[u]
                    .preds
                    .iter()
                    .all(|&pred| rpo[pred] == usize::MAX || body.contains(&pred))
        });
        if !reducible {
            continue;
        }
        // Find guarding exit blocks (dominate all latches, branch out of body).
        let mut proven = false;
        'exits: for &e in &body {
            if !latches.iter().all(|&q| dominates(e, q)) {
                continue;
            }
            let LaneExit::Branch {
                when,
                taken,
                not_taken,
            } = st.exits[e]
            else {
                continue;
            };
            let (in_t, in_f) = (body.contains(&taken), body.contains(&not_taken));
            if in_t == in_f {
                continue;
            }
            let stay_val = in_t;
            for atom in st.bools.support(when) {
                let cmp_val = match atom {
                    Atom::Uniform(v) | Atom::Lane(v) => v,
                    _ => continue,
                };
                let need = if bdd_implies(when, stay_val, atom, true) {
                    true
                } else if bdd_implies(when, stay_val, atom, false) {
                    false
                } else {
                    continue;
                };
                let Some((lhs, raw_op, rhs)) = decode_cmp(cmp_val) else {
                    continue;
                };
                let stay_op = if need { raw_op } else { raw_op.negate() };
                // Test against each header phi.
                for phi in &p.blocks[h].phis {
                    // Collect preheader and back-edge incoming values.
                    let mut pre_inits = Vec::new();
                    let mut back_next: Option<Value> = None;
                    let mut back_ok = true;
                    for (&pred, &arg) in p.blocks[h].preds.iter().zip(&phi.args) {
                        if rpo[pred] == usize::MAX {
                            continue;
                        }
                        if body.contains(&pred) {
                            match back_next {
                                None => back_next = Some(arg),
                                Some(prev) if prev == arg => {}
                                Some(_) => back_ok = false,
                            }
                        } else {
                            pre_inits.push(arg);
                        }
                    }
                    let Some(next_val) = back_next.filter(|_| back_ok && !pre_inits.is_empty())
                    else {
                        continue;
                    };
                    // Update must dominate every latch and (for VGPRs) be unguarded in a per-lane loop.
                    let Some(&(ub, ui)) = def_inst.get(&next_val) else {
                        continue;
                    };
                    if !body.contains(&ub) || !latches.iter().all(|&q| dominates(ub, q)) {
                        continue;
                    }
                    if matches!(phi.reg, Reg::V(_))
                        && (st.guards[ub][ui].is_some() || st.wide.contains(&e))
                    {
                        continue;
                    }
                    // Orient comparison so `var` (either `phi.value` or `next_val`) is on the left.
                    let (is_post, op, bound) = match (lhs, rhs) {
                        (OpVal::Val(v), b) if v == phi.value => (false, stay_op, b),
                        (OpVal::Val(v), b) if v == next_val => (true, stay_op, b),
                        (b, OpVal::Val(v)) if v == phi.value => (false, stay_op.swap(), b),
                        (b, OpVal::Val(v)) if v == next_val => (true, stay_op.swap(), b),
                        _ => continue,
                    };
                    // `bound` must be loop-invariant.
                    let bound_invariant = match bound {
                        OpVal::Const(_) => true,
                        OpVal::Val(bv) => def_block.get(&bv).is_none_or(|b| !body.contains(b)),
                    };
                    if !bound_invariant {
                        continue;
                    }

                    // Pattern 2: Monotone 32-bit bitmask-shrinking loop (`x != 0` / `x >u 0`).
                    if matches!(op, CmpOp::Ne | CmpOp::GtU)
                        && const_u32(p, &def_inst, bound, 4) == Some(0)
                        && let Some(trips) = bitmask_shrink_trips(next_val, phi.value)
                        && trips <= limit
                    {
                        proven = true;
                        break 'exits;
                    }

                    // Pattern 1: Constant-step monotone induction variable.
                    let Some(step) = const_step(next_val, phi.value) else {
                        continue;
                    };
                    let inits: Option<Vec<u32>> = pre_inits
                        .iter()
                        .map(|&v| const_u32(p, &def_inst, OpVal::Val(v), 4))
                        .collect();
                    let Some(inits) = inits else { continue };
                    let trips: Option<u64> = if step > 0 {
                        let s = step as u64;
                        let init_u_min = *inits.iter().min().unwrap();
                        let init_u_max = *inits.iter().max().unwrap();
                        let init_s_min = inits.iter().map(|&x| x as i32).min().unwrap();
                        let init_s_max = inits.iter().map(|&x| x as i32).max().unwrap();
                        match op {
                            CmpOp::LtU | CmpOp::LeU => {
                                max_u32(p, &def_inst, bound, 5).and_then(|mb| {
                                    let no_wrap = u64::from(mb) + s <= u64::from(u32::MAX)
                                        && (!is_post
                                            || u64::from(init_u_max) + s <= u64::from(u32::MAX));
                                    if !no_wrap {
                                        return None;
                                    }
                                    if init_u_min > mb {
                                        Some(0)
                                    } else {
                                        Some(((u64::from(mb) - u64::from(init_u_min)) / s) + 1)
                                    }
                                })
                            }
                            CmpOp::LtS | CmpOp::LeS => {
                                const_u32(p, &def_inst, bound, 4).and_then(|kb| {
                                    let kb = kb as i32;
                                    let no_wrap = i64::from(kb) + i64::from(step)
                                        <= i64::from(i32::MAX)
                                        && i64::from(init_s_max) + i64::from(step)
                                            <= i64::from(i32::MAX);
                                    if !no_wrap {
                                        return None;
                                    }
                                    if init_s_min > kb {
                                        Some(0)
                                    } else {
                                        let span = (i64::from(kb) - i64::from(init_s_min)) as u64;
                                        Some((span / s) + 1)
                                    }
                                })
                            }
                            CmpOp::Ne => const_u32(p, &def_inst, bound, 4).and_then(|kb| {
                                let mut worst = 0u64;
                                for &init_k in &inits {
                                    let ok = if is_post {
                                        init_k < kb
                                    } else {
                                        init_k <= kb
                                    };
                                    if !ok {
                                        return None;
                                    }
                                    let diff = u64::from(kb - init_k);
                                    if diff % s != 0 {
                                        return None;
                                    }
                                    worst = worst.max(diff / s);
                                }
                                Some(worst)
                            }),
                            _ => None,
                        }
                    } else {
                        let d = (-i64::from(step)) as u64;
                        let init_u_min = *inits.iter().min().unwrap();
                        let init_u_max = *inits.iter().max().unwrap();
                        let init_s_min = inits.iter().map(|&x| x as i32).min().unwrap();
                        let init_s_max = inits.iter().map(|&x| x as i32).max().unwrap();
                        match op {
                            CmpOp::GtU | CmpOp::GeU => {
                                const_u32(p, &def_inst, bound, 4).and_then(|kb| {
                                    let no_wrap = if op == CmpOp::GeU {
                                        u64::from(kb) >= d
                                    } else {
                                        u64::from(kb) + 1 >= d
                                    } && (!is_post || u64::from(init_u_min) >= d);
                                    if !no_wrap {
                                        return None;
                                    }
                                    if init_u_max < kb {
                                        Some(0)
                                    } else {
                                        Some(((u64::from(init_u_max) - u64::from(kb)) / d) + 1)
                                    }
                                })
                            }
                            CmpOp::GtS | CmpOp::GeS => {
                                const_u32(p, &def_inst, bound, 4).and_then(|kb| {
                                    let kb = kb as i32;
                                    let no_wrap = i64::from(kb) - (d as i64) >= i64::from(i32::MIN)
                                        && (!is_post
                                            || i64::from(init_s_min) - (d as i64)
                                                >= i64::from(i32::MIN));
                                    if !no_wrap {
                                        return None;
                                    }
                                    if init_s_max < kb {
                                        Some(0)
                                    } else {
                                        let span = (i64::from(init_s_max) - i64::from(kb)) as u64;
                                        Some((span / d) + 1)
                                    }
                                })
                            }
                            CmpOp::Ne => const_u32(p, &def_inst, bound, 4).and_then(|kb| {
                                let mut worst = 0u64;
                                for &init_k in &inits {
                                    let ok = if is_post {
                                        init_k > kb
                                    } else {
                                        init_k >= kb
                                    };
                                    if !ok {
                                        return None;
                                    }
                                    let diff = u64::from(init_k - kb);
                                    if diff % d != 0 {
                                        return None;
                                    }
                                    worst = worst.max(diff / d);
                                }
                                Some(worst)
                            }),
                            _ => None,
                        }
                    };
                    if let Some(t) = trips
                        && t <= limit
                    {
                        proven = true;
                        break 'exits;
                    }
                }
            }
        }
        if proven {
            bounded.insert(h);
        }
    }
    bounded
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// Collects SSA values read by native 16-bit ALU, packed, or compare ops
/// (propagated backward through plain `v_mov_b32` and `v_pack_b32_f16`).
/// Producers (`v_cvt_f16_f32`, `d16` loads, `v_fma_mix*_f16`) only emit
/// `fptrunc` + native `half` when their output is in this set, avoiding
/// `fptrunc`+`bitcast`+`zext` expansion on isolated 16-bit packs.
fn find_16bit_consumers(p: &Program) -> HashSet<Value> {
    let mut need = HashSet::new();
    let is_16_consumer = |inst: &Inst| -> bool {
        let name = inst.name();
        if name.starts_with("v_pk_") {
            return true;
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            return !rest.starts_with("class_")
                && (rest.ends_with("_f16") || rest.ends_with("_u16") || rest.ends_with("_i16"));
        }
        matches!(
            name,
            "v_add_f16"
                | "v_sub_f16"
                | "v_subrev_f16"
                | "v_mul_f16"
                | "v_max_f16"
                | "v_min_f16"
                | "v_fma_f16"
                | "v_mad_f16"
                | "v_fmac_f16"
                | "v_mac_f16"
                | "v_max3_f16"
                | "v_min3_f16"
                | "v_med3_f16"
                | "v_rcp_f16"
                | "v_sqrt_f16"
                | "v_rsq_f16"
                | "v_log_f16"
                | "v_exp_f16"
                | "v_fract_f16"
                | "v_trunc_f16"
                | "v_floor_f16"
                | "v_ceil_f16"
                | "v_rndne_f16"
                | "v_sin_f16"
                | "v_cos_f16"
                | "v_cvt_f16_u16"
                | "v_cvt_f16_i16"
                | "v_cvt_u16_f16"
                | "v_cvt_i16_f16"
                | "v_add_nc_u16"
                | "v_sub_nc_u16"
                | "v_subrev_nc_u16"
                | "v_mul_lo_u16"
                | "v_lshlrev_b16"
                | "v_lshrrev_b16"
                | "v_ashrrev_i16"
                | "v_max_u16"
                | "v_max_i16"
                | "v_min_u16"
                | "v_min_i16"
        )
    };
    for blk in &p.blocks {
        for inst in &blk.insts {
            if is_16_consumer(inst) {
                for &(_, v) in &inst.reads {
                    need.insert(v);
                }
            }
        }
    }
    // Propagate backward through plain moves and packs so upstream conversions stay native.
    for _ in 0..2 {
        let mut added = false;
        for blk in p.blocks.iter().rev() {
            for inst in blk.insts.iter().rev() {
                let name = inst.name();
                if matches!(name, "v_mov_b32" | "v_pack_b32_f16")
                    && inst.writes.iter().any(|&(_, w)| need.contains(&w))
                {
                    for &(_, r) in &inst.reads {
                        added |= need.insert(r);
                    }
                }
            }
        }
        if !added {
            break;
        }
    }
    need
}

/// Whether `inst` writes UAV or global memory (excluding thread-private
/// scratch and workgroup-local LDS, which is fenced by TGSM bit 3).
fn is_uav_write(inst: &Inst) -> bool {
    let name = inst.name();
    match inst.fields {
        Fields::Image { .. } | Fields::Buffer { .. } | Fields::Smem { .. } => {
            name.contains("store") || name.contains("atomic")
        }
        Fields::Flat { .. } => {
            !name.starts_with("scratch_") && (name.contains("store") || name.contains("atomic"))
        }
        _ => false,
    }
}

/// Whether `inst` reads or writes UAV or global memory (including scalar
/// buffer/memory loads, which may observe prior UAV stores after `s_barrier`).
fn is_uav_access(inst: &Inst) -> bool {
    let name = inst.name();
    match inst.fields {
        Fields::Image { .. } | Fields::Smem { .. } => true,
        Fields::Buffer { .. } => !matches!(name, "buffer_gl0_inv" | "buffer_gl1_inv"),
        Fields::Flat { .. } => !name.starts_with("scratch_"),
        _ => false,
    }
}

/// Per-`s_barrier` CFG reachability analysis (`VICTORY_SHADER_SCOPED_BARRIER=1`):
/// returns the `s_barrier` sites that need the global UAV fence (`mode |= 2`),
/// i.e., where a UAV/global write can reach the barrier along some CFG path AND
/// a UAV/global access is reachable after the barrier (including around loop
/// back-edges). An `s_barrier` outside that set only synchronizes the workgroup
/// and LDS (`1 | 8`).
fn barriers_needing_uav_fence(p: &Program, st: &Structured) -> HashSet<Site> {
    let n = p.blocks.len();
    if n == 0 {
        return HashSet::new();
    }
    let all_barriers = || -> HashSet<Site> {
        let mut out = HashSet::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, inst) in blk.insts.iter().enumerate() {
                if inst.name() == "s_barrier" {
                    out.insert((b, i));
                }
            }
        }
        out
    };
    let mut succs = vec![Vec::new(); n];
    for (b, exit) in st.exits.iter().enumerate().take(n) {
        match *exit {
            LaneExit::Jump(t) => succs[b].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succs[b].push(taken);
                if not_taken != taken {
                    succs[b].push(not_taken);
                }
            }
            LaneExit::End => {}
            LaneExit::Indirect => return all_barriers(),
        }
    }
    // Restrict propagation to blocks reachable from block 0 in the lowered CFG.
    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    reach[0] = true;
    while let Some(b) = stack.pop() {
        for &s in &succs[b] {
            if s < n && !reach[s] {
                reach[s] = true;
                stack.push(s);
            }
        }
    }
    let mut preds = vec![Vec::new(); n];
    for b in 0..n {
        if !reach[b] {
            continue;
        }
        for &s in &succs[b] {
            if s < n && reach[s] {
                preds[s].push(b);
            }
        }
    }
    let block_writes: Vec<bool> = p
        .blocks
        .iter()
        .map(|blk| blk.insts.iter().any(is_uav_write))
        .collect();
    let block_accesses: Vec<bool> = p
        .blocks
        .iter()
        .map(|blk| blk.insts.iter().any(is_uav_access))
        .collect();

    // Forward fixpoint: can a UAV write reach entry of block `b`?
    let mut write_in = vec![false; n];
    let mut write_out = block_writes.clone();
    loop {
        let mut changed = false;
        for b in 0..n {
            if !reach[b] || !write_out[b] {
                continue;
            }
            for &s in &succs[b] {
                if s < n && reach[s] && !write_in[s] {
                    write_in[s] = true;
                    write_out[s] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Backward fixpoint: is a UAV access reachable from exit of block `b`?
    let mut access_out = vec![false; n];
    let mut access_in = block_accesses.clone();
    loop {
        let mut changed = false;
        for s in 0..n {
            if !reach[s] || !access_in[s] {
                continue;
            }
            for &b in &preds[s] {
                if !access_out[b] {
                    access_out[b] = true;
                    access_in[b] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut needed = HashSet::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if !reach[b] {
            continue;
        }
        let mut seen_write = write_in[b];
        for (i, inst) in blk.insts.iter().enumerate() {
            if inst.name() == "s_barrier" {
                let access_after =
                    access_out[b] || blk.insts[i + 1..].iter().any(is_uav_access);
                if seen_write && access_after {
                    needed.insert((b, i));
                }
            }
            if is_uav_write(inst) {
                seen_write = true;
            }
        }
    }
    needed
}

/// Layout and synchronization strategy for console wave64 half-wave exchange
/// slots in LDS (`VICTORY_SHADER_WAVE64=barrier`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ExchangeMode {
    /// Legacy: 2 dwords per console wave, 2 barriers per exchange.
    Legacy,
    /// 4 dwords per console wave: coalesced 2-dword pairs, 2 barriers per exchange.
    PairOnly,
    /// 10 dwords per console wave: two 4-dword ping-pong banks (1 barrier per
    /// inline exchange/pair/readlane) plus 2-dword scratch slot for out-of-line
    /// exchanges (`scc_some` / `mask_dword`).
    PingPongPair,
}

#[derive(Clone, PartialEq, Eq)]
enum TidVal {
    Const(u32),
    PerThread(Vec<u32>),
}

impl TidVal {
    fn get(&self, t: usize) -> u32 {
        match self {
            TidVal::Const(k) => *k,
            TidVal::PerThread(v) => v[t],
        }
    }
}

/// Collects atoms whose truth value is forced whenever BDD `b` evaluates to true.
fn required_bool_atoms(st: &Structured, mut b: Bool) -> HashMap<Atom, bool> {
    let mut req = HashMap::new();
    let mut steps = 0usize;
    while steps < 64 {
        steps += 1;
        let Some((atom, low, high)) = st.bools.node(b) else {
            break;
        };
        if low == Bool::FALSE {
            req.insert(atom, true);
            b = high;
        } else if high == Bool::FALSE {
            req.insert(atom, false);
            b = low;
        } else {
            break;
        }
    }
    req
}

/// Evaluates BDD `b` under a partial assignment `req` of atoms, returning
/// `Some(val)` when `b` is forced to a constant `val`.
fn eval_bool_under(st: &Structured, b: Bool, req: &HashMap<Atom, bool>, depth: u8) -> Option<bool> {
    if b == Bool::FALSE {
        return Some(false);
    }
    if b == Bool::TRUE {
        return Some(true);
    }
    if depth == 0 {
        return None;
    }
    let (atom, low, high) = st.bools.node(b)?;
    match req.get(&atom).copied() {
        Some(true) => eval_bool_under(st, high, req, depth - 1),
        Some(false) => eval_bool_under(st, low, req, depth - 1),
        None => {
            let l = eval_bool_under(st, low, req, depth - 1)?;
            let h = eval_bool_under(st, high, req, depth - 1)?;
            (l == h).then_some(l)
        }
    }
}

fn guard_implies(st: &Structured, outer: Option<Bool>, outer_req: &HashMap<Atom, bool>, inner: Bool) -> bool {
    if inner == Bool::TRUE {
        return true;
    }
    outer.is_some_and(|g| g == inner || eval_bool_under(st, inner, outer_req, 16) == Some(true))
}

/// Abstract state of unsynchronized LDS accesses in `split_lds` mode since the
/// last full workgroup sync (`barrier` with wait + TGSM fence).
#[derive(Clone, PartialEq, Eq)]
enum SplitLdsState {
    /// No unsynchronized LDS accesses since the last workgroup sync.
    Clean,
    /// Only plain `ds_read*` accesses since the last workgroup sync (RAR is safe).
    ReadsOnly,
    /// Only plain `ds_write*` accesses, all proven to execute only in a single
    /// thread `t` (regardless of address; intra-thread order is preserved by hardware).
    WritesSingleThread(u16),
    /// Only plain `ds_write*` accesses, mapping each potentially written LDS
    /// dword `d` to the unique thread `t` that wrote it (`u16::MAX` if multiple
    /// threads wrote `d`). Bounded to <= 8192 dwords.
    WritesDisjoint(HashMap<u32, u16>),
    /// Unsynchronized writes of unknown/unproven addresses.
    WritesAny,
    /// Both reads and writes, or atomics / mixed accesses.
    Both,
}

impl SplitLdsState {
    fn join(a: &Self, b: &Self) -> Self {
        use SplitLdsState::*;
        match (a, b) {
            (Clean, x) | (x, Clean) => x.clone(),
            (Both, _) | (_, Both) => Both,
            (ReadsOnly, ReadsOnly) => ReadsOnly,
            (ReadsOnly, _) | (_, ReadsOnly) => Both,
            (WritesSingleThread(t1), WritesSingleThread(t2)) if t1 == t2 => WritesSingleThread(*t1),
            (WritesDisjoint(m1), WritesDisjoint(m2)) if m1.len() + m2.len() <= 8192 => {
                let mut out = m1.clone();
                for (&d, &t) in m2 {
                    out.entry(d)
                        .and_modify(|prev| {
                            if *prev != t {
                                *prev = u16::MAX;
                            }
                        })
                        .or_insert(t);
                }
                if out.len() <= 8192 {
                    WritesDisjoint(out)
                } else {
                    WritesAny
                }
            }
            (WritesAny, _)
            | (_, WritesAny)
            | (WritesSingleThread(_), _)
            | (_, WritesSingleThread(_))
            | (WritesDisjoint(_), WritesDisjoint(_)) => WritesAny,
        }
    }
}

/// Pure per-thread RDNA2 IR evaluator over threadgroup `[0..N)` for proving
/// single-thread guards and cross-thread dword-disjoint `ds_write*` addresses.
struct TidEval<'a> {
    p: &'a Program,
    st: &'a Structured,
    def_inst: HashMap<Value, (usize, usize)>,
    tid_inputs: HashMap<Value, u8>,
    threads: [u32; 3],
    n: usize,
}

impl<'a> TidEval<'a> {
    fn new(p: &'a Program, st: &'a Structured, io: &Io, threads: [u32; 3]) -> Self {
        let mut def_inst = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, inst) in blk.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    def_inst.insert(v, (b, i));
                }
            }
        }
        let mut tid_inputs = HashMap::new();
        for &(v, input) in &io.inputs {
            if let Input::ThreadIdInGroup(c) = input {
                tid_inputs.insert(v, c);
            }
        }
        let n = threads.iter().product::<u32>() as usize;
        Self {
            p,
            st,
            def_inst,
            tid_inputs,
            threads,
            n,
        }
    }

    fn eval_op(
        &self,
        inst: &Inst,
        op: &Operand,
        guard: Option<Bool>,
        guard_req: &HashMap<Atom, bool>,
        depth: u8,
        memo: &mut HashMap<Value, Option<TidVal>>,
    ) -> Option<TidVal> {
        match *op {
            Operand::Const(k @ 128..=192) => Some(TidVal::Const(u32::from(k - 128))),
            Operand::Const(k @ 193..=208) => Some(TidVal::Const((-1i32 - i32::from(k - 193)) as u32)),
            Operand::Literal(x) => Some(TidVal::Const(x)),
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg))?;
                self.eval_val(v, guard, guard_req, depth, memo)
            }
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                self.eval_val(v, guard, guard_req, depth, memo)
            }
            _ => None,
        }
    }

    fn eval_val(
        &self,
        v: Value,
        guard: Option<Bool>,
        guard_req: &HashMap<Atom, bool>,
        depth: u8,
        memo: &mut HashMap<Value, Option<TidVal>>,
    ) -> Option<TidVal> {
        if let Some(hit) = memo.get(&v) {
            return hit.clone();
        }
        if depth == 0 {
            return None;
        }
        let res = self.eval_val_inner(v, guard, guard_req, depth, memo);
        memo.insert(v, res.clone());
        res
    }

    fn eval_val_inner(
        &self,
        v: Value,
        guard: Option<Bool>,
        guard_req: &HashMap<Atom, bool>,
        depth: u8,
        memo: &mut HashMap<Value, Option<TidVal>>,
    ) -> Option<TidVal> {
        if let Some(&c) = self.tid_inputs.get(&v) {
            let [tx, ty, _] = self.threads;
            let out: Vec<u32> = (0..self.n as u32)
                .map(|t| match c {
                    0 => t % tx,
                    1 => (t / tx) % ty,
                    _ => t / (tx * ty),
                })
                .collect();
            return Some(TidVal::PerThread(out));
        }
        let &(db, di) = self.def_inst.get(&v)?;
        let inst = &self.p.blocks[db].insts[di];
        if let Some(ig) = self.st.guards.get(db).and_then(|g| g.get(di)).copied().flatten()
            && !guard_implies(self.st, guard, guard_req, ig)
        {
            return None;
        }
        let name = inst.name();
        let bin = |a: TidVal, b: TidVal, f: fn(u32, u32) -> u32| -> TidVal {
            match (a, b) {
                (TidVal::Const(x), TidVal::Const(y)) => TidVal::Const(f(x, y)),
                (a, b) => TidVal::PerThread((0..self.n).map(|t| f(a.get(t), b.get(t))).collect()),
            }
        };
        let tern = |a: TidVal, b: TidVal, c: TidVal, f: fn(u32, u32, u32) -> u32| -> TidVal {
            match (a, b, c) {
                (TidVal::Const(x), TidVal::Const(y), TidVal::Const(z)) => TidVal::Const(f(x, y, z)),
                (a, b, c) => TidVal::PerThread(
                    (0..self.n)
                        .map(|t| f(a.get(t), b.get(t), c.get(t)))
                        .collect(),
                ),
            }
        };
        match &inst.fields {
            Fields::Sop { src, .. } => match name {
                "s_mov_b32" => self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo),
                "s_add_u32" | "s_add_i32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    u32::wrapping_add,
                )),
                "s_sub_u32" | "s_sub_i32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    u32::wrapping_sub,
                )),
                "s_lshl_b32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    |x, sh| x.wrapping_shl(sh & 31),
                )),
                "s_lshr_b32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    |x, sh| x.wrapping_shr(sh & 31),
                )),
                "s_and_b32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    |x, y| x & y,
                )),
                "s_or_b32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    |x, y| x | y,
                )),
                "s_xor_b32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    |x, y| x ^ y,
                )),
                "s_mul_i32" => Some(bin(
                    self.eval_op(inst, src.first()?, guard, guard_req, depth - 1, memo)?,
                    self.eval_op(inst, src.get(1)?, guard, guard_req, depth - 1, memo)?,
                    u32::wrapping_mul,
                )),
                _ => None,
            },
            Fields::Valu(vf) => {
                if vf.abs != 0
                    || vf.neg != 0
                    || vf.clamp
                    || vf.omod != 0
                    || vf.dpp.is_some()
                    || vf.sdwa.is_some()
                    || vf.opsel != 0
                {
                    return None;
                }
                match name {
                    "v_mov_b32" => {
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)
                    }
                    "v_cndmask_b32" => {
                        let mask_v = match vf.src.get(2) {
                            Some(&Operand::Scalar { code, .. }) if code != NULL => {
                                inst.read(Reg::S(code))
                            }
                            _ => None,
                        }?;
                        let cond = *self.st.masks.get(&mask_v)?;
                        match eval_bool_under(self.st, cond, guard_req, 16) {
                            Some(true) => self.eval_op(
                                inst,
                                vf.src.get(1)?,
                                guard,
                                guard_req,
                                depth - 1,
                                memo,
                            ),
                            Some(false) => self.eval_op(
                                inst,
                                vf.src.first()?,
                                guard,
                                guard_req,
                                depth - 1,
                                memo,
                            ),
                            None => None,
                        }
                    }
                    "v_add_nc_u32" | "v_add_co_u32" | "v_add_u32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        u32::wrapping_add,
                    )),
                    "v_sub_nc_u32" | "v_sub_co_u32" | "v_sub_u32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        u32::wrapping_sub,
                    )),
                    "v_subrev_nc_u32" | "v_subrev_co_u32" | "v_subrev_u32" => Some(bin(
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        u32::wrapping_sub,
                    )),
                    "v_lshlrev_b32" => Some(bin(
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        |x, sh| x.wrapping_shl(sh & 31),
                    )),
                    "v_lshrrev_b32" => Some(bin(
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        |x, sh| x.wrapping_shr(sh & 31),
                    )),
                    "v_and_b32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        |x, y| x & y,
                    )),
                    "v_or_b32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        |x, y| x | y,
                    )),
                    "v_xor_b32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        |x, y| x ^ y,
                    )),
                    "v_mul_lo_u32" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        u32::wrapping_mul,
                    )),
                    "v_mul_u32_u24" => Some(bin(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        |x, y| (x & 0x00FF_FFFF).wrapping_mul(y & 0x00FF_FFFF),
                    )),
                    "v_lshl_add_u32" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |a, sh, c| a.wrapping_shl(sh & 31).wrapping_add(c),
                    )),
                    "v_lshl_or_b32" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |a, sh, c| a.wrapping_shl(sh & 31) | c,
                    )),
                    "v_and_or_b32" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |a, b, c| (a & b) | c,
                    )),
                    "v_add3_u32" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |a, b, c| a.wrapping_add(b).wrapping_add(c),
                    )),
                    "v_mad_u32_u24" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |a, b, c| {
                            (a & 0x00FF_FFFF)
                                .wrapping_mul(b & 0x00FF_FFFF)
                                .wrapping_add(c)
                        },
                    )),
                    "v_bfe_u32" => Some(tern(
                        self.eval_op(inst, vf.src.first()?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(1)?, guard, guard_req, depth - 1, memo)?,
                        self.eval_op(inst, vf.src.get(2)?, guard, guard_req, depth - 1, memo)?,
                        |src, off, width| {
                            let o = off & 31;
                            let w = width & 31;
                            if w == 0 {
                                0
                            } else {
                                (src >> o) & ((1u32 << w) - 1)
                            }
                        },
                    )),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Computes a conservative over-approximation of which threads `0..N` can
    /// satisfy `guard`. Any conjunct comparing pure `tid` expressions narrows
    /// the active thread mask; unknown conjuncts leave threads active.
    fn active_threads(&self, guard: Option<Bool>, req: &HashMap<Atom, bool>) -> Vec<bool> {
        let mut active = vec![true; self.n];
        if guard.is_none() || req.is_empty() {
            return active;
        }
        let empty_req = HashMap::new();
        let mut memo = HashMap::new();
        for (&atom, &want) in req {
            let cmp_v = match atom {
                Atom::Lane(v) => v,
                Atom::Constant(mask) => {
                    for (t, on) in active.iter_mut().enumerate() {
                        if *on && (((mask >> (t & 63)) & 1 != 0) != want) {
                            *on = false;
                        }
                    }
                    continue;
                }
                _ => continue,
            };
            let Some(&(cb, ci)) = self.def_inst.get(&cmp_v) else {
                continue;
            };
            let inst = &self.p.blocks[cb].insts[ci];
            let Fields::Valu(vf) = &inst.fields else {
                continue;
            };
            if vf.abs != 0 || vf.neg != 0 || vf.dpp.is_some() || vf.sdwa.is_some() || vf.opsel != 0
            {
                continue;
            }
            let suffix = inst
                .name()
                .strip_prefix("v_cmp_")
                .or_else(|| inst.name().strip_prefix("v_cmpx_"));
            let Some(suffix) = suffix else { continue };
            let cmp_fn: fn(u32, u32) -> bool = match suffix {
                "eq_u32" | "eq_i32" => |a, b| a == b,
                "ne_u32" | "ne_i32" | "lg_u32" | "lg_i32" => |a, b| a != b,
                "lt_u32" => |a, b| a < b,
                "le_u32" => |a, b| a <= b,
                "gt_u32" => |a, b| a > b,
                "ge_u32" => |a, b| a >= b,
                "lt_i32" => |a, b| (a as i32) < (b as i32),
                "le_i32" => |a, b| (a as i32) <= (b as i32),
                "gt_i32" => |a, b| (a as i32) > (b as i32),
                "ge_i32" => |a, b| (a as i32) >= (b as i32),
                _ => continue,
            };
            let (Some(s0), Some(s1)) = (vf.src.first(), vf.src.get(1)) else {
                continue;
            };
            let Some(a) = self.eval_op(inst, s0, None, &empty_req, 12, &mut memo) else {
                continue;
            };
            let Some(b) = self.eval_op(inst, s1, None, &empty_req, 12, &mut memo) else {
                continue;
            };
            for (t, on) in active.iter_mut().enumerate() {
                if *on && cmp_fn(a.get(t), b.get(t)) != want {
                    *on = false;
                }
            }
        }
        active
    }
}

/// Exact classification of a `ds_*` instruction for `split_lds` barrier dataflow.
enum DsAccess {
    Read,
    /// Plain `ds_write*` (not `_rtn` / atomic):
    /// - `single_thread`: `Some(t)` if only thread `t` can execute it.
    /// - `dwords`: `Some(map)` of every LDS dword `d` potentially written, mapped
    ///   to its unique writer thread `t` (`u16::MAX` if multiple threads write `d`).
    /// - `sub_dword`: true for `ds_write_b8`/`ds_write_b16` (RMW via atomics).
    Write {
        single_thread: Option<u16>,
        dwords: Option<HashMap<u32, u16>>,
        sub_dword: bool,
    },
    Atomic,
}

fn classify_ds_access(
    inst: &Inst,
    b: usize,
    i: usize,
    eval: &TidEval<'_>,
) -> Option<DsAccess> {
    let Fields::Ds {
        addr,
        offset0,
        offset1,
        gds,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let name = inst.name();
    if *gds || name.starts_with("ds_swizzle") || name.contains("permute") {
        return None;
    }
    if name.starts_with("ds_read") {
        return Some(DsAccess::Read);
    }
    if !name.starts_with("ds_write") || name.contains("_rtn") {
        return Some(DsAccess::Atomic);
    }
    let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
    let width = |n: &str| match n.rsplit('_').next() {
        Some("b64") => 2u32,
        Some("b96") => 3,
        Some("b128") => 4,
        _ => 1,
    };
    let base_name = name.trim_end_matches("_hi").trim_end_matches("_d16");
    let sub_dword = matches!(base_name, "ds_write_b8" | "ds_write_b16")
        && (base_name == name || name.ends_with("_d16_hi"));
    let byte_offsets: Vec<u32> = if sub_dword {
        vec![offset]
    } else if let Some(rest) = name.strip_prefix("ds_write") {
        if rest.starts_with('2') {
            let w = width(name);
            let scale = 4 * w * if name.contains("st64") { 64 } else { 1 };
            let mut offs = Vec::new();
            for o in [u32::from(*offset0) * scale, u32::from(*offset1) * scale] {
                for k in 0..w {
                    offs.push(o.wrapping_add(4 * k));
                }
            }
            offs
        } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
            let w = width(name);
            (0..w).map(|k| offset.wrapping_add(4 * k)).collect()
        } else {
            return Some(DsAccess::Atomic);
        }
    } else {
        return Some(DsAccess::Atomic);
    };

    let guard = eval.st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
    let req = guard
        .map(|g| required_bool_atoms(eval.st, g))
        .unwrap_or_default();
    let active = eval.active_threads(guard, &req);
    let mut only_thread: Option<u16> = None;
    let mut active_count = 0usize;
    for (t, &on) in active.iter().enumerate() {
        if on {
            only_thread = Some(t as u16);
            active_count += 1;
        }
    }
    let single_thread = if active_count == 1 { only_thread } else { None };
    if active_count == 0 {
        return Some(DsAccess::Write {
            single_thread: None,
            dwords: Some(HashMap::new()),
            sub_dword,
        });
    }

    let dwords = addr.as_ref().and_then(|a_op| {
        let mut memo = HashMap::new();
        let a_val = eval.eval_op(inst, a_op, guard, &req, 12, &mut memo)?;
        let mut map: HashMap<u32, u16> = HashMap::new();
        for (t, &on) in active.iter().enumerate() {
            if !on {
                continue;
            }
            let base_a = a_val.get(t);
            let tid = t as u16;
            for &boff in &byte_offsets {
                let d = base_a.wrapping_add(boff) >> 2;
                map.entry(d)
                    .and_modify(|prev| {
                        if *prev != tid {
                            *prev = u16::MAX;
                        }
                    })
                    .or_insert(tid);
                if map.len() > 8192 {
                    return None;
                }
            }
        }
        Some(map)
    });
    Some(DsAccess::Write {
        single_thread,
        dwords,
        sub_dword,
    })
}

/// Forward CFG dataflow for `split_lds` (`VICTORY_SHADER_WAVE64=barrier`):
/// returns the exact `(block, inst)` `ds_*` sites that require a pre-access
/// workgroup barrier to preserve console wave64 intra-wave LDS ordering across
/// two 32-lane host waves.
fn find_split_lds_barriers(
    p: &Program,
    st: &Structured,
    io: &Io,
    threads: [u32; 3],
    lds_meet: Option<&(Vec<bool>, Vec<(bool, bool)>)>,
    no_barrier: &HashSet<usize>,
    fence_only: &HashSet<usize>,
) -> HashSet<Site> {
    let n = p.blocks.len();
    let total_threads = threads.iter().product::<u32>();
    let all_ds_sites = || -> HashSet<Site> {
        let mut out = HashSet::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            if lds_meet.is_some_and(|(all, _)| !all[b]) {
                continue;
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                let name = inst.name();
                if matches!(inst.fields, Fields::Ds { .. })
                    && !(name.starts_with("ds_swizzle") || name.contains("permute"))
                {
                    out.insert((b, i));
                }
            }
        }
        out
    };
    if n == 0 || total_threads == 0 || total_threads > 1024 || meeting_mode() & 1 == 0 {
        return all_ds_sites();
    }
    let mut succs = vec![Vec::new(); n];
    for (b, exit) in st.exits.iter().enumerate().take(n) {
        match *exit {
            LaneExit::Jump(t) => succs[b].push(t),
            LaneExit::Branch {
                taken, not_taken, ..
            } => {
                succs[b].push(taken);
                if not_taken != taken {
                    succs[b].push(not_taken);
                }
            }
            LaneExit::End => {}
            LaneExit::Indirect => return all_ds_sites(),
        }
    }
    let mut reach = vec![false; n];
    let mut stack = vec![0usize];
    reach[0] = true;
    while let Some(b) = stack.pop() {
        for &s in &succs[b] {
            if s < n && !reach[s] {
                reach[s] = true;
                stack.push(s);
            }
        }
    }
    let eval = TidEval::new(p, st, io, threads);
    let mut ds_info: HashMap<Site, DsAccess> = HashMap::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if !reach[b] {
            continue;
        }
        for (i, inst) in blk.insts.iter().enumerate() {
            if let Some(info) = classify_ds_access(inst, b, i, &eval) {
                ds_info.insert((b, i), info);
            }
        }
    }
    let barrier_waits = |b: usize| -> bool {
        if no_barrier.contains(&b) {
            return false;
        }
        match super::group_sync() {
            0 => false,
            1 => !fence_only.contains(&b),
            _ => true,
        }
    };
    let step_ds = |state: &mut SplitLdsState, info: &DsAccess, can_sync: bool| -> bool {
        use SplitLdsState::*;
        if !can_sync {
            // Inside a non-all-lanes region (guarded by surrounding `lds_meeting()`):
            // never inject a per-ds barrier, just record the access conservatively.
            match info {
                DsAccess::Read => *state = SplitLdsState::join(state, &ReadsOnly),
                DsAccess::Write { .. } => *state = SplitLdsState::join(state, &WritesAny),
                DsAccess::Atomic => *state = Both,
            }
            return false;
        }
        match info {
            DsAccess::Read => {
                let need = !matches!(state, Clean | ReadsOnly);
                *state = ReadsOnly;
                need
            }
            DsAccess::Write {
                single_thread,
                dwords,
                sub_dword,
            } => {
                // Sub-dword RMW (`ds_write_b8`/`b16`) where multiple threads hit
                // the same 32-bit dword behaves like an atomic RMW.
                let sub_multi = *sub_dword
                    && dwords
                        .as_ref()
                        .is_none_or(|m| m.values().any(|&t| t == u16::MAX));
                if sub_multi && single_thread.is_none() {
                    let need = !matches!(state, Clean);
                    *state = Both;
                    return need;
                }
                let post_clean = || -> SplitLdsState {
                    if let Some(t) = *single_thread {
                        WritesSingleThread(t)
                    } else if let Some(m) = dwords {
                        WritesDisjoint(m.clone())
                    } else {
                        WritesAny
                    }
                };
                match state {
                    Clean => {
                        *state = post_clean();
                        false
                    }
                    WritesSingleThread(prev_t) if *single_thread == Some(*prev_t) => false,
                    WritesDisjoint(prev_map) => {
                        if let Some(new_map) = dwords {
                            let collision = new_map.iter().any(|(&d, &t)| {
                                prev_map
                                    .get(&d)
                                    .is_some_and(|&pt| pt == u16::MAX || t == u16::MAX || pt != t)
                            });
                            if !collision && prev_map.len() + new_map.len() <= 8192 {
                                for (&d, &t) in new_map {
                                    prev_map.entry(d).or_insert(t);
                                }
                                return false;
                            }
                        }
                        *state = post_clean();
                        true
                    }
                    _ => {
                        *state = post_clean();
                        true
                    }
                }
            }
            DsAccess::Atomic => {
                let need = !matches!(state, Clean);
                *state = Both;
                need
            }
        }
    };

    let simulate_block = |b: usize, init: &SplitLdsState, record: &mut Option<HashSet<Site>>| -> SplitLdsState {
        let mut st_cur = init.clone();
        let in_all = lds_meet.is_none_or(|(all, _)| all[b]);
        if lds_meet.is_some_and(|(_, m)| m[b].0) {
            st_cur = SplitLdsState::Clean;
        }
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if inst.name() == "s_barrier" {
                if barrier_waits(b) {
                    st_cur = SplitLdsState::Clean;
                }
                continue;
            }
            if let Some(info) = ds_info.get(&(b, i)) {
                let need = step_ds(&mut st_cur, info, in_all);
                if need
                    && let Some(set) = record.as_mut()
                {
                    set.insert((b, i));
                }
            }
        }
        if lds_meet.is_some_and(|(_, m)| m[b].1) {
            st_cur = SplitLdsState::Clean;
        }
        st_cur
    };

    // Monotone forward fixpoint: both `state_in[b]` and `state_out[b]` only grow,
    // guaranteeing sound convergence over arbitrary loops and back-edges.
    let mut state_in: Vec<Option<SplitLdsState>> = vec![None; n];
    let mut state_out: Vec<Option<SplitLdsState>> = vec![None; n];
    let mut joins = vec![0u8; n];
    state_in[0] = Some(SplitLdsState::Clean);
    let mut no_rec: Option<HashSet<Site>> = None;
    loop {
        let mut changed = false;
        for b in 0..n {
            let Some(ref sin) = state_in[b] else {
                continue;
            };
            let out_sim = simulate_block(b, sin, &mut no_rec);
            let out_new = match &state_out[b] {
                None => out_sim,
                Some(prev) => SplitLdsState::join(prev, &out_sim),
            };
            if state_out[b].as_ref() != Some(&out_new) {
                state_out[b] = Some(out_new.clone());
                changed = true;
            }
            for &s in &succs[b] {
                if s >= n || !reach[s] {
                    continue;
                }
                let next_in = match &state_in[s] {
                    None => out_new.clone(),
                    Some(prev) => {
                        let mut j = SplitLdsState::join(prev, &out_new);
                        if j != *prev {
                            joins[s] = joins[s].saturating_add(1);
                            if joins[s] >= 4 && matches!(j, SplitLdsState::WritesDisjoint(_)) {
                                j = SplitLdsState::WritesAny;
                            }
                        }
                        j
                    }
                };
                if state_in[s].as_ref() != Some(&next_in) {
                    state_in[s] = Some(next_in);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut needed = Some(HashSet::new());
    for b in 0..n {
        if let Some(ref sin) = state_in[b] {
            let _ = simulate_block(b, sin, &mut needed);
        }
    }
    needed.unwrap()
}

impl<'a> Lower<'a> {
    fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.ordered = s.pixel && p.blocks.iter().flat_map(|b| &b.insts).any(sets_pops_packer);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        // The console's early depth test, where it asks for one and the
        // switch is on (`VICTORY_EARLY_DEPTH=1`).
        if let StageIo::Ps {
            db_shader_control, ..
        } = &x.native.io
            && super::early_depth_of(*db_shader_control, &s.outputs, super::early_depth())
                == super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH_STENCIL;
        }
        // (the signatures stay whole while the program is lowered: rows of 16-bit values and
        // the like are found by the elements around them; what is left out goes at the end)
        let (drop_in, drop_out) = super::link::left_out(&x.inputs, &x.outputs);
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let uav_barriers = if super::shader_scoped_barrier()
            && insts().any(|i| i.name() == "s_barrier")
        {
            Some(barriers_needing_uav_fence(p, x.st))
        } else {
            None
        };
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        let mut exchange_mode = ExchangeMode::Legacy;
        // a console wave64 program in host waves of 32: the LDS dword of `wave_base`'s counter
        let mut halves: Option<u32> = None;
        // `VICTORY_THREAD_TICKET=1`: the LDS dword of the group counter ([`ticket`])
        let mut ticket: Option<u32> = None;
        let paired = PAIRED.get() && x.native.wave64 && host_max_wave() == 32;
        if let StageIo::Cs(cs) = x.native.io
            && paired
        {
            // (`with_paired_lanes`) a host wave of 32 for each console wave of the group, its
            // threads in a row; the caller has checked that the console's waves are full
            let waves = cs.threads.iter().product::<u32>().div_ceil(64);
            s.threads = Some([32 * waves, 1, 1]);
            s.lds_dwords = cs.lds_bytes() / 4;
            if waves > 1 {
                // `wave_base`'s counter: a dword past the program's LDS, or the program's
                // first where it takes all a host group has (32 KiB)
                let slot = if s.lds_dwords < 8192 { s.lds_dwords } else { 0 };
                s.lds_dwords = s.lds_dwords.max(slot + 1);
                halves = Some(slot);
            }
            console_lanes = true;
            s.wave_size = Some(32);
        } else if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            // (a folded program, `crate::fold`, is the console's lane layout throughout: one
            // host wave of 32 per console wave, whatever cross-lane code it has; its only one
            // may be a `v_permlane`, which the list below does not name)
            console_lanes = FOLDED.get()
                || insts().any(|i| {
                let n = i.name();
                n.starts_with("ds_swizzle")
                    || n.contains("permute")
                    || n.starts_with("v_mbcnt")
                    || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                    || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                    || reads_mask_as_data(x.st, i)
            }) || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `v_permlane16` / `v_permlanex16`, which the ISA confines there – runs
            // exactly in waves of 32: the thread relabelling makes each host wave one half of a
            // console wave (lanes 32k..32k+31). Not when it crosses halves (`v_mbcnt`,
            // `v_readlane`, `v_writelane`, `ds_(b)permute`, masks as numbers or lane-constant
            // masks), nor when LDS may be shared within the console wave without barriers (a
            // group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64 && host_max_wave() == 32 && (console_lanes || one_wave && s.lds_dwords > 0) {
                let bpermute_half = super::shader_bpermute_half();
                let crosses = insts().any(|i| {
                    let n = i.name();
                    n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || n.starts_with("ds_permute")
                        // RDNA 2 ISA §10.4.4: wave64 `ds_bpermute_b32` stays inside each 32-lane half.
                        || (!bpermute_half && n.starts_with("ds_bpermute"))
                        || reads_mask_as_data(x.st, i)
                }) || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    let lds = |i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                    };
                    if let Some(all) = all_lane_blocks(x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().all(|inst| {
                                !lds(inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok && let Some(meet) = lds_meetings(p, x.st, &all) {
                            lds_meet = Some((all.clone(), meet));
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false) && blk.insts.iter().any(lds) {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through exchange dwords past the program's LDS
                                let waves = group.div_ceil(64);
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                if super::shader_wave64() != 0 && group > 32 {
                                    // Reserve 1 dword for `halves` (`wave_base`) below.
                                    if s.lds_dwords + 10 * waves < 8192 {
                                        exchange_mode = ExchangeMode::PingPongPair;
                                        s.lds_dwords += 10 * waves;
                                    } else if s.lds_dwords + 4 * waves < 8192 {
                                        exchange_mode = ExchangeMode::PairOnly;
                                        s.lds_dwords += 4 * waves;
                                    } else {
                                        s.lds_dwords += 2 * waves;
                                    }
                                } else {
                                    s.lds_dwords += 2 * waves;
                                }
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute")
                            || (!bpermute_half && n.starts_with("ds_bpermute"))
                        {
                            if bpermute_half {
                                "ds_permute"
                            } else {
                                "ds_(b)permute"
                            }
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all) if lds_meetings(p, x.st, &all).is_none() => {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            if wave == 32 && x.native.wave64 {
                // console threads go to host waves in the order the waves take them (`wave_base`)
                halves = Some(s.lds_dwords);
                s.lds_dwords += 1;
            } else if console_lanes && ticket::wanted(cs.threads, wave) && s.lds_dwords < 8192 && ticket::on() {
                // the flat id rounded down is not a host wave's base on every host
                ticket = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            let all = all_lane_blocks(x.st);
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::new()
        };
        let mut no_barrier = HashSet::new();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.mesh = Some(super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        let split_lds_barriers = if split_lds && super::shader_wave64() != 0 {
            let threads = match x.native.io {
                StageIo::Cs(cs) => cs.threads,
                _ => [1, 1, 1],
            };
            Some(find_split_lds_barriers(
                p,
                x.st,
                x.io,
                threads,
                lds_meet.as_ref(),
                &no_barrier,
                &fence_only,
            ))
        } else {
            None
        };
        // A derivative-taking group with rows numbers its console lanes in 2x2 blocks
        // (`VICTORY_SHADER_DERIV_QUADS`); only the relabelled thread id sees that.
        let deriv_blocks = match x.native.io {
            StageIo::Cs(cs) if console_lanes && super::shader_deriv_quads() => {
                derivative_blocks(cs.threads, insts().any(|i| implicit_derivative(i.name())))
            }
            _ => None,
        };
        let idiom = super::shader_idiom();
        let ieee_mode = x.ieee_mode || insts().any(sets_mode_ieee);
        s.m.strict_float = ieee_mode;
        s.m.paired = paired;
        s.m.split_lds = split_lds;
        let div_idioms = if idiom {
            find_div_idioms(p)
        } else {
            HashSet::new()
        };
        let native_16bit = super::use_native_16bit();
        let uses_16bit = if native_16bit {
            find_16bit_consumers(p)
        } else {
            HashSet::new()
        };
        let entry = s.entry;
        Lower {
            s,
            x,
            table: super::desc_loads().into_iter().map(|d| (d.offset, d)).collect(),
            bad,
            lane_fail: HashMap::new(),
            vals: HashMap::new(),
            floats: HashMap::new(),
            half_floats: HashMap::new(),
            half_ints: HashMap::new(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: HashMap::new(),
            lane_bits: HashMap::new(),
            phi_at,
            page_there: None,
            root_copy: None,
            body_entry: entry,
            partial_active: None,
            mask_phis: HashMap::new(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::new(),
            stale: HashSet::new(),
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            half_views: Default::default(),
            halves_only: Default::default(),
            uint_places: Default::default(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get() && std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::new(),
            strides: HashMap::new(),
            edges: HashMap::new(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            uav_barriers,
            src0: None,
            console_lanes,
            deriv_blocks,
            split_lds,
            split_lds_barriers,
            lds_meet,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => lane_uniform(p, x.st, all),
                _ => HashSet::new(),
            },
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            exchange,
            exchange_mode,
            exchange_parity: None,
            exchange_parity_phi: vec![None; p.blocks.len()],
            exchange_parity_out: vec![None; p.blocks.len()],
            every_lane: if FOLDED.get() { all_lane_blocks(x.st) } else { None },
            clane: None,
            pair: None,
            halves,
            ticket,
            wave_base: None,
            wave_rank: None,
            flat: None,
            sums64: HashMap::new(),
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::new(),
            balloting: HashSet::new(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::new(),
            section_out: HashSet::new(),
            code_table: None,
            code_bounds: None,
            counters: HashMap::new(),
            traces: p.blocks.iter().any(|b| b.insts.iter().any(|i| i.name().starts_with("image_bvh"))),
            abort: None,
            counted_only: HashSet::new(),
            forced_exits: HashMap::new(),
            twin: paired.then(Box::default),
            upper: false,
            lds_last: None,
            // (one console wave per group: every thread of the group is one host wave's, and
            // the paired form makes each branch the wave's, so all of them reach each block)
            paired_sync: paired && halves.is_none() && super::shader_paired_lds_sync(),
            lds_synced_at: None,
            lane_scalars: if paired { lane_scalars(p, x.res) } else { HashSet::new() },
            drop_in,
            drop_out,
            idiom,
            ieee_mode,
            div_idioms,
            native_16bit,
            uses_16bit,
        }
    }

    /// Element `id` of the inputs (`input`) or the vertex outputs as the finished signature
    /// numbers it, without those left out ([`super::link`]).
    fn sig_id(&self, input: bool, id: usize) -> u32 {
        let drop = if input { &self.drop_in } else { &self.drop_out };
        (id - drop.iter().take(id).filter(|&&d| d).count()) as u32
    }

    /// The paired form: makes the other console lane of this thread the one being lowered.
    fn swap_lanes(&mut self) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.half_floats, &mut t.half_floats);
        std::mem::swap(&mut self.half_ints, &mut t.half_ints);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.handles, &mut t.handles);
        std::mem::swap(&mut self.strides, &mut t.strides);
        std::mem::swap(&mut self.clane, &mut t.clane);
        self.upper = !self.upper;
    }

    /// The paired form: `f` for each console lane of this thread, the lower one first; the lane
    /// being lowered stays the same.
    fn both<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T, Why>) -> Result<[T; 2], Why> {
        let was = self.upper;
        if was {
            self.swap_lanes();
        }
        let lo = f(self);
        self.swap_lanes();
        let hi = f(self);
        if !was {
            self.swap_lanes();
        }
        Ok([lo?, hi?])
    }

    /// The paired form: `lo` as the lower lane's value of `v`, `hi` as the upper lane's.
    fn put_lanes(&mut self, v: Value, lo: Val, hi: Val) {
        let (mine, other) = if self.upper { (hi, lo) } else { (lo, hi) };
        self.vals.insert(v, mine);
        if let Some(t) = self.twin.as_deref_mut() {
            t.vals.insert(v, other);
        }
    }

    /// Reads one little-endian dword from `code` at byte offset `at`, zero-padding
    /// a partial trailing chunk identically to `chunks(4)`.
    fn code_word_at(code: &[u8], at: usize) -> u32 {
        let mut w = [0u8; 4];
        if let Some(slice) = code.get(at..) {
            let n = slice.len().min(4);
            w[..n].copy_from_slice(&slice[..n]);
        }
        u32::from_le_bytes(w)
    }

    fn def_inst(&self, v: Value) -> Option<&'a Inst> {
        let &b = self.def_block.get(&v)?;
        self.x.p.blocks[b]
            .insts
            .iter()
            .find(|inst| inst.writes.iter().any(|w| w.1 == v))
    }

    /// Resolves an IR operand to either a constant `u32` (looking through
    /// unmodified `s_mov_b32`/`v_mov_b32` copies) or an SSA `Value`.
    fn ir_const_or_val(&self, inst: &Inst, op: &Operand, depth: u32) -> Option<Result<u32, Value>> {
        match *op {
            Operand::Literal(x) => Some(Ok(x)),
            Operand::Const(c) => crate::resource::inline(c).map(Ok),
            Operand::Scalar { code, .. } if code != NULL => {
                let v = inst.read(Reg::S(code))?;
                Some(self.ir_const_follow(v, depth))
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg))?;
                Some(self.ir_const_follow(v, depth))
            }
            _ => None,
        }
    }

    fn ir_const_follow(&self, v: Value, depth: u32) -> Result<u32, Value> {
        if depth == 0 {
            return Err(v);
        }
        let Some(def) = self.def_inst(v) else {
            return Err(v);
        };
        match (def.name(), &def.fields) {
            ("s_mov_b32", Fields::Sop { src, .. })
                if def.writes.first().is_some_and(|w| w.1 == v) =>
            {
                src.first()
                    .and_then(|o| self.ir_const_or_val(def, o, depth - 1))
                    .unwrap_or(Err(v))
            }
            ("v_mov_b32", Fields::Valu(f))
                if def.writes.first().is_some_and(|w| w.1 == v)
                    && f.abs == 0
                    && f.neg == 0
                    && f.sdwa.is_none()
                    && f.dpp.is_none() =>
            {
                f.src
                    .first()
                    .and_then(|o| self.ir_const_or_val(def, o, depth - 1))
                    .unwrap_or(Err(v))
            }
            _ => Err(v),
        }
    }

    /// Computes the constant byte offset (`pc_next + const_adds`) of an IR value
    /// built on an `s_getpc_b64` low dword (matching `resource::code_base` +
    /// `sum`). Returns `None` if `v` does not carry an `s_getpc_b64` spine.
    fn code_arm_base(&self, v: Value, depth: u32) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let inst = self.def_inst(v)?;
        match (inst.name(), &inst.fields) {
            ("s_getpc_b64", _) if inst.writes.first().is_some_and(|w| w.1 == v) => {
                Some(inst.machine.offset as u32 + 4)
            }
            ("s_mov_b32", Fields::Sop { src, .. })
                if inst.writes.first().is_some_and(|w| w.1 == v) =>
            {
                match self.ir_const_or_val(inst, src.first()?, 4)? {
                    Err(inner) => self.code_arm_base(inner, depth - 1),
                    Ok(_) => None,
                }
            }
            ("v_mov_b32" | "v_readfirstlane_b32", Fields::Valu(f))
                if inst.writes.first().is_some_and(|w| w.1 == v)
                    && f.abs == 0
                    && f.neg == 0
                    && f.sdwa.is_none()
                    && f.dpp.is_none() =>
            {
                match self.ir_const_or_val(inst, f.src.first()?, 4)? {
                    Err(inner) => self.code_arm_base(inner, depth - 1),
                    Ok(_) => None,
                }
            }
            ("s_add_u32" | "s_add_i32", Fields::Sop { src, .. })
                if inst.writes.first().is_some_and(|w| w.1 == v) =>
            {
                let a = self.ir_const_or_val(inst, src.first()?, 4)?;
                let b = self.ir_const_or_val(inst, src.get(1)?, 4)?;
                self.code_add_base(a, b, depth - 1)
            }
            ("v_add_co_u32" | "v_add_nc_u32", Fields::Valu(f))
                if f.abs == 0
                    && f.neg == 0
                    && f.sdwa.is_none()
                    && f.dpp.is_none()
                    && matches!(f.dst, Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(v)) =>
            {
                let a = self.ir_const_or_val(inst, f.src.first()?, 4)?;
                let b = self.ir_const_or_val(inst, f.src.get(1)?, 4)?;
                self.code_add_base(a, b, depth - 1)
            }
            _ => None,
        }
    }

    fn code_add_base(
        &self,
        a: Result<u32, Value>,
        b: Result<u32, Value>,
        depth: u32,
    ) -> Option<u32> {
        match (a, b) {
            (Err(va), Ok(k)) => self.code_arm_base(va, depth).map(|base| base.wrapping_add(k)),
            (Ok(k), Err(vb)) => self.code_arm_base(vb, depth).map(|base| base.wrapping_add(k)),
            (Err(va), Err(vb)) => match (self.code_arm_base(va, depth), self.code_arm_base(vb, depth))
            {
                (Some(base), None) | (None, Some(base)) => Some(base),
                _ => None,
            },
            _ => None,
        }
    }

    /// Minimum referenced byte offset for a `param == CODE` address, looking
    /// through `resource::code_join` phis (which carry `offset = 0` because
    /// each incoming arm already includes its own `s_getpc_b64` offset).
    fn code_address_min_base(&self, a: Address) -> u32 {
        if let Some(d) = a.dynamic
            && let Some(&(b, pi)) = self.phi_at.get(&d)
        {
            let args = &self.x.p.blocks[b].phis[pi].args;
            let mut min_arm: Option<u32> = None;
            let mut any_pc = false;
            let mut all_pc = true;
            for &arg in args {
                if arg == d {
                    continue;
                }
                match self.code_arm_base(arg, 8) {
                    Some(base) => {
                        any_pc = true;
                        let off = base.wrapping_add(a.offset) & !3;
                        min_arm = Some(min_arm.map_or(off, |m| m.min(off)));
                    }
                    None => all_pc = false,
                }
            }
            if any_pc {
                return if all_pc {
                    min_arm.unwrap_or(0)
                } else {
                    0
                };
            }
        }
        a.offset & !3
    }

    /// Tight `(first_byte, dedup_dwords)` slice of `self.x.native.code` for
    /// `VICTORY_SHADER_CODE_TABLE=1`: computes `first` across all `CODE`
    /// addresses (including `code_join` phi arms and `s_buffer_load` immediate
    /// offsets) and trims identical trailing padding dwords (such as `s_code_end`
    /// `0xBF9F0000`), keeping one copy of the final dword so out-of-range
    /// clamping returns the exact same value.
    fn code_table_bounds(&mut self) -> Result<(u32, u32), Why> {
        if let Some(b) = self.code_bounds {
            return Ok(b);
        }
        let mut first: Option<u32> = None;
        let mut note = |off: u32| {
            let aligned = off & !3;
            first = Some(first.map_or(aligned, |m| m.min(aligned)));
        };
        for &(_, a) in &self.x.res.scalar {
            if a.param == CODE {
                note(self.code_address_min_base(a));
            }
        }
        for d in &self.x.res.descriptors {
            let inst_off = match self
                .x
                .p
                .blocks
                .get(d.site.0)
                .and_then(|blk| blk.insts.get(d.site.1))
            {
                Some(Inst {
                    fields: Fields::Smem { offset, .. },
                    ..
                }) => *offset,
                _ => 0,
            };
            for l in d.source.leaves() {
                if let Source::Built { address, .. } = l
                    && address.param == CODE
                {
                    let base = self.code_address_min_base(*address);
                    note(base);
                    if inst_off != 0 {
                        note(base.wrapping_add(inst_off as u32));
                    }
                }
            }
        }
        let first = first.ok_or("a code table")?;
        let code = &self.x.native.code;
        let tail = code
            .get(first as usize..)
            .ok_or("a code table past the code")?;
        let total = tail.len().div_ceil(4) as u32;
        if total == 0 {
            return Err("a code table past the code");
        }
        // Strip duplicate trailing dwords (keeping 1 copy of the final dword):
        // out-of-range clamp returns `words[len - 1]`, which is identical for
        // every index in `[len - 1 .. total]`.
        let last_word = Self::code_word_at(code, first as usize + 4 * (total as usize - 1));
        let mut len = total;
        while len > 1
            && Self::code_word_at(code, first as usize + 4 * (len as usize - 2)) == last_word
        {
            len -= 1;
        }
        self.code_bounds = Some((first, len));
        Ok((first, len))
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        if super::shader_code_table() {
            let (base_v, add_k) = self.s.m.split_const_add(byte);
            if base_v.is_none() {
                let (base, len) = self.code_table_bounds()?;
                let rel = add_k.wrapping_sub(base);
                let idx = (rel >> 2).min(len - 1);
                let word = Self::code_word_at(&self.x.native.code, base as usize + 4 * idx as usize);
                return Ok(self.s.m.i32(word));
            }
            let (g, base, len) = match self.code_table {
                Some(t) => t,
                None => {
                    let (first, len) = self.code_table_bounds()?;
                    let code = &self.x.native.code;
                    let elems: Vec<V> = (0..len)
                        .map(|i| {
                            let w = Self::code_word_at(code, first as usize + 4 * i as usize);
                            self.s.m.i32(w)
                        })
                        .collect();
                    let arr = self.s.m.array(len, self.s.t.i32);
                    let init = self.s.m.aggregate(arr, &elems);
                    let g = self.s.m.constant_global_unnamed("code", init);
                    let t = (g, first, len);
                    self.code_table = Some(t);
                    t
                }
            };
            let c = self.cur;
            let x = base_v.unwrap();
            let rel = if add_k == base {
                x
            } else if add_k > base {
                let d = self.s.m.i32(add_k - base);
                self.s.m.bin(c, Bin::Add, x, d)
            } else {
                let d = self.s.m.i32(base - add_k);
                self.s.m.bin(c, Bin::Sub, x, d)
            };
            let two = self.s.m.i32(2);
            let index = self.s.m.bin(c, Bin::LShr, rel, two);
            let last = self.s.m.i32(len - 1);
            let over = self.s.m.cmp(c, pred::IUGT, index, last);
            let index = self.s.m.select(c, over, last, index);
            let at = self.s.m.element(c, g, index);
            return Ok(self.s.m.load(c, at));
        }
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let first = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(*address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        self.root_copy = None;
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.effect_guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            let writes = name.contains("store") || name.contains("atomic");
            match self.root_memory(&src, off, guard, writes) {
                Some((h, byte)) => {
                    off = byte;
                    Some(h)
                }
                None => Some(self.handle((b, i), &src, false, (11, 0))?),
            }
        };
        let c = self.cur;
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        if super::shader_wide_sbuf() >= 2
            && sub.is_none()
            && n > 1
            && let Some(h) = h
        {
            for (k, x) in self.raw_dwords_wide(h, off, n, true).into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u16), x, guard);
            }
            return Ok(());
        }
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u16), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::new();
        for b in 0..p.blocks.len() {
            let found = super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// [`Self::section_inst`] in the paired form: a value over the wave's lanes takes both
    /// lanes of every thread ([`Self::paired_shape`]), a lane's own value each lane's.
    fn paired_section_inst(&mut self, b: usize, i: usize, start: usize) {
        use super::wave::Shape;
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let shape = match self.section_out.contains(&w) {
                true => self.sections[&b][&start].shapes.get(&w).copied(),
                false => None,
            };
            let made = match shape {
                None => Err(UNKNOWN),
                Some(sh @ (Shape::Active(..) | Shape::Prefix(..) | Shape::Sum64 { .. })) => self.paired_shape(sh),
                Some(sh) => self.both(|l| l.shape(sh, false)),
            };
            match made {
                Ok([lo, hi]) => self.put_lanes(w, Val::I32(lo), Val::I32(hi)),
                Err(why) => self.put_lanes(w, Val::Missing(why), Val::Missing(why)),
            }
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    fn shape(&mut self, shape: super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Sum64 { high, lo, hi, mask } => {
                return self.sum64(lo, hi, mask).map(|d| d[usize::from(high)]);
            }
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let mut on = self.boolean(m, c)?;
                // (EXEC on entry leaves out the threads past a DispatchX count)
                if let Some(active) = self.partial_active
                    && self.x.st.active.contains(&mask)
                {
                    on = self.s.m.bin(c, Bin::And, on, active);
                }
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let mut on = self.boolean(m, c)?;
        if let Some(active) = self.partial_active
            && self.x.st.active.contains(&mask)
        {
            on = self.s.m.bin(c, Bin::And, on, active);
        }
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = self.host_wave_op(op, arg, float, prefix)?;
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.1) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves_inline(c, tb, true);
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, r, add)
                }
                None => {
                    let rb = bits(self, r);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves_inline(c, rb, true);
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    self.join_halves(op, lo, hi, float)
                }
            }
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `op` of `arg` (`float`: a float, else bits) over this host wave's active lanes; with
    /// `prefix` the sum over the lanes below each lane (`Some(true)`: and the lane's own).
    fn host_wave_op(
        &mut self,
        op: super::wave::Op,
        arg: V,
        float: bool,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        use super::wave::Op;
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        })
    }

    /// The results of a reduction by `op` (`float`: floats, else bits) over the two halves of
    /// a console wave, joined into the wave's.
    fn join_halves(&mut self, op: super::wave::Op, lo: V, hi: V, float: bool) -> V {
        use super::wave::Op;
        let c = self.cur;
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            _ => {
                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                let code = match op {
                    Op::MaxF => 35,
                    Op::MinF => 36,
                    Op::MinU => 40,
                    Op::MaxU => 39,
                    Op::MinI => 38,
                    _ => 37,
                };
                self.s.op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
            }
        }
    }

    /// [`Self::shape`] of a reduction or prefix in the paired form, over the console wave's 64
    /// lanes: for the lower and the upper lane of this thread. Each half is a host wave
    /// operation over the lower or the upper lanes, and the halves join as two host waves' do
    /// in `shape`: a reduction of the two results, a prefix of the upper lanes after the lower
    /// lanes' total.
    fn paired_shape(&mut self, shape: super::wave::Shape) -> Result<[V; 2], Why> {
        use super::wave::{Op, Shape};
        if let Shape::Sum64 { high, lo, hi, mask } = shape {
            return self.paired_sum64(high, lo, hi, mask);
        }
        let (op, src, mask, ident, prefix) = match shape {
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::Prefix(op, src, mask, ident, inclusive) => (op, src, mask, ident, Some(inclusive)),
            _ => return Err("a whole-wave section value of another shape"),
        };
        let &m = self.x.st.masks.get(&mask).ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let [lo, hi] = self.both(|l| {
            let on = l.boolean(m, c)?;
            let x = l.i32_of(src)?;
            let id = l.s.m.i32(ident);
            Ok(l.s.m.select(c, on, x, id))
        })?;
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            if prefix.is_some() {
                return Err("a wave prefix of an operation other than a sum");
            }
            let (lo, hi) = (self.half_tree(lo, 5), self.half_tree(hi, 5));
            let r = self.join_half_sums(lo, hi);
            return Ok([r, r]);
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (lo, hi) = if float { (self.as_float(lo), self.as_float(hi)) } else { (lo, hi) };
        let r = match prefix {
            Some(inclusive) => {
                let mine = self.host_wave_op(op, lo, float, Some(inclusive))?;
                let theirs = self.host_wave_op(op, hi, float, Some(inclusive))?;
                let below = self.host_wave_op(op, lo, float, None)?;
                [mine, self.s.m.bin(c, Bin::Add, theirs, below)]
            }
            None => {
                let lo = self.host_wave_op(op, lo, float, None)?;
                let hi = self.host_wave_op(op, hi, float, None)?;
                let r = self.join_halves(op, lo, hi, float);
                [r, r]
            }
        };
        Ok(if float { r.map(|x| self.as_int(x)) } else { r })
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: added in f32 and rounded to 16 bits, to nearest
    /// ([`Self::f16_nearest`]).
    fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_nearest(f)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// That needs every lane of a full wave there to be read: refused where not every lane
    /// runs, in a thread group that does not fill its waves, and for each half-wave on its
    /// own (half a sum is no sum).
    fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some((_, false, _)), _) => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.st).is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every {
            if halves {
                need(self.cur_ir);
                return Err(WHERE);
            }
            return Ok(self.half_sum_present(x));
        }
        let c = self.cur;
        let mine = self.half_tree(x, if halves { 5 } else { 6 });
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves_inline(c, mine, true);
        Ok(self.join_half_sums(lo, hi))
    }

    /// The first `steps` levels of [`Self::half_sum`]'s tree over this host wave: its lanes'
    /// sum when they are all of its waves' lanes (6 steps for 64, 5 for 32), in the low half;
    /// the high half lane 0's.
    fn half_tree(&mut self, x: V, steps: u32) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let mut sum = x;
        for step in 0..steps {
            let bit = self.s.m.i32(1 << step);
            let partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            let theirs = self.read_lane(sum, partner);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        let first = self.read_lane(x, zero);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        self.s.m.bin(c, Bin::Or, first, sum)
    }

    /// The last addition of [`Self::half_sum`]'s tree: the sums of a console wave's two halves
    /// (from [`Self::half_tree`]), with the high half of the lower one's (lane 0's).
    fn join_half_sums(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        self.s.m.bin(c, Bin::Or, first, total)
    }

    /// [`Self::half_sum`] in one host wave of 64 where some lanes have left (a thread past
    /// the end of the data returns early): the console runs the sum in every lane, a lane
    /// outside EXEC with +0, so after step k every lane of an aligned run of 2^k lanes holds
    /// that run's partial sum, the lanes that left included. A lane reads its partner run's
    /// sum from the first lane of that run that is here, and +0 where none is (every lane of
    /// the run left, so its terms were all +0). Lane 0's high half likewise: 0 if it left.
    fn half_sum_present(&mut self, x: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let here = self.s.m.bool(true);
        let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[here]);
        let (blo, bhi) = (self.s.m.extract(c, ballot, 0), self.s.m.extract(c, ballot, 1));
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let [zero, k31, k32] = [0, 31, 32].map(|k| self.s.m.i32(k));
        // The lanes of the run of `size` lanes at `base` that are here, from bit 0.
        let present = |l: &mut Self, base: V, size: u32| -> V {
            let upper = l.s.m.cmp(c, pred::IUGE, base, k32);
            let word = l.s.m.select(c, upper, bhi, blo);
            let at = l.s.m.bin(c, Bin::And, base, k31);
            let bits = l.s.m.bin(c, Bin::LShr, word, at);
            if size >= 32 {
                bits
            } else {
                let m = l.s.m.i32((1u32 << size) - 1);
                l.s.m.bin(c, Bin::And, bits, m)
            }
        };
        let mut sum = x;
        for step in 0..6u32 {
            let size = 1u32 << step;
            let (bit, run) = (self.s.m.i32(size), self.s.m.i32(!(size - 1)));
            let other = self.s.m.bin(c, Bin::Xor, lane, bit);
            let base = self.s.m.bin(c, Bin::And, other, run);
            let bits = present(self, base, size);
            // FirstbitLo (dx.op 32): the run's first lane that is here
            let first = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[bits]);
            let any = self.s.m.cmp(c, pred::NE, bits, zero);
            let first = self.s.m.select(c, any, first, zero);
            let from = self.s.m.bin(c, Bin::Add, base, first);
            let theirs = self.read_lane(sum, from);
            let theirs = self.s.m.select(c, any, theirs, zero);
            sum = self.add_halves(sum, theirs);
        }
        let (high, low, one) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(1));
        let lane0 = self.s.m.bin(c, Bin::And, blo, one);
        let lane0 = self.s.m.cmp(c, pred::NE, lane0, zero);
        let first = self.read_lane(x, zero);
        let first = self.s.m.select(c, lane0, first, zero);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        self.s.m.bin(c, Bin::Or, first, sum)
    }

    fn run(mut self) -> Result<Lowered, Stop> {
        let p = self.x.p;
        self.halves_only = self.places_read_as_halves();
        self.uint_places = self.places_with_typed_atomics();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`), unless proven bounded
        // within the stage's limit under `VICTORY_SHADER_BOUNDED_LOOPS=1`.
        let bounded = if super::shader_bounded_loops() {
            find_bounded_loops(p, self.x.st, &order, &self.rpo, self.stage_loop_limit())
        } else {
            HashSet::new()
        };
        let mut entry_header = false;
        for &b in &order {
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                if b == order[0] {
                    entry_header = true;
                }
                if !bounded.contains(&b) {
                    let blk = self.block[b].expect("reachable");
                    let phi = self.s.m.phi(blk, self.s.t.i32);
                    self.counters.insert(b, (phi, Vec::new()));
                }
            }
        }
        if slaktarn::limit_exits() {
            self.find_forced_exits(&order);
        }
        if entry_header && self.exchange_mode == ExchangeMode::PingPongPair {
            // Never place a ping-pong parity phi in the function entry block.
            self.exchange_mode = ExchangeMode::PairOnly;
        }
        self.cur = self.s.entry;
        // Title memory written by address has no rasterizer-ordered form.
        let by_address = |&&(site, a): &&(Site, Address)| {
            let name = self.x.p.blocks[site.0].insts[site.1].name();
            a.param == MEMORY && (name.contains("store") || name.contains("atomic"))
        };
        if self.s.ordered
            && let Some(&(site, _)) = self.x.res.scalar.iter().find(by_address)
        {
            let offset = self.x.p.blocks[site.0].insts[site.1].machine.offset;
            return Err(unsupported(
                offset,
                "a write by address in a pixel program ordered by primitive",
            ));
        }
        self.find_sections();
        self.inputs()?;
        if self.twin.is_some() {
            // (the upper lanes' inputs: their own thread ids)
            self.swap_lanes();
            let r = self.inputs();
            self.swap_lanes();
            r?;
        }
        // A compute program that reads its group id x may run spread across
        // z (`USER_DISPATCH_SPREAD`). Not a spilled one (the builder's
        // stages, near the root signature's 64 dwords), nor one whose first
        // block is a loop header (its counter sits in the entry block).
        if self.x.native.stage == HwStage::Cs
            && self.user_first() == 0
            && !entry_header
            && self.x.io.inputs.iter().any(|&(_, i)| i == Input::GroupId(0))
        {
            self.cs_spread_prologue();
            self.block[order[0]] = Some(self.cur);
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        } else if self.x.native.stage == HwStage::Cs
            && crate::spill::is_spilled(self.x.native)
            && super::thread_dimensions()
        {
            // The structure builder's stages: a DispatchX may name threads,
            // not groups (`USER_DISPATCH_THREADS`; fork pull request #646,
            // with `VICTORY_THREAD_DIMENSIONS=1`). They never take the
            // spread prologue above (`user_first`).
            self.dispatch_threads_prologue(&order);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            if self.exchange_mode == ExchangeMode::PingPongPair {
                self.exchange_parity = if b == order[0] {
                    Some(self.s.m.i32(0))
                } else if preds.len() == 1
                    && preds[0] != b
                    && let Some(prev) = self.exchange_parity_out[preds[0]]
                {
                    Some(prev)
                } else {
                    let phi = self.s.m.phi(self.cur, self.s.t.i32);
                    self.exchange_parity_phi[b] = Some(phi);
                    Some(phi)
                };
            }
            self.block_phis(b);
            if self.twin.is_some() {
                self.swap_lanes();
                self.block_phis(b);
                self.swap_lanes();
            }
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
            }
            self.lds_last = None;
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                if self.twin.is_some() {
                    self.paired_inst(b, i)?;
                } else {
                    self.inst(b, i)?;
                }
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        if self.twin.is_some() {
                            self.paired_section_inst(b, j, i);
                        } else {
                            self.section_inst(b, j, i);
                        }
                    }
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            if self.exchange_mode == ExchangeMode::PingPongPair {
                self.exchange_parity_out[b] = self.exchange_parity;
            }
            self.exit(b)?;
        }
        self.fill_phis()?;
        // (the paired form: the other lane's joins too; filling one lane's can ask for lane
        // masks joined in either lane, until neither has any left)
        while self.twin.is_some() {
            self.swap_lanes();
            let r = self.fill_phis();
            self.swap_lanes();
            r?;
            let left = self.twin.as_deref().is_some_and(|t| !t.pending_masks.is_empty());
            if self.pending_masks.is_empty() && !left {
                break;
            }
            self.fill_phis()?;
        }
        // A linked stage's signatures without what it leaves out; an input left out must not
        // have been read.
        if !self.drop_in.is_empty() || !self.drop_out.is_empty() {
            if self.s.inputs.iter().zip(&self.drop_in).any(|(e, &d)| d && e.usage != 0) {
                return Err(unsupported(0, "an input left out of a linked pipeline read"));
            }
            let keep = |els: &mut Vec<SigElement>, drop: &[bool]| {
                let mut d = drop.iter();
                els.retain(|_| !d.next().copied().unwrap_or(false));
            };
            keep(&mut self.s.inputs, &self.drop_in);
            keep(&mut self.s.outputs, &self.drop_out);
        }
        // (the reads have given the pixel inputs their modes)
        super::container::one_mode_per_register(&mut self.s.inputs, self.s.pixel);
        super::container::one_mode_per_register(&mut self.s.outputs, false);
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let half_views = std::mem::take(&mut self.half_views).into_iter().collect();
        let uint_views = self.uint_places.iter().copied().collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        #[cfg(test)]
        let nonuniform_handles = self.s.nonuniform_handles;
        #[cfg(test)]
        let wave_ops = self.s.flags & flags::WAVE_OPS != 0;
        #[cfg(test)]
        let early_depth = self.s.flags & flags::EARLY_DEPTH_STENCIL != 0;
        #[cfg(test)]
        let (dxil, census, all_priv_unnamed, inspect) = self.s.finish_with_census();
        #[cfg(not(test))]
        let dxil = self.s.finish();
        Ok(Lowered {
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            half_views,
            uint_views,
            #[cfg(test)]
            nonuniform_handles,
            #[cfg(test)]
            wave_ops,
            #[cfg(test)]
            early_depth,
            #[cfg(test)]
            census,
            #[cfg(test)]
            all_priv_unnamed,
            #[cfg(test)]
            inspect,
            dxil,
            user_data,
            samplers: self.samplers,
        })
    }

    /// The joins at the start of IR block `b`, filled once every block is lowered
    /// ([`Self::fill_phis`]).
    fn block_phis(&mut self, b: usize) {
        let p = self.x.p;
        for (i, phi) in p.blocks[b].phis.iter().enumerate() {
            let val = match phi.reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                Reg::Scc => {
                    let v = self.s.m.phi(self.cur, self.s.t.i1);
                    self.data_phis.push((v, b, i));
                    Val::Bit(v)
                }
                _ => {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.data_phis.push((v, b, i));
                    Val::I32(v)
                }
            };
            self.vals.insert(phi.value, val);
        }
    }

    fn exported_out(&self, b: usize) -> bool {
        self.exported[b] || self.has_done_export(b)
    }

    fn has_done_export(&self, b: usize) -> bool {
        (0..self.x.p.blocks[b].insts.len())
            .any(|i| self.exports.get(&(b, i)).is_some_and(|e| e.done))
    }

    /// Values of the program's input registers.
    fn inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        for &(reg, v) in &self.x.p.inputs {
            let val = match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue, // loaded on first use
                // Most programs only interpolate with them: loaded on first
                // use as a value (`get`).
                Reg::V(_) if matches!(io_inputs.get(&v), Some(Input::Barycentric { .. })) => {
                    continue;
                }
                Reg::S(n) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Above the SGPRs the hardware initializes, a register
                    // holds what the last wave left, so no program depends
                    // on it: a read the paths only seem to allow (a branch
                    // past the write, taken only with one past the read)
                    // reads zero, as VGPRs do.
                    None if n <= 105 && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) => {
                        Val::I32(self.s.m.i32(0))
                    }
                    // A scalar parked in a VGPR lane (`ir::unspill`), read where the
                    // paths only seem to allow it before any save: the lane of a VGPR
                    // nobody wrote, and VGPRs nobody set read as zero.
                    None if n >= crate::ir::PARKED => Val::I32(self.s.m.i32(0)),
                    None => Val::Missing("a hardware SGPR input"),
                },
                Reg::Scc => Val::Missing("SCC on entry"),
                Reg::V(_) => match io_inputs.get(&v) {
                    Some(&input) => self.input(input),
                    // Registers no one set read as zero (the validator
                    // refuses reads of undef).
                    None => Val::I32(self.s.m.i32(0)),
                },
            };
            self.vals.insert(v, val);
        }
        Ok(())
    }

    fn input(&mut self, input: Input) -> Val {
        let (kind, col) = match input {
            Input::VertexId => (1, 0),
            Input::InstanceId => (2, 0),
            Input::Position(c) => (3, c),
            Input::Attribute { row, channel } => {
                return match self.find_input(row, channel) {
                    Some((id, col)) => self.load_input(id, col),
                    None => Val::Missing("a vertex input the signature lacks"),
                };
            }
            Input::Barycentric { kind, index } => return self.barycentric(kind, index),
            Input::PrimitiveId => return Val::Missing("the primitive id"),
            // The console code tests it against 0 (`v_cmp_ne_u32`), as the
            // host's value can be.
            Input::FrontFace => (13, 0),
            Input::ThreadIdInGroup(c) => return self.thread_id(c),
            Input::GroupId(c) => return self.compute_id("groupId.i32", 94, c),
            // Bits 0-5 the group's console waves, 6-11 this wave's index
            // among them (as Mesa reads `tg_size`).
            Input::GroupInfo => {
                let StageIo::Cs(cs) = self.x.native.io else {
                    return Val::Missing("the thread-group info SGPR");
                };
                let wave: u32 = if self.x.native.wave64 { 64 } else { 32 };
                let threads = cs.threads.iter().product::<u32>();
                let (e, i32t) = (self.s.entry, self.s.t.i32);
                // The console thread `thread_id` relabels, so the wave index
                // agrees with the thread ids (Slaktarn700/SlaktarnVI).
                let flat = if self.console_lanes && (self.halves.is_some() || self.twin.is_some() || self.ticket.is_some()) {
                    self.s.flags |= flags::WAVE_OPS;
                    self.console_thread()
                } else {
                    self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[])
                };
                let w = self.s.m.i32(wave.trailing_zeros());
                let index = self.s.m.bin(e, Bin::LShr, flat, w);
                let six = self.s.m.i32(6);
                let index = self.s.m.bin(e, Bin::Shl, index, six);
                let count = self.s.m.i32(threads.div_ceil(wave) & 0x3f);
                return Val::I32(self.s.m.bin(e, Bin::Or, index, count));
            }
            Input::MeshGroup => {
                let Val::I32(g) = self.compute_id("groupId.i32", 94, 0) else {
                    unreachable!()
                };
                let n = self.s.m.i32(self.x.mesh_stride);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Mul, g, n));
            }
            Input::MergedWaveInfo => {
                // shortcut: only the wave index (bits 24-27) is set; the
                // console's other bits (lane counts) are read by no program.
                let f = self.mesh_thread();
                let shift = self.s.m.i32(self.wave().trailing_zeros());
                let w = self.s.m.bin(self.s.entry, Bin::LShr, f, shift);
                let k24 = self.s.m.i32(24);
                return Val::I32(self.s.m.bin(self.s.entry, Bin::Shl, w, k24));
            }
            _ => return Val::Missing("a pixel system input"),
        };
        let free = self
            .s
            .inputs
            .iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0);
        let id = match self.s.inputs.iter().position(|e| e.kind == kind) {
            Some(id) => {
                if kind != 3 {
                    self.s.inputs[id].row.get_or_insert(free);
                }
                id
            }
            None if kind >= 3 => return Val::Missing("a pixel system input the signature lacks"),
            None => {
                // The console signature leaves out vertex and instance ids; PC
                // gives them a row after the others.
                let row = self
                    .s
                    .inputs
                    .iter()
                    .filter_map(|e| e.row)
                    .map(|r| r + 1)
                    .max()
                    .unwrap_or(0);
                self.s.inputs.push(SigElement {
                    name: ["", "SV_VertexID", "SV_InstanceID"][kind as usize].into(),
                    index: 0,
                    kind,
                    comp: 5,
                    interp: 0,
                    row: Some(row),
                    col: 0,
                    cols: 1,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        self.load_input(id, col)
    }

    /// A dispatch the host spread across z (`USER_DISPATCH_SPREAD`): the
    /// group id as the title asked it, `(x + z * row, y, 0)`, for every input
    /// that reads it, and the groups past the asked count leave before the
    /// body (whole groups: no barrier is split). `row` 0: as dispatched.
    /// The entry block ends here; the first block's code goes to the next.
    /// (After upstream VIctory pull request #2312; updates both halves when
    /// lowered in paired wave64-on-wave32 mode.)
    fn cs_spread_prologue(&mut self) {
        use super::shader::USER_DISPATCH_SPREAD;
        let row = self.host_word(RootType::Other(USER_DISPATCH_SPREAD), 0, 0);
        let asked = self.host_word(RootType::Other(USER_DISPATCH_SPREAD), 0, 1);
        let Val::I32(gx) = self.compute_id("groupId.i32", 94, 0) else {
            unreachable!()
        };
        let Val::I32(gz) = self.compute_id("groupId.i32", 94, 2) else {
            unreachable!()
        };
        let e = self.s.entry;
        let zero = self.s.m.i32(0);
        let unspread = self.s.m.cmp(e, pred::EQ, row, zero);
        let mul = self.s.m.bin(e, Bin::Mul, gz, row);
        let spread_x = self.s.m.bin(e, Bin::Add, gx, mul);
        let eff_x = self.s.m.select(e, unspread, gx, spread_x);
        let eff_z = self.s.m.select(e, unspread, gz, zero);
        let in_x = self.s.m.cmp(e, pred::IULT, eff_x, asked);
        let keep = self.s.m.bin(e, Bin::Or, unspread, in_x);
        let group_inputs: Vec<(Value, u8)> = self
            .x
            .io
            .inputs
            .iter()
            .filter_map(|&(v, inp)| match inp {
                Input::GroupId(0) => Some((v, 0)),
                Input::GroupId(2) => Some((v, 2)),
                _ => None,
            })
            .collect();
        for (v, axis) in group_inputs {
            let eff = if axis == 0 { eff_x } else { eff_z };
            self.put_lanes(v, Val::I32(eff), Val::I32(eff));
        }
        let body = self.s.m.new_block();
        let ret = self.s.m.new_block();
        self.s.m.terminate(ret, Term::Ret);
        self.s.m.terminate(e, Term::CondBr(keep, body, ret));
        self.cur = body;
    }

    /// A component of a compute thread or group id, read in the entry block.
    fn compute_id(&mut self, name: &str, opcode: u32, c: u8) -> Val {
        let (entry, c) = (self.s.entry, self.s.m.i32(u32::from(c)));
        Val::I32(
            self.s
                .op(entry, name, Attr::ReadNone, self.s.t.i32, opcode, &[c]),
        )
    }

    fn find_input(&self, row: u8, channel: u8) -> Option<(usize, u8)> {
        self.s.inputs.iter().enumerate().find_map(|(id, e)| {
            let r = e.row?;
            // `then`, not `then_some`: the channel is only past `col` when
            // the condition holds.
            (r == u32::from(row) && channel >= e.col && channel < e.col + e.cols)
                .then(|| (id, channel - e.col))
        })
    }

    fn load_input(&mut self, id: usize, col: u8) -> Val {
        if self.s.inputs[id].half {
            // shortcut: 16-bit vertex inputs (the fetch routine's) are not
            // unpacked; pixel inputs are (`interp`).
            return Val::Missing("a 16-bit input");
        }
        self.load_any_input(id, col)
    }

    /// An input element's channel as declared (16-bit ones as 32-bit floats).
    fn load_any_input(&mut self, id: usize, col: u8) -> Val {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let (int, bit) = (e.comp != 9, e.comp == 1);
        let ty = if bit {
            self.s.t.i1
        } else if int {
            self.s.t.i32
        } else {
            self.s.t.f32
        };
        let suffix = if bit {
            ".i1"
        } else if int {
            ".i32"
        } else {
            ".f32"
        };
        let entry = self.s.entry;
        let sig = self.sig_id(true, id);
        let args = [
            self.s.m.i32(sig),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.undef(self.s.t.i32),
        ];
        let v = self.s.op(
            entry,
            &format!("loadInput{suffix}"),
            Attr::ReadNone,
            ty,
            4,
            &args,
        );
        if bit {
            let z = self.s.m.cast(entry, Cast::ZExt, v, self.s.t.i32);
            Val::I32(z)
        } else if int {
            Val::I32(v)
        } else {
            Val::I32(self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.i32))
        }
    }

    /// The DXIL form of an IR value.
    fn get(&mut self, v: Value) -> Result<Val, Why> {
        if self.phi_at.contains_key(&v) {
            self.read_phis.insert(v);
        }
        let is_mask = self.x.st.masks.contains_key(&v) || self.x.st.highs.contains_key(&v);
        match self.vals.get(&v) {
            Some(&Val::Missing(_)) | None if self.mask_ok && is_mask => {
                return self.mask_dword(v).map(Val::I32);
            }
            Some(&Val::Missing(w)) => return Err(w),
            Some(&val) => return Ok(val),
            None => {}
        }
        if let Some(&(param, dword)) = self.params.get(&v) {
            let val = self.user(param, dword);
            self.vals.insert(v, val);
            return Ok(val);
        }
        if let Some(loaded) = self.lazy_barycentric(v) {
            loaded?;
            return Ok(self.vals[&v]);
        }
        Err("a value defined after its use")
    }

    /// Loads `v` if it is a barycentric input VGPR not loaded yet (see
    /// `inputs`): `None` if it is not one.
    fn lazy_barycentric(&mut self, v: Value) -> Option<Result<(), Why>> {
        let (kind, index) = self.x.io.inputs.iter().find_map(|&(w, i)| match i {
            Input::Barycentric { kind, index } if w == v => Some((kind, index)),
            _ => None,
        })?;
        let val = self.barycentric(kind, index);
        self.vals.insert(v, val);
        Some(match val {
            Val::Missing(w) => Err(w),
            _ => Ok(()),
        })
    }

    /// Barycentric `index` (0 i, 1 j) of `kind` as a value: a channel of
    /// `SV_Barycentrics` declared with the same interpolation mode.
    ///
    /// GFX10 interpolates P0 + i (P1 - P0) + j (P2 - P0), so i and j are
    /// the weights of vertices 1 and 2. The host's weights (x, y, z) are
    /// those of vertices 0, 1 and 2, vertex 0 being the provoking vertex,
    /// which is the console's P0 (`v_interp_mov` P0 is lowered to a flat
    /// input): i is y and j is z.
    /// shortcut: triangles only; on lines and points the console's i and j
    /// are not checked against the host's weights.
    fn barycentric(&mut self, kind: Barycentric, index: u8) -> Val {
        let Some(mode) = interp_mode(kind) else {
            return Val::Missing("pull-model barycentrics");
        };
        if index > 1 {
            return Val::Missing("pull-model barycentrics");
        }
        // One element per interpolation mode (the console's own, if its
        // signature declares one): DXIL allows two.
        let bary = |e: &SigElement| e.kind == 28;
        let id = match self
            .s
            .inputs
            .iter()
            .position(|e| bary(e) && (e.interp == mode || e.usage == 0))
        {
            Some(id) => id,
            None => {
                let index = self.s.inputs.iter().filter(|e| bary(e)).count() as u32;
                if index >= 2 {
                    return Val::Missing("barycentrics of a third interpolation mode");
                }
                // A system value the validator wants unpacked (packing
                // location -1), like other non-packed system values.
                self.s.inputs.push(SigElement {
                    name: "SV_Barycentrics".into(),
                    index,
                    kind: 28,
                    comp: 9,
                    interp: mode,
                    row: None,
                    col: 0,
                    cols: 3,
                    usage: 0,
                    half: false,
                });
                self.s.inputs.len() - 1
            }
        };
        let e = &mut self.s.inputs[id];
        if e.col != 0 || e.cols < 3 {
            return Val::Missing("a console barycentrics element without i and j");
        }
        e.row = None;
        e.interp = mode;
        self.s.flags |= flags::BARYCENTRICS;
        self.load_any_input(id, index + 1)
    }

    fn i32_of(&mut self, v: Value) -> Result<V, Why> {
        match self.get(v)? {
            Val::I32(x) => Ok(x),
            Val::Bit(x) => Ok(self.s.m.cast(self.cur, Cast::ZExt, x, self.s.t.i32)),
            Val::Missing(w) => Err(w),
        }
    }

    /// A user-data dword: a root parameter's value.
    fn user(&mut self, param: usize, dword: u32) -> Val {
        let rp = self.x.native.layout[param];
        match rp.root {
            RootType::ResourceHeap | RootType::SamplerHeap => return Val::I32(self.s.m.i32(0)),
            RootType::Constants | RootType::Table => {}
            _ => return Val::Missing("a root descriptor"),
        }
        let index = u32::from(rp.user_data) + dword - self.user_first();
        self.user_reads.insert(
            index,
            UserData {
                index,
                slot: rp.slot,
                root: rp.root,
                dword,
            },
        );
        Val::I32(self.user_at(index))
    }

    /// The user-data index that is dword 0 of the host's user data: 0, or
    /// 16 for a program with a spilled user-data table, whose parameters
    /// all sit at 16 and above. (The host's root signature has 64 dwords:
    /// a builder stage with constants up to index 45, eight root views,
    /// their biases and the memory directory would not fit with 16 dwords
    /// nothing reads in front.)
    fn user_first(&self) -> u32 {
        if crate::spill::is_spilled(self.x.native) {
            16
        } else {
            0
        }
    }

    /// A user-data dword no register of the console's holds: one the host
    /// computes when it binds (`root` says what, an `Other` code of
    /// `shader.rs`), placed after the layout's own dwords.
    fn host_word(&mut self, root: RootType, slot: u8, dword: u32) -> V {
        let known = self
            .user_reads
            .values()
            .find(|u| u.root == root && u.slot == slot && u.dword == dword)
            .map(|u| u.index);
        let index = match known {
            Some(index) => index,
            None => {
                let first = self.user_first();
                let layout = &self.x.native.layout;
                let mut index = layout
                    .iter()
                    .map(|e| u32::from(e.user_data) + e.sgprs)
                    .max()
                    .unwrap_or(0)
                    .saturating_sub(first);
                while self.user_reads.contains_key(&index) {
                    index += 1;
                }
                self.user_reads.insert(
                    index,
                    UserData {
                        index,
                        slot,
                        root,
                        dword,
                    },
                );
                index
            }
        };
        self.user_at(index)
    }

    /// User-data dword `index`, loaded in the entry block.
    fn user_at(&mut self, index: u32) -> V {
        self.s.user_data = self.s.user_data.max(index + 1);
        let h = match self.user_data {
            Some(h) => h,
            None => {
                let h = self.s.user_data_handle();
                self.user_data = Some(h);
                h
            }
        };
        let entry = self.s.entry;
        let row = self.s.m.i32(index / 4);
        let r = self.s.op(
            entry,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, row],
        );
        self.s.m.extract(entry, r, index % 4)
    }

    /// Whether some instruction computes with `v` (scalar or vector
    /// arithmetic), rather than only naming it in a descriptor operand,
    /// moving it (at most `depth` moves are followed) or comparing it: a
    /// waterfall loop keeps a descriptor's dwords per lane, reads the first
    /// lane's back and compares the lanes' with them.
    fn computed_with(&self, v: Value, depth: u32) -> bool {
        self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            if !i.reads.iter().any(|r| r.1 == v) {
                return false;
            }
            let name = i.name();
            let moves = matches!(
                name,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "v_mov_b32"
                    | "v_readfirstlane_b32"
                    | "v_readlane_b32"
                    | "v_writelane_b32"
                    | "v_cndmask_b32"
            );
            match &i.fields {
                Fields::Sop { .. } | Fields::Valu(_) if moves => {
                    depth > 0 && i.writes.iter().any(|w| self.computed_with(w.1, depth - 1))
                }
                Fields::Sop { .. } | Fields::Valu(_) => {
                    !(name.starts_with("v_cmp") || name.starts_with("s_cmp"))
                }
                _ => false,
            }
        })
    }

    /// The title address (low dword, bits from 32 up) of the buffer view
    /// whose descriptor the scalar load at `site` reads from the start of
    /// a table entry, as the host tells it when it binds (`shader.rs`
    /// `USER_VIEW_ADDRESS`); none for anything else. (The console's
    /// descriptor holds more in the second dword, the stride from bit 16
    /// up; code that takes the address masks those away.)
    fn view_address(&mut self, site: Site) -> Option<(V, V)> {
        use super::shader::USER_VIEW_ADDRESS;
        let a = self.scalar.get(&site).copied()?;
        let rp = *self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return None;
        }
        let dword = a.offset / 4;
        let used = self
            .x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)?;
        if used.dwords != 4 || !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_VIEW_ADDRESS), rp.slot, dword);
        let hi = self.host_word(RootType::Other(USER_VIEW_ADDRESS + 1), rp.slot, dword);
        Some((lo, hi))
    }

    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    /// Title memory at the 40-bit address `lo`, `hi` (`shader.rs`
    /// `SLOT_MEMORY`): the handle of the raw view of the host copy holding
    /// it and the byte in that view. A page without a copy reads zeros
    /// (and drops writes) through the null view at the first slot, and its
    /// number is left for the host, for lanes that run (`guard`).
    ///
    /// `store`: the access writes (a store or an atomic): with
    /// `VICTORY_MEMORY_NAMED=1` ([`super::memory_notes`]) the page's flag in
    /// the written-page area after the fault notes is set to 1 (lanes that
    /// do not run set the sink, dword 0), so the host copies back only the
    /// pages shaders wrote (`victory_gpu::memory`; runs 371-374 compared
    /// whole copies and froze the title's main loop).
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>, store: bool) -> (V, V) {
        use super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
        // The builder's threads read what others of the dispatch wrote (a
        // refit climbs from children to parents): globally coherent, with
        // `VICTORY_BVH_ROOT_ADDRESS=1` (victory-nv-lite 2c4b6f5d).
        let coherent = if super::root_addresses() && crate::spill::is_spilled(self.x.native) { 0x4000 } else { 0 };
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8) = (k(self, 16), k(self, 0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        // Inside the directory whatever the address (lanes that do not run
        // compute one too); its last entry is never filled.
        let last = k(self, MEMORY_PAGES - 1);
        let page = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let k3 = k(self, 3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), k(self, 4));
        let entry = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[directory, at, iu, both, align],
        );
        let (copy, start) = (self.s.m.extract(c, entry, 0), self.s.m.extract(c, entry, 1));
        let (copy, start) = (self.as_int(copy), self.as_int(start));
        // A page without a copy: its number, at a place by the number, or
        // at the sink for lanes that do not run and pages that have one.
        let zero = k(self, 0);
        let mut missing = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            missing = self.s.m.bin(c, Bin::And, missing, g);
        }
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        let void = self.s.t.void;
        let mask = self.s.m.i8(1);
        self.page_there = Some(self.s.m.cmp(c, pred::NE, copy, zero));
        if store && super::memory_notes() {
            let (one, k2) = (k(self, 1), k(self, 2));
            let first = k(self, MEMORY_FAULTS);
            let flag = self.s.m.bin(c, Bin::Add, page, first);
            let flag = self.s.m.bin(c, Bin::Shl, flag, k2);
            let flag = match guard {
                Some(g) => self.s.m.select(c, g, flag, zero),
                None => flag,
            };
            self.s.op(
                c,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[faults, flag, iu, one, iu, iu, iu, mask, align],
            );
        }
        if super::shader_cond_faults() {
            // Compute the resident handle & byte offset in `c` before splitting
            // so CSE can share them across accesses, then run the modulo and
            // PCIe `SLOT_FAULTS` store only on the cold page-miss branch
            // (`victory-gpu/src/memory.rs::take_faults` ignores dword 0).
            let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
            let slot = self.s.m.bin(c, Bin::Add, base, copy);
            let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000 | coherent, 0));
            let k64k = k(self, 0xFFFF);
            let within = self.s.m.bin(c, Bin::And, lo, k64k);
            let byte = self.s.m.bin(c, Bin::Add, start, within);
            let at = self.begin_guarded(Some(missing));
            let b = self.cur;
            let places = k(self, MEMORY_FAULTS - 1);
            let place = self.s.m.bin(b, Bin::URem, page, places);
            let one = k(self, 1);
            let place = self.s.m.bin(b, Bin::Add, place, one);
            let k2 = k(self, 2);
            let place = self.s.m.bin(b, Bin::Shl, place, k2);
            self.s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                void,
                140,
                &[faults, place, iu, page, iu, iu, iu, mask, align],
            );
            self.end_guarded(at, &[]);
            return (h, byte);
        }
        let places = k(self, MEMORY_FAULTS - 1);
        let place = self.s.m.bin(c, Bin::URem, page, places);
        let one = k(self, 1);
        let place = self.s.m.bin(c, Bin::Add, place, one);
        let k2 = k(self, 2);
        let place = self.s.m.bin(c, Bin::Shl, place, k2);
        let place = self.s.m.select(c, missing, place, zero);
        self.s.op(
            c,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, place, iu, page, iu, iu, iu, mask, align],
        );
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, copy);
        let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000 | coherent, 0));
        let k64k = k(self, 0xFFFF);
        let within = self.s.m.bin(c, Bin::And, lo, k64k);
        let byte = self.s.m.bin(c, Bin::Add, start, within);
        (h, byte)
    }

    /// The title address in the root view `src` is built around, in a program
    /// with a spilled user-data table (`shader.rs` `USER_ROOT_ADDRESS`), with
    /// `VICTORY_BVH_ROOT_ADDRESS=1` (victory-nv-lite 2c4b6f5d).
    fn root_address(&mut self, src: &Source) -> Option<(V, V)> {
        use super::shader::USER_ROOT_ADDRESS;
        if !super::root_addresses() {
            return None;
        }
        let Source::Built { address, .. } = src else {
            return None;
        };
        let rp = *self.x.native.layout.get(address.param)?;
        if rp.root != RootType::Descriptor || !crate::spill::is_spilled(self.x.native) {
            return None;
        }
        let used = self.x.native.used.iter().find(|u| u.user_data == rp.user_data)?;
        if !matches!(used.kind, ResourceType::Srv | ResourceType::Uav) {
            return None;
        }
        let lo = self.host_word(RootType::Other(USER_ROOT_ADDRESS), rp.slot, 0);
        let hi = self.host_word(RootType::Other(USER_ROOT_ADDRESS + 1), rp.slot, 0);
        Some((lo, hi))
    }

    /// For an access through such a root view: the raw view of the host copy
    /// and the byte in it of the view's byte `off` (signed: an offset below
    /// the address stays below it). [`Lower::handle`] gives the same view for
    /// the rest of the instruction. None for any other source. May go on in
    /// another block.
    /// shortcut: an access of several dwords is taken not to cross the end
    /// of a host copy (the builder's records lie on their size).
    /// `store`: the access writes (its page's written flag, [`Lower::memory`]).
    fn root_memory(&mut self, src: &Source, off: V, guard: Option<V>, store: bool) -> Option<(V, V)> {
        let (lo, hi) = self.root_address(src)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        let sum = self.s.m.bin(c, Bin::Add, lo, off);
        let wrapped = self.s.m.cmp(c, pred::IULT, sum, lo);
        let carry = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let k31 = self.s.m.i32(31);
        let sign = self.s.m.bin(c, Bin::AShr, off, k31);
        let hi = self.s.m.bin(c, Bin::Add, hi, carry);
        let mut hi = self.s.m.bin(c, Bin::Add, hi, sign);
        let mut sum = sum;
        if super::builder_bounds() {
            // No structure is near 64 MiB (the greatest seen has 14). One
            // whose memory was written over says it has gigabytes, and the
            // builder's copy of it went through all other structures' memory
            // after it and, past 2 GiB, before it. Nothing is there instead
            // (victory-nv-lite 0fcac3ca).
            let (below, all, zero) = (self.s.m.i32(16 << 20), self.s.m.i32(80 << 20), self.s.m.i32(0));
            let at = self.s.m.bin(c, Bin::Add, off, below);
            let near = self.s.m.cmp(c, pred::IULT, at, all);
            sum = self.s.m.select(c, near, sum, zero);
            hi = self.s.m.select(c, near, hi, zero);
        }
        let (h, byte) = self.memory(sum, hi, guard, store);
        self.root_copy = Some(h);
        Some((h, byte))
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + u16::from(k))).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.effect_guard(b, i)?;
        let (i32t, res, void) = (self.s.t.i32, self.s.t.res_ret, self.s.t.void);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count = |rest: &str| match rest {
            "dword" => Ok(1u8),
            "dwordx2" => Ok(2),
            "dwordx3" => Ok(3),
            "dwordx4" => Ok(4),
            _ => Err(name),
        };
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            let (h, byte) = self.memory(lo, hi, guard, false);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::V(reg + u16::from(k)), x, guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            let (h, byte) = self.memory(lo, hi, guard, true);
            let mut args = vec![h, byte, iu];
            args.extend(&vals);
            args.resize(3 + 4, iu);
            args.push(self.s.m.i8((1u8 << n) - 1));
            args.push(align);
            let at = self.begin_guarded(guard);
            self.s
                .op(self.cur, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let (h, byte) = self.memory(lo, hi, guard, true);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let mask = self.s.m.i8(1);
                let first = self.s.op(
                    head,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res,
                    139,
                    &[h, byte, iu, mask, align],
                );
                let first = self.s.m.extract(head, first, 0);
                let first = self.as_int(first);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted = self
                    .s
                    .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u8,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar memory access by address"),
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            // An offset register counts up from the address.
            let so = self.operand(inst, &soffset)?;
            let sum = self.s.m.bin(c, Bin::Add, lo, so);
            let carry = self.s.m.cmp(c, pred::IULT, sum, lo);
            let carry = self.s.m.cast(c, Cast::ZExt, carry, i32t);
            hi = self.s.m.bin(c, Bin::Add, hi, carry);
            lo = sum;
        }
        let (iu, align) = (self.s.m.undef(i32t), self.s.m.i32(4));
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let (lo, hi) = self.address_plus(lo, hi, offset + 4 * i32::from(first));
            let (h, byte) = self.memory(lo, hi, None, false);
            let c = self.cur;
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[h, byte, iu, mask, align],
            );
            for k in 0..n {
                let x = self.s.m.extract(c, r, u32::from(k));
                let x = self.as_int(x);
                self.write(inst, Reg::S(code + first + k), x, None);
            }
        }
        Ok(())
    }

    /// A dword of a lane mask as a number: the ballot of the lanes' bits,
    /// taken in the block that writes the mask (see [`MaskData`]).
    fn mask_dword(&mut self, v: Value) -> Result<V, Why> {
        let (lo, high) = match self.x.st.highs.get(&v) {
            Some(&lo) => (lo, true),
            None => (v, false),
        };
        let &m = self.x.st.masks.get(&lo).ok_or(LANE_MASK)?;
        // A mask that holds lanes outside EXEC where it is written (the complement of one,
        // say) is the ballot of the lanes that are there: all of them, where two exchanging
        // host waves know every lane runs that block, and in the paired form, whose host wave
        // runs every block with all its lanes.
        let made = self.def_block.get(&lo).copied();
        let whole = self.twin.is_some()
            || self.exchange.is_some() && !self.local && made.is_none_or(|b| self.all_lanes(b))
            || self
                .every_lane
                .as_ref()
                .is_some_and(|all| made.is_none_or(|b| all.get(b).copied().unwrap_or(false)));
        if !self.x.st.active.contains(&lo) && !whole {
            if self.exchange.is_some() && !self.local {
                need(made.unwrap_or(0));
            }
            return Err(MASK_ELSEWHERE);
        }
        let (x, y) = match self.ballots.get(&lo) {
            Some(&xy) => xy,
            None => {
                let at = match self.def_block.get(&lo) {
                    // Program inputs (EXEC on entry).
                    None => self.body_entry,
                    Some(&b) if b == self.cur_ir => self.cur,
                    Some(&b) => self.tail[b].ok_or("a lane mask written after its use")?,
                };
                if !self.balloting.insert(lo) {
                    return Err("a lane mask whose lanes depend on its own value");
                }
                // (the paired form: the upper lanes' bits too, lanes 32-63)
                let bits = if self.twin.is_some() {
                    self.both(|l| l.boolean(m, at)).map(|[a, b]| (a, Some(b)))
                } else {
                    self.boolean(m, at).map(|a| (a, None))
                };
                self.balloting.remove(&lo);
                let (mut bit, upper) = bits?;
                if let Some(active) = self.partial_active
                    && self.x.st.active.contains(&lo)
                {
                    bit = self.s.m.bin(at, Bin::And, bit, active);
                }
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let r = self
                    .s
                    .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                self.s.flags |= flags::WAVE_OPS;
                let mut xy = (self.s.m.extract(at, r, 0), self.s.m.extract(at, r, 1));
                if let Some(upper) = upper {
                    let r = self.s.op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[upper]);
                    xy.1 = self.s.m.extract(at, r, 0);
                } else if self.exchange.is_some() {
                    // a host wave's ballot is its half's 32 bits: the halves exchange them
                    let b = self.def_block.get(&lo).copied();
                    if self.local {
                        if !self.local_ok && !self.local_any {
                            return Err("a lane mask read as data in a half-wave");
                        }
                    } else if !self.exchange.as_ref().is_some_and(|e| e.1) && !b.is_none_or(|b| self.all_lanes(b)) {
                        // (a group of 32 or fewer has no other half to exchange with)
                        need(b.unwrap_or(0));
                        return Err("a lane mask exchanged where not every lane runs");
                    }
                    xy = self.exchange_halves(at, xy.0);
                }
                self.ballots.insert(lo, xy);
                xy
            }
        };
        Ok(if high { y } else { x })
    }

    // ---- operands ----

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Scalar { code: NULL, .. } => Ok(self.s.m.i32(0)),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread operand")?;
                self.i32_of(v)
            }
            Operand::Const(c) => crate::resource::inline(c)
                .map(|x| self.s.m.i32(x))
                .ok_or("a special operand (vccz, execz, scc, lds_direct)"),
            Operand::Literal(x) => Ok(self.s.m.i32(x)),
            Operand::Attr { .. } => Err("an attribute operand"),
        }
    }

    /// An operand read as f16 data: GFX10 puts an inline f16 constant in
    /// the low half of the operand (upstream PR #637, checked there against
    /// the instruction encodings; the half-and-half reading taken from PR
    /// #458 gave the high half the constant too).
    fn f16_operand(&mut self, inst: &Inst, op: &Operand) -> Result<V, Why> {
        match *op {
            Operand::Const(c @ 240..=248) => Ok(self.s.m.i32(inline_f16(c))),
            _ => self.operand(inst, op),
        }
    }

    fn as_float(&mut self, x: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, x, self.s.t.f32)
    }

    fn as_int(&mut self, f: V) -> V {
        self.s.m.cast(self.cur, Cast::Bitcast, f, self.s.t.i32)
    }

    /// The SDWA operand selection of source `k`: a byte or word of the
    /// dword, zero- or sign-extended (none: the whole dword).
    fn sdwa_src(inst: &Inst, k: usize) -> Option<(u8, bool)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        let sel = *s.src_sel.get(k)?;
        let sext = s.sext >> k & 1 != 0;
        (sel < 6).then_some((sel, sext))
    }

    /// Bits `sel` (0-3 a byte, 4-5 a word) of `x`, extended.
    fn select_bits(&mut self, x: V, sel: u8, sext: bool) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8, 8 * sel)
        } else {
            (16, 16 * (sel - 4))
        };
        let left = self.s.m.i32(u32::from(32 - width - at));
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - u32::from(width));
        let op = if sext { Bin::AShr } else { Bin::LShr };
        self.s.m.bin(c, op, t, right)
    }

    /// A float source with its abs/neg modifiers.
    fn fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let selected = Self::sdwa_src(inst, k);
        let mut f = match op {
            _ if selected.is_some() => {
                let (sel, sext) = selected.expect("checked");
                let x = self.operand(inst, &op)?;
                let x = self.select_bits(x, sel, sext);
                self.as_float(x)
            }
            _ if k == 0 && self.src0.is_some() => {
                let x = self.src0.expect("checked");
                self.as_float(x)
            }
            Operand::Vector { .. } | Operand::Scalar { .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = match op {
                    Operand::Vector { reg, .. } => Reg::V(reg),
                    Operand::Scalar { code, .. } => Reg::S(code),
                    _ => unreachable!(),
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                match self.floats.get(&val) {
                    Some(&f) => f,
                    None => {
                        let x = self.i32_of(val)?;
                        self.as_float(x)
                    }
                }
            }
            _ => {
                let x = self.operand(inst, &op)?;
                self.as_float(x)
            }
        };
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    fn src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
            return Err("integer operand modifiers");
        }
        match self.src0 {
            Some(x) if k == 0 => Ok(x),
            _ => {
                let x = self.operand(inst, &op)?;
                Ok(match Self::sdwa_src(inst, k) {
                    Some((sel, sext)) => self.select_bits(x, sel, sext),
                    None => x,
                })
            }
        }
    }

    /// `log2(x)` with an error relative to the result next to 1 ([`super::precise_log`]): for
    /// x in (0.75, 1.5), s = (x - 1) / (x + 1) (|s| < 0.2) and 2 atanh(s) / ln 2 =
    /// (2 / ln 2) s (1 + s²/3 + s⁴/5 + ... + s¹⁰/11), whose next term is below 2⁻²⁸ of the
    /// sum; elsewhere the host's `log2` (dx.op 23), whose error is then relative too.
    fn log2_near_one(&mut self, x: V) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: f64| l.s.m.f32((v as f32).to_bits());
        let one = k(self, 1.0);
        let d = self.s.m.bin(c, Bin::Sub, x, one);
        let two = k(self, 2.0);
        let sum = self.s.m.bin(c, Bin::Add, d, two);
        let s = self.s.m.bin(c, Bin::SDiv, d, sum);
        let q = self.s.m.bin(c, Bin::Mul, s, s);
        // Horner over q: 1/11, 1/9, 1/7, 1/5, 1/3, 1
        let mut poly = k(self, 1.0 / 11.0);
        for coef in [1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0] {
            let t = self.s.m.bin(c, Bin::Mul, poly, q);
            let a = k(self, coef);
            poly = self.s.m.bin(c, Bin::Add, t, a);
        }
        let scale = k(self, 2.0 / std::f64::consts::LN_2);
        let s2 = self.s.m.bin(c, Bin::Mul, s, scale);
        let near = self.s.m.bin(c, Bin::Mul, s2, poly);
        let far = self.unary(23, x);
        let (lo, hi) = (k(self, 0.75), k(self, 1.5));
        let above = self.s.m.cmp(c, pred::OGT, x, lo);
        let below = self.s.m.cmp(c, pred::OLT, x, hi);
        let inside = self.s.m.bin(c, Bin::And, above, below);
        self.s.m.select(c, inside, near, far)
    }

    fn unary(&mut self, op: u32, f: V) -> V {
        self.s.op(
            self.cur,
            "unary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[f],
        )
    }

    fn binary(&mut self, op: u32, a: V, b: V) -> V {
        self.s.op(
            self.cur,
            "binary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            op,
            &[a, b],
        )
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but -0 orders below +0 (RDNA2 ISA §12.7 `V_MAX_F32`/`V_MIN_F32`),
    /// where the compare and select DXIL specifies gives either zero.
    /// Under `VICTORY_SHADER_IDIOM=1` with `MODE.IEEE == 0`, DXIL `FMax`/`FMin`
    /// already match RDNA2's non-NaN preference; only signed-zero tie-breaking differs.
    fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        if self.idiom && !self.ieee_mode {
            return r;
        }
        let c = self.cur;
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i32(0x7FFF_FFFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros, +0 unless both are -0 (max), -0 unless neither (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.as_float(sign);
        self.s.m.select(c, zeros, signed, r)
    }

    fn fmad(&mut self, a: V, b: V, c: V) -> V {
        self.s.op(
            self.cur,
            "tertiary.f32",
            Attr::ReadNone,
            self.s.t.f32,
            46,
            &[a, b, c],
        )
    }

    /// `f` as an f16 in the low bits, rounded toward zero: the nearest-even
    /// conversion, one step back toward zero where it rounded away (which
    /// also turns an overflow to infinity into the largest finite half).
    fn f16_toward_zero(&mut self, f: V) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let h = self
            .s
            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f]);
        let back = self
            .s
            .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h]);
        let (fa, ba) = (self.unary(6, f), self.unary(6, back));
        // Ordered: never for NaN.
        let away = self.s.m.cmp(c, pred::OGT, ba, fa);
        let one = self.s.m.i32(1);
        let stepped = self.s.m.bin(c, Bin::Sub, h, one);
        self.s.m.select(c, away, stepped, h)
    }

    /// `f` as an f16 in the low bits, rounded to nearest, ties to even, as the console's
    /// 16-bit float operations round, whatever the host's own conversion does: D3D lets
    /// `f32tof16` round toward zero, and the NVIDIA driver's does (measured on an RTX 4070:
    /// `wave64_tests`). The conversion toward zero, or the next half away from zero where
    /// that one is nearer, or as near and the first one odd. Past the largest half the next
    /// one counts as 2^16, the bound IEEE rounds by, so 65520 and up become infinity.
    /// (`f` is an f32 result of two halves here; rounding it again to 16 bits gives the
    /// rounding of the exact result, 24 bits being more than twice 11 and two.)
    fn f16_nearest(&mut self, f: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let lo = self.f16_toward_zero(f);
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let hi = self.s.m.bin(c, Bin::Add, lo, one);
        let size = |l: &mut Self, h: V| {
            let w = l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
            l.unary(6, w)
        };
        let (below, above) = (size(self, lo), size(self, hi));
        let (magnitude, infinity) = (self.s.m.i32(0x7FFF), self.s.m.i32(0x7C00));
        let m = self.s.m.bin(c, Bin::And, hi, magnitude);
        let top = self.s.m.cmp(c, pred::EQ, m, infinity);
        let bound = self.s.m.f32(65536.0f32.to_bits());
        let above = self.s.m.select(c, top, bound, above);
        let fa = self.unary(6, f);
        // (both differences are exact: the three values lie within one half's step)
        let under = self.s.m.bin(c, Bin::Sub, fa, below);
        let over = self.s.m.bin(c, Bin::Sub, above, fa);
        // Ordered: never for NaN, which stays what the conversion made of it.
        let nearer = self.s.m.cmp(c, pred::OLT, over, under);
        let tie = self.s.m.cmp(c, pred::OEQ, over, under);
        let odd = self.s.m.bin(c, Bin::And, lo, one);
        let odd = self.s.m.cmp(c, pred::NE, odd, zero);
        let tie = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, nearer, tie);
        self.s.m.select(c, up, hi, lo)
    }

    /// `(a >> off[4:0]) & ((1 << width) - 1)`, sign-extended from the field's
    /// top bit when `signed`; widths from 32 on take every bit. A signed
    /// field that runs past bit 31 extends from bit 31, as the hardware
    /// does: the shift is arithmetic then.
    fn bfe(&mut self, a: V, off: V, width: V, signed: bool) -> V {
        let c = self.cur;
        let (k31, k32, zero, one, ones) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(u32::MAX),
        );
        let off = self.s.m.bin(c, Bin::And, off, k31);
        let shift = if signed { Bin::AShr } else { Bin::LShr };
        let shifted = self.s.m.bin(c, shift, a, off);
        let full = self.s.m.cmp(c, pred::IUGE, width, k32);
        let w = self.s.m.bin(c, Bin::And, width, k31);
        let mask = self.s.m.bin(c, Bin::Shl, one, w);
        let mask = self.s.m.bin(c, Bin::Sub, mask, one);
        let mask = self.s.m.select(c, full, ones, mask);
        let r = self.s.m.bin(c, Bin::And, shifted, mask);
        if !signed {
            return r;
        }
        // Sign-extend a field narrower than 32 bits (none for width 0).
        let left = self.s.m.bin(c, Bin::Sub, k32, w);
        let left = self.s.m.bin(c, Bin::And, left, k31);
        let t = self.s.m.bin(c, Bin::Shl, r, left);
        let t = self.s.m.bin(c, Bin::AShr, t, left);
        let is0 = self.s.m.cmp(c, pred::EQ, w, zero);
        let keep = self.s.m.bin(c, Bin::Or, full, is0);
        self.s.m.select(c, keep, r, t)
    }

    /// Whether an f32 value is NaN, tested in integer arithmetic so host
    /// drivers (such as NVIDIA) do not fold `fcmp uno` away under fast-math.
    fn is_nan_f32(&mut self, f: V) -> V {
        let c = self.cur;
        let bits = self.as_int(f);
        let mask = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i32(0x7F80_0000);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (RDNA2 ISA §12.12 `V_MED3_F32`/`V_MED3_F16`;
    /// the host's minimum skips NaNs, so that is the smallest number among them).
    fn med3(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        if self.idiom && !self.ieee_mode {
            let vals = [a, b, third];
            let kbits = vals.map(|v| {
                self.s
                    .m
                    .float_value(v)
                    .filter(|&bits| !f32::from_bits(bits).is_nan())
            });
            let const_idx: Vec<usize> = (0..3).filter(|&k| kbits[k].is_some()).collect();
            if const_idx.len() >= 2 {
                // Clamp of `x` to non-NaN constant bounds [lo, hi]:
                // RDNA2 returns `min3(NaN, lo, hi) = lo` when `x` is NaN;
                // `FMin(FMax(x, lo), hi)` returns `FMin(lo, hi) = lo` as well (exact
                // including NaN), and `Saturate(x)` returns `+0.0` on NaN (exact for [0, 1]).
                let (i0, i1) = (const_idx[0], const_idx[1]);
                let x = vals[3 - i0 - i1];
                let (b0, b1) = (kbits[i0].unwrap(), kbits[i1].unwrap());
                let (f0, f1) = (f32::from_bits(b0), f32::from_bits(b1));
                let swap = f0 > f1 || (f0 == 0.0 && f1 == 0.0 && b0 == 0 && b1 == 0x8000_0000);
                let (lo_v, lo_b, hi_v, hi_b) = if swap {
                    (vals[i1], b1, vals[i0], b0)
                } else {
                    (vals[i0], b0, vals[i1], b1)
                };
                if lo_b == 0x0000_0000 && hi_b == 0x3F80_0000 {
                    return self.unary(7, x);
                }
                let t = self.binary(35, x, lo_v);
                return self.binary(36, t, hi_v);
            }
            // Fewer than two non-NaN constants: keep exact RDNA2 NaN->min3
            // semantics, skipping `is_nan_f32` on any known non-NaN constant.
            let lo = self.binary(36, a, b);
            let hi = self.binary(35, a, b);
            let t = self.binary(36, hi, third);
            let median = self.binary(35, lo, t);
            let least = self.binary(36, lo, third);
            let mut nan: Option<V> = None;
            for (k, &v) in vals.iter().enumerate() {
                if kbits[k].is_some() {
                    continue;
                }
                let n = self.is_nan_f32(v);
                nan = Some(match nan {
                    None => n,
                    Some(prev) => self.s.m.bin(c, Bin::Or, prev, n),
                });
            }
            return match nan {
                None => median,
                Some(nan) => self.s.m.select(c, nan, least, median),
            };
        }
        let lo = self.binary(36, a, b);
        let hi = self.binary(35, a, b);
        let t = self.binary(36, hi, third);
        let median = self.binary(35, lo, t);
        let least = self.binary(36, lo, third);
        let nan_a = self.is_nan_f32(a);
        let nan_b = self.is_nan_f32(b);
        let nan_3 = self.is_nan_f32(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// `a - floor(a)`, which on the hardware never reaches 1.0: where it
    /// would round to it (a tiny negative `a`), the result is `below_one`,
    /// the largest value under 1.0 in the operation's width. Hosts differ
    /// here (some give 1.0). Comparing against a `threshold` distinct from
    /// `below_one` prevents drivers (observed on NVIDIA) from folding
    /// `r > k ? k : r` into `minNum` (`FMNMX`) and swallowing NaN.
    fn fract(&mut self, a: V, threshold: f32, below_one: f32) -> V {
        let c = self.cur;
        let r = self.unary(22, a);
        let limit = self.s.m.f32(threshold.to_bits());
        let k = self.s.m.f32(below_one.to_bits());
        let over = self.s.m.cmp(c, pred::OGE, r, limit);
        self.s.m.select(c, over, k, r)
    }

    /// Sine, or cosine, of an angle in turns, as the hardware takes it. The
    /// whole turns are taken off first (`x - round_even(x)`, exact, within
    /// half a turn), so a large angle keeps its fraction; scaling to radians
    /// first rounds it away. A zero passes unreduced (the sine of -0 is -0).
    /// The sine of a half turn and the cosine of a quarter turn are exactly
    /// +0 on the hardware, where the host's function of the rounded angle
    /// gives about 1e-7. Infinities and NaN give NaN.
    /// shortcut: below 2^-12 turns the hardware scales by a slightly
    /// different constant than 2π (a last-place difference).
    fn trig_turns(&mut self, x: V, cosine: bool) -> V {
        const INV_2PI_BITS: u32 = 0x3E22_F983;
        const NEG_INV_2PI_BITS: u32 = 0xBE22_F983;
        let c = self.cur;
        if self.idiom {
            // Cancel the console compiler's `rad * (1 / 2pi)` pre-scale
            // (RDNA2 ISA §12.8 `V_SIN_F32`/`V_COS_F32`: `sin/cos(S0 * 2pi)`).
            let op = if cosine { 12 } else { 13 };
            if let Some(theta) = self.s.m.mul_by_const_f32(x, INV_2PI_BITS) {
                return self.unary(op, theta);
            }
            if let Some(theta) = self.s.m.mul_by_const_f32(x, NEG_INV_2PI_BITS) {
                let arg = if cosine {
                    theta
                } else {
                    let z = self.s.m.f32(0x8000_0000);
                    self.s.m.bin(c, Bin::Sub, z, theta)
                };
                return self.unary(op, arg);
            }
            if let Some(inner) = self.s.m.fneg_of(x)
                && let Some(theta) = self.s.m.mul_by_const_f32(inner, INV_2PI_BITS)
            {
                let arg = if cosine {
                    theta
                } else {
                    let z = self.s.m.f32(0x8000_0000);
                    self.s.m.bin(c, Bin::Sub, z, theta)
                };
                return self.unary(op, arg);
            }
            if let Some(inner) = self.s.m.fabs_of(x)
                && let Some(theta) = self
                    .s
                    .m
                    .mul_by_const_f32(inner, INV_2PI_BITS)
                    .or_else(|| self.s.m.mul_by_const_f32(inner, NEG_INV_2PI_BITS))
            {
                let arg = if cosine { theta } else { self.unary(6, theta) };
                return self.unary(op, arg);
            }
            // Genuine turns input: keep range reduction (`x - round_ne(x)`)
            // so large turn counts retain precision; drop the `is_zero` and
            // half/quarter-turn exact-zero fixup selects (1e-7 difference,
            // within DX12's 0.0008 trig tolerance).
            let whole = self.unary(26, x);
            let part = self.s.m.bin(c, Bin::Sub, x, whole);
            let k = self.s.m.f32(TWO_PI.to_bits());
            let angle = self.s.m.bin(c, Bin::Mul, part, k);
            return self.unary(op, angle);
        }
        let zero = self.s.m.f32(0);
        let whole = self.unary(26, x);
        let part = self.s.m.bin(c, Bin::Sub, x, whole);
        let is_zero = self.s.m.cmp(c, pred::OEQ, x, zero);
        let part = self.s.m.select(c, is_zero, x, part);
        let k = self.s.m.f32(TWO_PI.to_bits());
        let angle = self.s.m.bin(c, Bin::Mul, part, k);
        let r = self.unary(if cosine { 12 } else { 13 }, angle);
        let at = if cosine { 0.25f32 } else { 0.5 };
        let at = self.s.m.f32(at.to_bits());
        let size = self.unary(6, part);
        let exact = self.s.m.cmp(c, pred::OEQ, size, at);
        self.s.m.select(c, exact, zero, r)
    }

    /// The high dword of a 32 × 32-bit product.
    fn mul_hi(&mut self, a: V, b: V, signed: bool) -> V {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let ext = if signed { Cast::SExt } else { Cast::ZExt };
        let a = self.s.m.cast(c, ext, a, i64t);
        let b = self.s.m.cast(c, ext, b, i64t);
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let k32 = self.s.m.int_const(i64t, 32);
        let hi = self.s.m.bin(c, Bin::LShr, m, k32);
        self.s.flags |= flags::INT64;
        self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32)
    }

    /// `0 × anything = 0`, as in D3D9.
    fn legacy_mul(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let zero = self.s.m.f32(0);
        let az = self.s.m.cmp(c, pred::OEQ, a, zero);
        let bz = self.s.m.cmp(c, pred::OEQ, b, zero);
        let z = self.s.m.bin(c, Bin::Or, az, bz);
        self.s.m.select(c, z, zero, m)
    }

    // ---- lane booleans ----

    fn boolean(&mut self, b: Bool, at: usize) -> Result<V, Why> {
        if b == Bool::TRUE || b == Bool::FALSE {
            return Ok(self.s.m.bool(b == Bool::TRUE));
        }
        if let Some(&v) = self.bools.get(&(at, b)) {
            return Ok(v);
        }
        let (atom, lo, hi) = self.x.st.bools.node(b).expect("not a constant");
        let a = self.atom(atom, at)?;
        let m = &mut self.s.m;
        let v = match (lo, hi) {
            (Bool::FALSE, Bool::TRUE) => a,
            (Bool::TRUE, Bool::FALSE) => {
                let t = m.bool(true);
                m.bin(at, Bin::Xor, a, t)
            }
            (Bool::FALSE, h) => {
                let h = self.boolean(h, at)?;
                self.s.m.bin(at, Bin::And, a, h)
            }
            (l, Bool::TRUE) => {
                let l = self.boolean(l, at)?;
                self.s.m.bin(at, Bin::Or, a, l)
            }
            (l, h) => {
                let l = self.boolean(l, at)?;
                let h = self.boolean(h, at)?;
                self.s.m.select(at, a, h, l)
            }
        };
        self.bools.insert((at, b), v);
        Ok(v)
    }

    fn atom(&mut self, atom: Atom, at: usize) -> Result<V, Why> {
        match atom {
            Atom::Lane(v) => self.lane_bits.get(&v).copied().ok_or_else(|| {
                self.lane_fail
                    .get(&v)
                    .copied()
                    .unwrap_or("a lane mask from a carry")
            }),
            Atom::Uniform(v) => match self.get(v)? {
                Val::Bit(x) => Ok(x),
                Val::I32(x) => {
                    let z = self.s.m.i32(0);
                    Ok(self.s.m.cmp(at, pred::NE, x, z))
                }
                Val::Missing(w) => Err(w),
            },
            Atom::Phi(id) => {
                if let Some(&v) = self.mask_phis.get(&id) {
                    return Ok(v);
                }
                let &(b, i) = self
                    .phi_at
                    .get(&id)
                    .ok_or("a lane-mask join without a phi")?;
                let blk = self.block[b].ok_or("an unreachable join")?;
                let v = self.s.m.phi(blk, self.s.t.i1);
                self.mask_phis.insert(id, v);
                self.pending_masks.push((v, b, i));
                Ok(v)
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            Atom::Quad(_) => Ok(self.s.m.bool(true)),
            // With console lanes, a mask held as a number is the console's:
            // the lane tests its own bit.
            Atom::Opaque(v) if self.console_lanes => {
                let hi = match self.pair_high(v) {
                    Some(h) => Some(self.get(h)?),
                    None => None,
                };
                let lo = self.get(v)?;
                let word = |w: Val| match w {
                    Val::I32(x) => Ok(x),
                    _ => Err("an opaque lane mask"),
                };
                let lo = word(lo)?;
                let hi = hi.map(word).transpose()?;
                Ok(self.lane_bit(at, lo, hi))
            }
            Atom::Constant(k) if self.console_lanes => {
                let lo = self.s.m.i32(k as u32);
                let hi = self.s.m.i32((k >> 32) as u32);
                Ok(self.lane_bit(at, lo, Some(hi)))
            }
            Atom::Opaque(_) => Err("an opaque lane mask"),
            Atom::Constant(_) => Err(CONSTANT_MASK),
        }
    }

    /// A console wave64 program in host waves of 32: the first console thread of this host wave
    /// (0, 32, 64, ...; in the paired form 0, 64, 128, ...). A GPU need not give a host wave
    /// consecutive thread indices (NVIDIA's 8 x 8 groups), so each wave takes the next 32 (64)
    /// from an LDS counter instead: every thread zeroes it, the group meets, each wave's first
    /// lane adds 32 (64) and the wave takes what it found. Branch-free, in the entry block,
    /// which every thread runs.
    fn wave_base(&mut self) -> Option<V> {
        let slot = self.halves?;
        if let Some(v) = self.wave_base {
            return Some(v);
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        self.group_sync(e);
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let first = self.s.m.cmp(e, pred::EQ, lane, zero);
        let step = self.s.m.i32(if self.twin.is_some() { 64 } else { 32 });
        let add = self.s.m.select(e, first, step, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let base = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        self.s.flags |= flags::WAVE_OPS;
        // a counter in the program's own LDS (the paired form's, when it has no dword to
        // spare): every wave has its base before any thread runs the program
        if matches!(self.x.native.io, StageIo::Cs(cs) if slot < cs.lds_bytes() / 4) {
            self.group_sync(e);
        }
        self.wave_base = Some(base);
        Some(base)
    }

    /// The console thread index of this thread in the group: `wave_base` plus the host lane
    /// (host waves of 32), else the wave's first thread index rounded down plus the lane. In
    /// the paired form, of the lane being lowered: its console wave's first thread, plus the
    /// host lane, plus 32 for the upper lane.
    fn console_thread(&mut self) -> V {
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let lane = self.s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        if self.twin.is_some() {
            let half = self.s.m.i32(if self.upper { 32 } else { 0 });
            let t = self.s.m.bin(e, Bin::Add, lane, half);
            return match self.wave_base() {
                Some(base) => self.s.m.bin(e, Bin::Add, base, t),
                None => t,
            };
        }
        if let Some(base) = self.wave_base() {
            return self.s.m.bin(e, Bin::Add, base, lane);
        }
        if let Some((base, rank)) = self.ticket_base() {
            return self.s.m.bin(e, Bin::Add, base, rank);
        }
        let flat = self.s.op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let first = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
        let wave = self.s.wave_size.unwrap_or(32);
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        self.s.m.bin(e, Bin::Add, base, lane)
    }

    /// This thread's console lane (0..63): its relabelled thread index (`thread_id`), whose host
    /// wave holds a 32-aligned run of console lanes (in the paired form, the lane being
    /// lowered). Without `exchange`, `halves` or the paired form: the host lane.
    fn console_lane(&mut self) -> V {
        if self.exchange.is_none() && self.halves.is_none() && self.twin.is_none() {
            return self.lane_index();
        }
        if let Some(v) = self.clane {
            return v;
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let f = self.console_thread();
        let _ = i32t;
        let k63 = self.s.m.i32(63);
        let cl = self.s.m.bin(e, Bin::And, f, k63);
        self.s.flags |= flags::WAVE_OPS;
        self.clane = Some(cl);
        cl
    }

    /// A group barrier with an LDS fence in `block`.
    fn group_sync(&mut self, block: usize) {
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        self.s.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// `exchange`: each host wave gives `mine` (the same in all its lanes) for its half; both get
    /// (lower half's, upper half's). A group with no upper half gets 0 for it.
    fn exchange_halves(&mut self, at: usize, mine: V) -> (V, V) {
        self.exchange_halves_inline(at, mine, false)
    }

    /// Like [`Self::exchange_halves`], with `inline = true` when called in strict
    /// program order in an unguarded `all_lanes` block at `self.cur` (allowing
    /// ping-pong bank alternation to omit the trailing `group_sync`).
    fn exchange_halves_inline(&mut self, at: usize, mine: V, inline: bool) -> (V, V) {
        let Some((slot, small, _)) = self.exchange.as_ref().map(|(a, b, _)| (*a, *b, ())) else {
            let z = self.s.m.i32(0);
            return (mine, z);
        };
        if small {
            let z = self.s.m.i32(0);
            return (mine, z);
        }
        if self.local {
            // each host wave on its own: its half holds `mine`, the other nothing
            let cl = self.console_lane();
            let (k32, z) = (self.s.m.i32(32), self.s.m.i32(0));
            let upper = self.s.m.cmp(at, pred::IUGE, cl, k32);
            let lo = self.s.m.select(at, upper, z, mine);
            let hi = self.s.m.select(at, upper, mine, z);
            return (lo, hi);
        }
        let pair = self.exchange_pair(slot);
        let ping_pong = inline && at == self.cur && self.exchange_mode == ExchangeMode::PingPongPair;
        let base = if ping_pong {
            let p = self.exchange_parity.expect("exchange parity");
            let two = self.s.m.i32(2);
            let off = self.s.m.bin(at, Bin::Shl, p, two);
            self.s.m.bin(at, Bin::Add, pair, off)
        } else if self.exchange_mode == ExchangeMode::PingPongPair {
            // Out-of-line exchange (`scc_some` / `mask_dword`) uses its dedicated
            // 2-dword scratch slot (`pair + 8`) with two barriers so it never
            // perturbs inline ping-pong parity.
            let eight = self.s.m.i32(8);
            self.s.m.bin(at, Bin::Add, pair, eight)
        } else {
            pair
        };
        let cl = self.console_lane();
        let five = self.s.m.i32(5);
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let index = self.s.m.bin(at, Bin::Add, base, half);
        let lds = self.s.lds();
        let ptr = self.s.m.element(at, lds, index);
        self.s.m.store(at, ptr, mine);
        self.group_sync(at);
        let one = self.s.m.i32(1);
        let k1 = self.s.m.bin(at, Bin::Add, base, one);
        let p0 = self.s.m.element(at, lds, base);
        let p1 = self.s.m.element(at, lds, k1);
        let lo = self.s.m.load(at, p0);
        let hi = self.s.m.load(at, p1);
        if ping_pong {
            let p = self.exchange_parity.expect("exchange parity");
            self.exchange_parity = Some(self.s.m.bin(at, Bin::Xor, p, one));
        } else {
            // the slots are written again only after every thread read them
            self.group_sync(at);
        }
        (lo, hi)
    }

    /// Coalesced 2-dword inline half-wave exchange (`VICTORY_SHADER_WAVE64=barrier`):
    /// exchanges `(a, b)` in a single barrier (or 2 barriers in `PairOnly` mode)
    /// instead of 4 barriers from two sequential `exchange_halves` calls.
    pub(super) fn exchange_halves_pair(&mut self, at: usize, a: V, b: V) -> ((V, V), (V, V)) {
        if self.exchange_mode == ExchangeMode::Legacy
            || self.local
            || self.exchange.as_ref().is_none_or(|e| e.1)
        {
            let x = self.exchange_halves(at, a);
            let y = self.exchange_halves(at, b);
            return (x, y);
        }
        let slot = self.exchange.as_ref().unwrap().0;
        let pair = self.exchange_pair(slot);
        let ping_pong = at == self.cur && self.exchange_mode == ExchangeMode::PingPongPair;
        let base = if ping_pong {
            let p = self.exchange_parity.expect("exchange parity");
            let two = self.s.m.i32(2);
            let off = self.s.m.bin(at, Bin::Shl, p, two);
            self.s.m.bin(at, Bin::Add, pair, off)
        } else {
            pair
        };
        let cl = self.console_lane();
        let (five, one, two, three) = (
            self.s.m.i32(5),
            self.s.m.i32(1),
            self.s.m.i32(2),
            self.s.m.i32(3),
        );
        let half = self.s.m.bin(at, Bin::LShr, cl, five);
        let idx_a = self.s.m.bin(at, Bin::Add, base, half);
        let idx_b = self.s.m.bin(at, Bin::Add, idx_a, two);
        let lds = self.s.lds();
        let pa = self.s.m.element(at, lds, idx_a);
        let pb = self.s.m.element(at, lds, idx_b);
        self.s.m.store(at, pa, a);
        self.s.m.store(at, pb, b);
        self.group_sync(at);
        let k1 = self.s.m.bin(at, Bin::Add, base, one);
        let k2 = self.s.m.bin(at, Bin::Add, base, two);
        let k3 = self.s.m.bin(at, Bin::Add, base, three);
        let p0 = self.s.m.element(at, lds, base);
        let p1 = self.s.m.element(at, lds, k1);
        let p2 = self.s.m.element(at, lds, k2);
        let p3 = self.s.m.element(at, lds, k3);
        let lo_a = self.s.m.load(at, p0);
        let hi_a = self.s.m.load(at, p1);
        let lo_b = self.s.m.load(at, p2);
        let hi_b = self.s.m.load(at, p3);
        if ping_pong {
            let p = self.exchange_parity.expect("exchange parity");
            self.exchange_parity = Some(self.s.m.bin(at, Bin::Xor, p, one));
        } else {
            self.group_sync(at);
        }
        ((lo_a, hi_a), (lo_b, hi_b))
    }

    /// The first exchange dword of this thread's console wave (made in the entry
    /// block): a group of several console waves has disjoint slots for each.
    fn exchange_pair(&mut self, slot: u32) -> V {
        if let Some(v) = self.pair {
            return v;
        }
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let scaled = match self.exchange_mode {
            ExchangeMode::Legacy => {
                let one = self.s.m.i32(1);
                self.s.m.bin(e, Bin::Shl, wave, one)
            }
            ExchangeMode::PairOnly => {
                let two = self.s.m.i32(2);
                self.s.m.bin(e, Bin::Shl, wave, two)
            }
            ExchangeMode::PingPongPair => {
                let ten = self.s.m.i32(10);
                self.s.m.bin(e, Bin::Mul, wave, ten)
            }
        };
        let base = self.s.m.i32(slot);
        let v = self.s.m.bin(e, Bin::Add, base, scaled);
        self.pair = Some(v);
        v
    }

    /// The console's decision of the branch closing IR block `b`, which the wave takes
    /// together ([`Structured::wide`]): `when` is the lane's own bit, and the branch is taken
    /// when some lane's `when` holds (`execnz`, `vccnz`, SCC of a mask operation set) or
    /// when every lane's does (`execz`, `vccz`, that SCC clear), [`Structured::wave_any`].
    /// Each host wave asks its lanes and the halves exchange the answers, so both go the
    /// same way and can meet again inside the branch.
    /// SCC of a mask operation as data ([`Structured::scc_some`]): whether some lane of the
    /// console wave has its bit of the result, asked where the operation stands. The lanes
    /// that are elsewhere have no bit (the result is ANDed with EXEC or is EXEC), so with
    /// the console's waves the host wave's answer is the console's; two host waves of 32
    /// exchange theirs, which needs every lane there. In the paired form the host wave asks
    /// both lanes of each thread.
    fn scc_some(&mut self, scc: Value) -> Result<V, Why> {
        let &m = self.x.st.scc_some.get(&scc).ok_or(LANE_MASK)?;
        let made = self.def_block.get(&scc).copied();
        let at = |l: &Self| match made {
            None => Ok(l.body_entry),
            Some(b) if b == l.cur_ir => Ok(l.cur),
            Some(b) => l.tail[b].ok_or("a lane mask written after its use"),
        };
        if self.twin.is_some() {
            let at = at(self)?;
            let [lo, hi] = self.both(|l| l.boolean(m, at))?;
            let either = self.s.m.bin(at, Bin::Or, lo, hi);
            self.s.flags |= flags::WAVE_OPS;
            return Ok(self.s.op(at, "waveAnyTrue", Attr::NoUnwind, self.s.t.i1, 113, &[either]));
        }
        // (not for a console wave cut into host waves that do not exchange)
        // (local waves with any mask taken approximately: the host wave's own answer, as
        // `local_any` gives for every wave-wide test)
        // Opt-in (`VICTORY_SCC_LOCAL_ANY=1`): with it 5dc3/6f22 run in waves of 32 but
        // the frame gained black blocks and lost walls (runs c4/c5, 2026-11-25).
        let local_any = self.local
            && self.local_any
            && std::env::var_os("VICTORY_SCC_LOCAL_ANY").is_some_and(|v| v == "1");
        if !self.console_lanes
            || self.local && !local_any
            || self.exchange.is_none() && self.halves.is_some()
        {
            return Err(LANE_MASK);
        }
        let at = at(self)?;
        let mut bit = self.boolean(m, at)?;
        if let Some(active) = self.partial_active {
            bit = self.s.m.bin(at, Bin::And, bit, active);
        }
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(at, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        if local_any || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Ok(some);
        }
        if !made.is_none_or(|b| self.all_lanes(b)) {
            need(made.unwrap_or(0));
            return Err("a lane mask exchanged where not every lane runs");
        }
        let some = self.s.m.cast(at, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves(at, some);
        let both = self.s.m.bin(at, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(at, pred::NE, both, z))
    }

    fn wave_wide(&mut self, b: usize, when: Bool) -> Result<V, Why> {
        const WHY: Why = "a wave-wide branch where not every lane runs";
        let any = self.x.st.wave_any.get(b).copied().flatten().ok_or("a wave-wide branch on a scalar condition")?;
        if self.twin.is_some() {
            // The paired form: the host wave is the console's, each thread with two of its
            // lanes; every lane is here (control flow is the wave's), and a lane outside EXEC
            // says what it says on the console (no set bit for "some lane", no objection to
            // "every lane").
            let c = self.cur;
            let [lo, hi] = self.both(|l| l.boolean(when, c))?;
            let pair = self.s.m.bin(c, if any { Bin::Or } else { Bin::And }, lo, hi);
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return Ok(self.s.op(c, name, Attr::NoUnwind, self.s.t.i1, code, &[pair]));
        }
        if self.exchange.is_none() && self.halves.is_none() && self.console_lanes && self.mask_data == MaskData::Console {
            // The host's waves are the console's: the wave's own answer. The lanes that are
            // elsewhere have no bit set, as on the console, so "some lane" needs no one but
            // the lanes here, and "every lane's bit is clear" is true of the others anyway.
            let c = self.cur;
            let mut mine = self.boolean(when, c)?;
            // Threads past a DispatchX count speak neither for nor against.
            if let Some(active) = self.partial_active {
                mine = if any {
                    self.s.m.bin(c, Bin::And, mine, active)
                } else {
                    let t = self.s.m.bool(true);
                    let off = self.s.m.bin(c, Bin::Xor, active, t);
                    self.s.m.bin(c, Bin::Or, mine, off)
                };
            }
            let i1t = self.s.t.i1;
            self.s.flags |= flags::WAVE_OPS;
            let (name, code) = if any { ("waveAnyTrue", 113) } else { ("waveAllTrue", 114) };
            return Ok(self.s.op(c, name, Attr::NoUnwind, i1t, code, &[mine]));
        }
        if self.local || !self.exchange.as_ref().is_some_and(|e| !e.1) {
            return Err(WHY);
        }
        if !self.all_lanes(b) {
            need(b);
            return Err(WHY);
        }
        let c = self.cur;
        let mine = self.boolean(when, c)?;
        // what the halves exchange is "some lane speaks against" either way (for `any`:
        // some lane's `when` holds; else: some lane's does not), so a half with no lane says
        // nothing
        let mut set = if any {
            mine
        } else {
            let t = self.s.m.bool(true);
            self.s.m.bin(c, Bin::Xor, mine, t)
        };
        if let Some(active) = self.partial_active {
            set = self.s.m.bin(c, Bin::And, set, active);
        }
        let (i1t, i32t) = (self.s.t.i1, self.s.t.i32);
        let some = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[set]);
        self.s.flags |= flags::WAVE_OPS;
        let some = self.s.m.cast(c, Cast::ZExt, some, i32t);
        let (lo, hi) = self.exchange_halves_inline(c, some, true);
        let c = self.cur;
        let both = self.s.m.bin(c, Bin::Or, lo, hi);
        let z = self.s.m.i32(0);
        Ok(self.s.m.cmp(c, if any { pred::NE } else { pred::EQ }, both, z))
    }

    /// Whether every lane runs IR block `b` (always true without `exchange`).
    fn all_lanes(&self, b: usize) -> bool {
        self.exchange.as_ref().is_none_or(|(_, _, all)| all.get(b).copied().unwrap_or(false))
    }

    /// This lane's bit of the mask `lo`, `hi` (wave64).
    fn lane_bit(&mut self, at: usize, lo: V, hi: Option<V>) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let lane = if self.exchange.is_some() || self.halves.is_some() || self.twin.is_some() {
            self.console_lane()
        } else {
            self.s.op(at, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[])
        };
        let (k31, k32, one, z) = (
            self.s.m.i32(31),
            self.s.m.i32(32),
            self.s.m.i32(1),
            self.s.m.i32(0),
        );
        let word = match hi {
            Some(hi) => {
                let low = self.s.m.cmp(at, pred::IULT, lane, k32);
                self.s.m.select(at, low, lo, hi)
            }
            None => lo,
        };
        let sh = self.s.m.bin(at, Bin::And, lane, k31);
        let t = self.s.m.bin(at, Bin::LShr, word, sh);
        let t = self.s.m.bin(at, Bin::And, t, one);
        self.s.m.cmp(at, pred::NE, t, z)
    }

    /// The value of the high dword of the wave64 register pair whose low
    /// dword holds `lo` (none in wave32).
    fn pair_high(&self, lo: Value) -> Option<Value> {
        if !self.x.native.wave64 {
            return None;
        }
        let p = self.x.p;
        let pick = |reg: Reg| match reg {
            Reg::S(c) => Some(Reg::S(c + 1)),
            _ => None,
        };
        if let Some(&(reg, _)) = p.inputs.iter().find(|i| i.1 == lo) {
            let h = pick(reg)?;
            return p.inputs.iter().find(|i| i.0 == h).map(|i| i.1);
        }
        if let Some(&(b, i)) = self.phi_at.get(&lo) {
            let h = pick(p.blocks[b].phis[i].reg)?;
            return p.blocks[b]
                .phis
                .iter()
                .find(|q| q.reg == h)
                .map(|q| q.value);
        }
        let b = *self.def_block.get(&lo)?;
        let inst = p.blocks[b]
            .insts
            .iter()
            .find(|i| i.writes.iter().any(|w| w.1 == lo))?;
        let &(reg, _) = inst.writes.iter().find(|w| w.1 == lo)?;
        inst.write(pick(reg)?)
    }

    fn guard(&mut self, b: usize, i: usize) -> Result<Option<V>, Why> {
        match self.x.st.guards[b][i] {
            None => Ok(None),
            Some(g) => Ok(Some(self.boolean(g, self.cur)?)),
        }
    }

    // ---- results ----

    fn set(&mut self, v: Option<Value>, val: Val) {
        if let Some(v) = v {
            self.vals.insert(v, val);
        }
    }

    /// Writes VGPR `reg` (or the SGPR of a lane read), under `guard`.
    fn write(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let x = match (Self::sdwa_dst(inst), reg) {
            (Some((sel, unused)), Reg::V(_)) => self.place_bits(inst, reg, x, sel, unused),
            _ => x,
        };
        self.write_placed(inst, reg, x, guard);
    }

    /// [`Self::write`] of a dword already placed (SDWA applied).
    fn write_placed(&mut self, inst: &Inst, reg: Reg, x: V, guard: Option<V>) {
        let Some(new) = inst.write(reg) else { return };
        let x = match (guard, reg) {
            (Some(g), Reg::V(_)) => {
                let old = match inst.read(reg).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    // The validator refuses reads of undef.
                    _ => self.s.m.i32(0),
                };
                let v = self.s.m.select(self.cur, g, x, old);
                self.s.m.tag(v, Tag::Guard);
                v
            }
            _ => x,
        };
        self.vals.insert(new, Val::I32(x));
    }

    /// The SDWA destination selection: a byte or word, and what the other
    /// bits get (0 zeros, 1 the sign above the field, 2 the old bits).
    fn sdwa_dst(inst: &Inst) -> Option<(u8, u8)> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        let s = v.sdwa?;
        (s.dst_sel < 6).then_some((s.dst_sel, s.dst_unused))
    }

    /// The low byte or word of `x` placed at `sel` in VGPR `reg`.
    fn place_bits(&mut self, inst: &Inst, reg: Reg, x: V, sel: u8, unused: u8) -> V {
        let c = self.cur;
        let (width, at) = if sel < 4 {
            (8u32, 8 * u32::from(sel))
        } else {
            (16, 16 * u32::from(sel - 4))
        };
        let left = self.s.m.i32(32 - width);
        let t = self.s.m.bin(c, Bin::Shl, x, left);
        let right = self.s.m.i32(32 - width - at);
        if unused == 1 {
            // Bits below the field shift in as zeros.
            return self.s.m.bin(c, Bin::AShr, t, right);
        }
        let field = self.s.m.bin(c, Bin::LShr, t, right);
        if unused != 2 {
            return field;
        }
        let old = match inst.read(reg).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let keep = self.s.m.i32(!((((1u64 << width) - 1) as u32) << at));
        let old = self.s.m.bin(c, Bin::And, old, keep);
        self.s.m.bin(c, Bin::Or, old, field)
    }

    fn write_f(&mut self, inst: &Inst, f: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut f = f;
        match v.omod {
            0 => {}
            k => {
                let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                let c = self.s.m.f32(factor.to_bits());
                f = self.s.m.bin(self.cur, Bin::Mul, f, c);
            }
        }
        if v.clamp {
            f = self.unary(7, f);
        }
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a float result outside a VGPR");
        };
        let x = self.as_int(f);
        self.write(inst, Reg::V(reg), x, guard);
        if guard.is_none()
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            self.floats.insert(new, f);
        }
        Ok(())
    }

    fn write_i(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.clamp || v.omod != 0 {
            return Err("integer output modifiers");
        }
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            Some(Operand::Scalar { code, .. }) => self.write(inst, Reg::S(code), x, None),
            _ => return Err("a result without a register"),
        }
        Ok(())
    }

    /// Starts code only the lanes where `guard` holds run (a store under a
    /// lane guard): returns where it started and the join block.
    fn begin_guarded(&mut self, guard: Option<V>) -> Option<(usize, usize)> {
        let g = guard?;
        let (then, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::CondBr(g, then, join));
        let head = self.cur;
        self.cur = then;
        Some((head, join))
    }

    /// Ends guarded code; each (value inside, value outside) becomes a phi.
    fn end_guarded(&mut self, at: Option<(usize, usize)>, values: &[(V, V)]) -> Vec<V> {
        let Some((head, join)) = at else {
            return values.iter().map(|v| v.0).collect();
        };
        let then = self.cur;
        self.s.m.terminate(then, Term::Br(join));
        self.cur = join;
        values
            .iter()
            .map(|&(inside, outside)| {
                let ty = self.s.m.type_of(inside);
                let phi = self.s.m.phi(join, ty);
                self.s.m.set_phi(phi, vec![(inside, then), (outside, head)]);
                phi
            })
            .collect()
    }

    /// Code that depends on the lane layout: wave operations, and in compute
    /// the console's wave size (lanes are thread ids in group order there).
    /// Pixel lanes match only within a quad.
    fn cross_lane(&mut self, quad: bool) -> Result<(), Why> {
        if self.s.mesh.is_some() {
            // shortcut: no wave size for mesh shaders in SM 6.6, so host
            // lanes cannot follow the console's; emulate through group-shared
            // memory if mesh programs turn out to need these.
            return Err("a cross-lane operation in a mesh shader");
        }
        if self.s.threads.is_none() && !(quad && self.s.pixel) {
            return Err("a cross-lane operation outside compute");
        }
        debug_assert!(self.s.threads.is_none() || self.console_lanes);
        self.s.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// Component `c` of the thread id in the group. With console lanes, the
    /// thread is relabelled so that its host lane is its console lane: the
    /// flat id is the wave's first lane's, rounded down to the wave size,
    /// plus the lane index. (A bijection while each host wave holds a
    /// wave-aligned run of flat ids, as the console's waves do.) In the paired form, of the
    /// console lane being lowered, in the console's group (the host's is a row of half as
    /// many threads).
    fn thread_id(&mut self, c: u8) -> Val {
        if !self.console_lanes {
            return self.compute_id("threadIdInGroup.i32", 95, c);
        }
        let [x, y, _] = match self.x.native.io {
            StageIo::Cs(cs) => cs.threads,
            _ => self.s.threads.expect("compute"),
        };
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        if self.halves.is_some() || self.twin.is_some() || self.ticket.is_some() {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            return Val::I32(self.thread_component(f, c, [x, y]));
        }
        let flat = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            i32t,
            96,
            &[],
        );
        let first = self.s.op(
            e,
            "waveReadLaneFirst.i32",
            Attr::NoUnwind,
            i32t,
            118,
            &[flat],
        );
        let wave = self.s.wave_size.expect("set with console lanes");
        let mask = self.s.m.i32(!(wave - 1));
        let base = self.s.m.bin(e, Bin::And, first, mask);
        let lane = self.lane_index();
        let f = self.s.m.bin(e, Bin::Add, base, lane);
        self.s.flags |= flags::WAVE_OPS;
        Val::I32(self.thread_component(f, c, [x, y]))
    }

    /// Component `c` of the console thread whose index in the group (its console lane
    /// order) is `f`, in a group `x` by `y` by any: row by row, or with `deriv_blocks` in
    /// two-by-two blocks of a row pair ([`block_thread`], which this mirrors).
    fn thread_component(&mut self, f: V, c: u8, [x, y]: [u32; 2]) -> V {
        let e = self.s.entry;
        if self.deriv_blocks.is_none() {
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            };
        }
        let (hx, hy) = (x / 2, y / 2);
        let two = self.s.m.i32(2);
        let q = self.s.m.bin(e, Bin::LShr, f, two);
        match c {
            0 => {
                let hxk = self.s.m.i32(hx);
                let bx = self.s.m.bin(e, Bin::URem, q, hxk);
                let one = self.s.m.i32(1);
                let bx = self.s.m.bin(e, Bin::Shl, bx, one);
                let w = self.s.m.bin(e, Bin::And, f, one);
                self.s.m.bin(e, Bin::Or, bx, w)
            }
            1 => {
                let (hxk, hyk) = (self.s.m.i32(hx), self.s.m.i32(hy));
                let t = self.s.m.bin(e, Bin::UDiv, q, hxk);
                let by = self.s.m.bin(e, Bin::URem, t, hyk);
                let one = self.s.m.i32(1);
                let by = self.s.m.bin(e, Bin::Shl, by, one);
                let w = self.s.m.bin(e, Bin::LShr, f, one);
                let w = self.s.m.bin(e, Bin::And, w, one);
                self.s.m.bin(e, Bin::Or, by, w)
            }
            _ => {
                let k = self.s.m.i32(hx * hy);
                self.s.m.bin(e, Bin::UDiv, q, k)
            }
        }
    }

    /// Mesh: the counts and the primitives no lane exports. The console's
    /// counts come from one lane's allocation request, which DXIL cannot
    /// express (one call, dominating every output write).
    // shortcut: the counts are the declared maxima and each lane first culls
    // its primitive (all indices 0, zero area), so primitives past the
    // program's count are culled and vertices past it unused; this costs
    // the host the unused vertex and primitive slots. Pass the program's own
    // counts if that shows in frame time.
    fn mesh_prologue(&mut self, mut mesh: super::shader::Mesh) -> Result<(), Why> {
        let threads = self.s.threads.expect("mesh")[0];
        if mesh.topology != 2 {
            return Err("a mesh shader not drawing triangles");
        }
        if threads > 128 || mesh.max_vertices > 256 || mesh.max_primitives > 256 {
            return Err("a mesh shader beyond the host's limits");
        }
        // D3D12 caps the outputs of the declared maxima at 32 KiB. Lane n
        // writes only vertex n and primitive n, so maxima past the lanes are
        // never reached: they come down to the lane count when the outputs
        // do not fit.
        use super::container::{MESH_OUTPUT_LIMIT, mesh_output_bytes};
        // (linked: the outputs the pixel program reads, which are all that is declared)
        let kept: Vec<SigElement>;
        let outputs = if self.drop_out.is_empty() {
            &self.s.outputs
        } else {
            kept = self.s.outputs.iter().zip(&self.drop_out).filter(|(_, d)| !**d).map(|(e, _)| e.clone()).collect();
            &kept
        };
        let prims = &self.s.prims;
        let fits = |m: super::shader::Mesh| {
            mesh_output_bytes(outputs, prims, m.max_vertices, m.max_primitives) <= MESH_OUTPUT_LIMIT
        };
        if !fits(mesh) {
            mesh.max_vertices = mesh.max_vertices.min(threads);
            mesh.max_primitives = mesh.max_primitives.min(threads);
            // shortcut: outputs past the cap even at the lane count are
            // still emitted with the lower maxima (drivers take them);
            // refuse them here if one hangs.
            // Experiment (`VICTORY_MESH_OUTPUT_STRICT=1`): they are refused.
            if !fits(mesh) && std::env::var_os("VICTORY_MESH_OUTPUT_STRICT").is_some() {
                return Err("a mesh shader whose outputs pass the host's 32 KiB");
            }
            self.s.mesh = Some(mesh);
        }
        let e = self.s.entry;
        let void = self.s.t.void;
        let (v, p) = (
            self.s.m.i32(mesh.max_vertices),
            self.s.m.i32(mesh.max_primitives),
        );
        self.s
            .op(e, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[v, p]);
        let flat = self.mesh_thread();
        let z = self.s.m.i32(0);
        // Every primitive of the declared count starts culled, also those
        // past the lanes (a count of 256 with 128 lanes): lane n culls
        // primitives n, n + lanes, ... The host draws all it was promised,
        // and one never written has whatever indices its memory held: long
        // triangles over the whole target, each pixel of them shaded.
        let passes = mesh.max_primitives.div_ceil(threads.max(1));
        for pass in 0..passes {
            let index = if pass == 0 {
                flat
            } else {
                let past = self.s.m.i32(pass * threads);
                self.s.m.bin(self.cur, Bin::Add, flat, past)
            };
            let guard = ((pass + 1) * threads > mesh.max_primitives)
                .then(|| self.s.m.cmp(self.cur, pred::IULT, index, p));
            let at = self.begin_guarded(guard);
            self.s.op(
                self.cur,
                "emitIndices",
                Attr::NoUnwind,
                void,
                169,
                &[index, z, z, z],
            );
            self.end_guarded(at, &[]);
        }
        Ok(())
    }

    /// Mesh: the thread's index in the group, which is its vertex and
    /// primitive index.
    fn mesh_thread(&mut self) -> V {
        if let Some(f) = self.flat {
            return f;
        }
        let e = self.s.entry;
        let f = self.s.op(
            e,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.s.t.i32,
            96,
            &[],
        );
        self.flat = Some(f);
        f
    }

    /// The console wave size.
    fn wave(&self) -> u32 {
        if self.x.native.wave64 { 64 } else { 32 }
    }

    fn lane_index(&mut self) -> V {
        if self.s.mesh.is_some() {
            // The console's lane: mesh code reads no other lanes, so host
            // waves need not match the console's.
            let f = self.mesh_thread();
            let m = self.s.m.i32(self.wave() - 1);
            return self.s.m.bin(self.s.entry, Bin::And, f, m);
        }
        self.s.op(
            self.cur,
            "waveGetLaneIndex",
            Attr::ReadOnly,
            self.s.t.i32,
            111,
            &[],
        )
    }

    /// `x` of lane `src` (in this lane's quad) through quad reads, whose
    /// lane must be a constant.
    /// Whether a read of another lane of this lane's quad must reach helper
    /// lanes: in a pixel shader, always. At a triangle's edge the quad's
    /// other pixels are helpers, which only quad reads see; read lanes give
    /// 0 from them, so a derivative taken by hand was the whole value there
    /// and edges showed as lines on car paint, glass and skin (belobug
    /// 094ea1a).
    fn helpers_read(&self, quad: bool) -> bool {
        quad && self.s.pixel
    }

    /// `v_readfirstlane_b32`'s result `first` of `own` in a pixel shader:
    /// a helper lane takes its own value instead (upstream 0601955).
    ///
    /// On the console, whole-quad mode puts helper lanes in EXEC, so a
    /// waterfall loop (read the first lane's value, run the lanes with that
    /// value, take them out of EXEC) serves helper lanes too. On the host,
    /// wave operations leave helper lanes out: once only helper lanes are
    /// left in such a loop, `WaveReadLaneFirst` reads no lane, no lane
    /// matches, and the loop runs to its limit in every such lane, with
    /// whatever descriptor the read gave. With its own value a helper lane
    /// matches in the first pass and leaves; what it computes only feeds
    /// derivatives, and its stores are dropped.
    fn helper_reads_own(&mut self, own: V, first: V) -> V {
        if !self.s.pixel || !super::shader_helper_own() {
            return first;
        }
        let c = self.cur;
        let helper = self
            .s
            .op(c, "isHelperLane.i1", Attr::ReadOnly, self.s.t.i1, 221, &[]);
        self.s.m.select(c, helper, own, first)
    }

    /// `x` of the quad lane named by `pattern[q]` for quad lane `q in 0..4`,
    /// using DXIL SM 6.6 quad operations so pixel-shader helper lanes participate
    /// (RDNA 2 ISA §6.9 / §12.4 / §12.13.1 / §13.3.9; Belobug 03629f3f).
    /// Computes `src` lazily only for general patterns that fall back to [`Self::quad_pick`].
    fn quad_read(&mut self, x: V, src: impl FnOnce(&mut Self) -> V, pattern: [u32; 4]) -> V {
        #[cfg(test)]
        {
            self.s.quad_reads += 1;
        }
        let p = pattern.map(|k| k & 3);
        if p == [0, 1, 2, 3] {
            return x;
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        if p.iter().all(|&k| k == p[0]) {
            self.s.flags |= flags::WAVE_OPS;
            let k = self.s.m.i32(p[0]);
            return self
                .s
                .op(c, "quadReadLaneAt.i32", Attr::NoUnwind, i32t, 122, &[x, k]);
        }
        // QuadOpKind: 0 ReadAcrossX (lane ^ 1), 1 ReadAcrossY (^ 2), 2 ReadAcrossDiagonal (^ 3).
        for (kind, flip) in [(0u8, 1u32), (1, 2), (2, 3)] {
            if (0..4).all(|q| p[q as usize] == q ^ flip) {
                self.s.flags |= flags::WAVE_OPS;
                let k = self.s.m.i8(kind);
                return self
                    .s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, k]);
            }
        }
        let src = src(self);
        self.quad_pick(x, src)
    }

    fn quad_pick(&mut self, x: V, src: V) -> V {
        self.s.flags |= flags::WAVE_OPS;
        let c = self.cur;
        let three = self.s.m.i32(3);
        let q = self.s.m.bin(c, Bin::And, src, three);
        let mut r = x;
        for n in 0..4 {
            let kn = self.s.m.i32(n);
            let read = self.s.op(
                c,
                "quadReadLaneAt.i32",
                Attr::NoUnwind,
                self.s.t.i32,
                122,
                &[x, kn],
            );
            let is = self.s.m.cmp(c, pred::EQ, q, kn);
            r = self.s.m.select(c, is, read, r);
        }
        r
    }

    /// `x` in the first lane of this host wave where `guard` holds, and whether it has such a
    /// lane: the console reads the first lane of EXEC, and a lane that got here with EXEC clear
    /// (a guard, not a branch) is not one. With none, `x` of the wave's first lane here.
    fn first_lane(&mut self, x: V, guard: Option<V>) -> (V, V) {
        let c = self.cur;
        let i32t = self.s.t.i32;
        self.s.flags |= flags::WAVE_OPS;
        let first = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[x]);
        let Some(g) = guard else {
            return (first, self.s.m.bool(true));
        };
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[g]);
        let (lo, hi) = (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1));
        let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
        // FirstbitLo (dx.op 32): the lowest set bit
        let flo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo]);
        let fhi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi]);
        let fhi = self.s.m.bin(c, Bin::Add, fhi, k32);
        let in_lo = self.s.m.cmp(c, pred::NE, lo, z);
        let in_hi = self.s.m.cmp(c, pred::NE, hi, z);
        let any = self.s.m.bin(c, Bin::Or, in_lo, in_hi);
        let lane = self.s.m.select(c, in_lo, flo, fhi);
        // no lane in EXEC: read this lane (one that is here); the read is not used
        let me = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let lane = self.s.m.select(c, any, lane, me);
        let at = self.read_lane(x, lane);
        (self.s.m.select(c, any, at, first), any)
    }

    fn read_lane(&mut self, x: V, lane: V) -> V {
        self.s.op(
            self.cur,
            "waveReadLaneAt.i32",
            Attr::NoUnwind,
            self.s.t.i32,
            117,
            &[x, lane],
        )
    }

    /// The float value of a register value.
    fn float_of(&mut self, v: Value) -> Result<V, Why> {
        if let Some(&f) = self.floats.get(&v) {
            return Ok(f);
        }
        let x = self.i32_of(v)?;
        Ok(self.as_float(x))
    }

    /// The values of VGPRs `reg..reg + n` as `inst` reads them.
    fn vgprs(&mut self, inst: &Inst, op: &Operand, n: u8) -> Result<Vec<V>, Why> {
        let Operand::Vector { reg, .. } = *op else {
            return Err("a vector operand");
        };
        (0..n)
            .map(|k| {
                let v = inst.read(Reg::V(reg + u16::from(k))).ok_or("an unread operand")?;
                self.i32_of(v)
            })
            .collect()
    }

    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        // Lanes past a DispatchX count neither read nor write LDS; a
        // swizzle or permute moves registers only, under its own guard.
        let guard = if inst.name() == "ds_swizzle_b32" || inst.name().contains("permute") {
            self.guard(b, i)?
        } else {
            self.effect_guard(b, i)?
        };
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            // RDNA 2 ISA §12.13.1: `0x8000 <= offset < 0xC000` is quad permute mode;
            // `offset < 0x8000` is 32-lane bitmask mode (quad-local when bits 4:2 are
            // preserved); `>= 0xC000` are 32-lane rotate/FFT modes.
            let quad_read_on = super::shader_quad_read();
            let quad_mode = if quad_read_on {
                offset & 0xC000 == 0x8000
            } else {
                offset & 0x8000 != 0
            };
            let quad = quad_mode
                || (offset & 0x8000 == 0
                    && offset & 0x1C == 0x1C
                    && offset & 0x380 == 0
                    && offset >> 10 & 0x1F < 4);
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let swizzle_src = |l: &mut Self| -> V {
                let lane = l.lane_index();
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                if offset & 0x8000 != 0 {
                    let (three, one) = (k(l, 3), k(l, 1));
                    let sel = l.s.m.bin(c, Bin::And, lane, three);
                    let sh = l.s.m.bin(c, Bin::Shl, sel, one);
                    let pattern = k(l, offset & 0xFF);
                    let pick = l.s.m.bin(c, Bin::LShr, pattern, sh);
                    let pick = l.s.m.bin(c, Bin::And, pick, three);
                    let not3 = k(l, !3);
                    let base = l.s.m.bin(c, Bin::And, lane, not3);
                    l.s.m.bin(c, Bin::Or, base, pick)
                } else {
                    let and = k(l, offset & 0x1F | !0x1F);
                    let or = k(l, offset >> 5 & 0x1F);
                    let xor = k(l, offset >> 10 & 0x1F);
                    let t = l.s.m.bin(c, Bin::And, lane, and);
                    let t = l.s.m.bin(c, Bin::Or, t, or);
                    l.s.m.bin(c, Bin::Xor, t, xor)
                }
            };
            let r = if (mesh_quad || self.helpers_read(quad)) && quad_read_on {
                let pattern = if quad_mode {
                    [0, 1, 2, 3].map(|q| (offset >> (2 * q)) & 3)
                } else {
                    let (and, or, xor) = (offset & 0x1F, (offset >> 5) & 0x1F, (offset >> 10) & 0x1F);
                    [0, 1, 2, 3].map(|q| ((q & and) | or) ^ xor)
                };
                self.quad_read(x, swizzle_src, pattern)
            } else if mesh_quad || self.helpers_read(quad) {
                let src = swizzle_src(self);
                self.quad_pick(x, src)
            } else {
                let src = swizzle_src(self);
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4;
            // a source lane outside EXEC gives 0. (The title's checkerboard
            // shadow-mask generators read their neighbours' samples with it;
            // without them every shadowed light was multiplied by an empty mask.)
            self.cross_lane(false)?;
            let bpermute_half = super::shader_bpermute_half();
            if !bpermute_half && self.exchange.as_ref().is_some_and(|e| !e.1) {
                // a console wave of 64 run as two host waves: the lane named
                // may be in the other one
                return Err("a lane permute across two host waves");
            }
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let r = if bpermute_half {
                // RDNA 2 ISA §10.4.4 ("LDS Lane-permute Ops", pp. 96-97): wave64
                // permutes each 32-lane half independently (bits [6:2] select
                // lane 0..31 within the caller's own half); reading a disabled
                // lane (by guard or divergent branch) returns 0. On a 32-lane
                // host wave (wave32, wave64-on-warp32 two-wave, or paired),
                // `s.wave_size == Some(32)` and each host wave is already one half.
                let k31 = self.s.m.i32(31);
                let within_half = self.s.m.bin(c, Bin::And, src, k31);
                let host_wave64 = self.s.wave_size.unwrap_or_else(|| self.wave()) == 64;
                let (src_lane, half_hi) = if host_wave64 {
                    let me = self.lane_index();
                    let k32 = self.s.m.i32(32);
                    let half = self.s.m.bin(c, Bin::And, me, k32);
                    let z = self.s.m.i32(0);
                    let hi = self.s.m.cmp(c, pred::NE, half, z);
                    (self.s.m.bin(c, Bin::Or, half, within_half), Some(hi))
                } else {
                    (within_half, None)
                };
                let read = self.read_lane(x, src_lane);
                let on = guard.unwrap_or_else(|| self.s.m.bool(true));
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let ballot = self
                    .s
                    .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
                let mask = if let Some(hi) = half_hi {
                    let lo_m = self.s.m.extract(c, ballot, 0);
                    let hi_m = self.s.m.extract(c, ballot, 1);
                    self.s.m.select(c, hi, hi_m, lo_m)
                } else {
                    self.s.m.extract(c, ballot, 0)
                };
                let shifted = self.s.m.bin(c, Bin::LShr, mask, within_half);
                let one = self.s.m.i32(1);
                let bit = self.s.m.bin(c, Bin::And, shifted, one);
                let z = self.s.m.i32(0);
                let active = self.s.m.cmp(c, pred::NE, bit, z);
                self.s.m.select(c, active, read, z)
            } else {
                let last = self.s.m.i32(self.wave() - 1);
                let src = self.s.m.bin(c, Bin::And, src, last);
                let x = match guard {
                    Some(g) => {
                        let z = self.s.m.i32(0);
                        self.s.m.select(c, g, x, z)
                    }
                    None => x,
                };
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // shortcut: LDS addresses are taken as dword-aligned and in bounds
        // (out-of-bounds console accesses read 0 and drop writes).
        let dword = |l: &mut Self, bytes: u32| -> V {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let lds = l.s.lds();
            l.s.m.element(c, lds, index)
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let p = dword(self, offset);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w = self.s.m.load(c, p);
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Clear, then set: two atomics, so lanes writing other
                // bytes of the dword keep theirs.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, m, ones);
                use super::bitcode::Rmw;
                let at = self.begin_guarded(guard);
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let p = dword(self, off + 4 * k);
                    let x = self.s.m.load(self.cur, p);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            let at = self.begin_guarded(guard);
            for (off, x) in stores {
                let p = dword(self, off);
                self.s.m.store(self.cur, p, x);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" | "max_f32" | "min_f32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let p = dword(self, offset);
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(guard);
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, outside)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let at = self.begin_guarded(guard);
        // A subtraction of a value that is no constant, as `ds_add` of its negation (HLSL's
        // `InterlockedAdd(shared, -x)`) or as `ds_sub`, is a compare-exchange loop: NVIDIA's
        // compiler refuses `atomicrmw add` of `0 - x` and `atomicrmw sub` on group-shared
        // memory, the whole pipeline failing with E_OUTOFMEMORY (RTX 5090, driver of
        // 2026-11; DXC's own `InterlockedAdd(g, -x)` fails the same way, `InterlockedAdd(g,
        // x)`, `(g, 5 - x)` and `(g, -5)` do not). The title's `weatherParticle:
        // CS_BeginUpdate` hands its particles out so (`v_sub_nc_u32 v1, 0, v1;
        // ds_add_rtn_u32`) and got no pipeline.
        let take = match rmw {
            Some(Rmw::Add) => self.s.m.negation_of(v0),
            Some(Rmw::Sub) if !matches!(v0, V::Const(_)) => Some(v0),
            _ => None,
        };
        let r = match rmw {
            _ if let Some(x) = take => self.lds_rmw_loop(p, |l, old| l.s.m.bin(l.cur, Bin::Sub, old, x)),
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        self.lds_rmw_loop(p, |l, old| l.lds_float_pick(old, data, max))
    }

    /// A read-modify-write of the LDS dword at `p` as a compare-exchange loop: `new` gives,
    /// in the loop's one block, what is written over the old value; the old value returns.
    fn lds_rmw_loop(&mut self, p: V, new: impl FnOnce(&mut Self, V) -> V) -> V {
        let pre = self.cur;
        let init = self.s.m.load(pre, p);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = new(self, old);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        let name = inst.name();
        self.local_ok = name.starts_with("s_bcnt1_i32_")
            || name.starts_with("s_ff1_i32_")
            || name.starts_with("v_mbcnt_");
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                name.starts_with("s_bcnt1_i32_")
                    || name.starts_with("s_ff1_i32_")
                    || name.starts_with("v_mbcnt_")
                    || matches!(
                        name,
                        "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64"
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !name.starts_with("global_load_")
            || name.contains("store")
            || name.contains("atomic")
            || name == "s_barrier"
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        if self.split_lds
            && matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_swizzle") || name.contains("permute"))
            && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b])
            && self
                .split_lds_barriers
                .as_ref()
                .is_none_or(|set| set.contains(&(b, i)))
        {
            // the two host waves of a console wave meet before each LDS access: what the other
            // half wrote is visible, and what it still reads is not overwritten
            let mode = self.s.m.i32(meeting_mode());
            let void = self.s.t.void;
            self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
        }
        // The structure builder's threads take turns through atomics (a tree
        // built from its leaves up): what one wrote before its atomic is
        // seen by the thread that comes after it. The console's program
        // waits for its writes there, and those waits are not in the code
        // here (`VICTORY_BVH_FENCES=1`; victory-nv-lite 222f0be4, after
        // beloooo's 72e748ea, VIctory-Belobug-AMD).
        let ordered = (name.starts_with("buffer_atomic") || name.starts_with("global_atomic"))
            && crate::spill::is_spilled(self.x.native)
            && super::builder_fences();
        if ordered {
            self.memory_fence();
        }
        let r = match &inst.fields {
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { .. } if name == "s_barrier" && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if name == "s_barrier" => {
                // Thread-group sync with a shared-memory fence, and a UAV
                // fence when UAV writes can reach this barrier and UAV accesses
                // follow it (or globally when `VICTORY_SHADER_SCOPED_BARRIER=0`).
                let needs_uav = match &self.uav_barriers {
                    Some(sites) => sites.contains(&(b, i)),
                    None => self.writes_uavs,
                };
                let mut mode = if needs_uav { 1 | 2 | 8 } else { 1 | 8 };
                // Without the wait for the group (bit 0) where not every
                // lane arrives, or where the switch says so.
                let waits = match super::group_sync() {
                    0 => false,
                    1 => !self.fence_only.contains(&b),
                    _ => true,
                };
                if !waits {
                    mode &= !1;
                }
                let mode = self.s.m.i32(mode);
                let void = self.s.t.void;
                self.s
                    .op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
                Ok(())
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if name.starts_with("v_interp_") => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self
                    .bvh(inst, b, i)
                    .map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        if ordered && r.is_ok() {
            self.memory_fence();
        }
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                for &(_, v) in &inst.writes {
                    self.vals.insert(v, Val::Missing(why));
                }
                Ok(())
            }
        }
    }

    /// Instruction `i` of IR block `b` in the paired form ([`with_paired_lanes`]), for both
    /// console lanes of the thread: what a lane does is lowered for the lower lane, then for
    /// the upper one, which keeps the console's order of the wave's instructions; scalar
    /// control (the title's barrier) and scalar memory writes once; a read of other lanes once
    /// with what both lanes hold ([`Self::paired_cross`]). An LDS access that follows another
    /// gets a fence first unless both read: what one lane wrote (or still read) must not move
    /// past another lane's access the console made after it.
    fn paired_inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let name = inst.name();
        let once = matches!(inst.fields, Fields::Sopp { .. })
            || matches!(inst.fields, Fields::Smem { .. })
                && (name.contains("store") || name.contains("atomic"));
        if once {
            self.inst(b, i)?;
            self.mirror(inst);
            return Ok(());
        }
        let cross = match name {
            "v_readlane_b32" => true,
            // Under RDNA 2 §10.4.4 half-wave semantics, `ds_bpermute_b32` stays inside
            // each 32-lane half, so paired mode runs `self.inst` per half independently.
            "ds_bpermute_b32" => !super::shader_bpermute_half(),
            // (not a waterfall loop's read, the lane's own dword: `Self::valu`)
            "v_readfirstlane_b32" => {
                !inst.writes.first().is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1))
            }
            _ => false,
        };
        if cross {
            if let Err(why) = self.paired_cross(inst, b, i) {
                for &(_, w) in &inst.writes {
                    self.put_lanes(w, Val::Missing(why), Val::Missing(why));
                }
            }
            return Ok(());
        }
        if matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute")
        {
            let write = !name.starts_with("ds_read");
            if write || self.lds_last != Some(false) {
                // The fence keeps one thread's accesses in order; it does not wait for the
                // others. They run in step only while nothing has taken them apart: past a
                // branch (a guarded write is one: the threads outside its guard skip it), a
                // thread may reach this access before another has made its earlier one, which
                // the console's wave never does. Then the group meets (it is one host wave
                // whose threads all come here: `paired_sync`).
                let meet = self.paired_sync && self.lds_synced_at != Some(self.cur);
                let mode = if meet { meeting_mode() } else { 8 };
                if meet && mode & 1 != 0 {
                    self.lds_synced_at = Some(self.cur);
                }
                let (mode, void) = (self.s.m.i32(mode), self.s.t.void);
                self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
            }
            self.lds_last = Some(write);
        }
        self.inst(b, i)?;
        self.swap_lanes();
        let r = self.inst(b, i);
        self.swap_lanes();
        r
    }

    /// The paired form: what `inst` wrote in the lane being lowered, for the other lane too (a
    /// scalar result, the same in both).
    fn mirror(&mut self, inst: &Inst) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        for &(_, w) in &inst.writes {
            if let Some(&v) = self.vals.get(&w) {
                t.vals.insert(w, v);
            }
        }
    }

    /// The paired form: an instruction that reads other lanes of the console wave, any of its
    /// 64: `v_readlane_b32` and `v_readfirstlane_b32` (scalar results, the same in both lanes of
    /// the thread) and `ds_bpermute_b32`. Lane n and lane n + 32 are the lower and the upper
    /// lane of host lane n.
    fn paired_cross(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.cross_lane(false)?;
        let c = self.cur;
        let (k31, k32, z) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(0));
        // a lane's value from the lower or upper value of the host lane `at` (of 0..63)
        let pick = |l: &mut Self, lo: V, hi: V, at: V| {
            let host = l.s.m.bin(c, Bin::And, at, k31);
            let upper = l.s.m.bin(c, Bin::And, at, k32);
            let upper = l.s.m.cmp(c, pred::NE, upper, z);
            let (lo, hi) = (l.read_lane(lo, host), l.read_lane(hi, host));
            l.s.m.select(c, upper, hi, lo)
        };
        match inst.name() {
            "v_readlane_b32" => {
                // the lane: a scalar or a constant
                let lane = self.src(inst, 1)?;
                let [lo, hi] = self.both(|l| l.src(inst, 0))?;
                let r = pick(self, lo, hi, lane);
                self.write_i(inst, r, None)?;
            }
            "v_readfirstlane_b32" => {
                let [(lo, in_lo), (hi, in_hi)] = self.both(|l| {
                    let x = l.src(inst, 0)?;
                    let guard = l.guard(b, i)?;
                    Ok(l.first_lane(x, guard))
                })?;
                // the first lane in EXEC is a lower one if there is one; with none, lane 0
                let hi = self.s.m.select(c, in_hi, hi, lo);
                let r = self.s.m.select(c, in_lo, lo, hi);
                self.write_i(inst, r, None)?;
            }
            _ => {
                // `ds_bpermute_b32`: each lane reads the lane its address names, which gives
                // its data, or 0 outside EXEC
                let Fields::Ds {
                    dst: Some(Operand::Vector { reg, .. }),
                    addr: Some(addr),
                    data,
                    offset0,
                    offset1,
                    ..
                } = &inst.fields
                else {
                    return Err("a permute's operands");
                };
                let data = data.first().ok_or("a permute source")?;
                let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
                let [(from_lo, x_lo, g_lo), (from_hi, x_hi, g_hi)] = self.both(|l| {
                    let at = l.vgprs(inst, addr, 1)?[0];
                    let x = l.vgprs(inst, data, 1)?[0];
                    let guard = l.guard(b, i)?;
                    let (o, two) = (l.s.m.i32(offset), l.s.m.i32(2));
                    let at = l.s.m.bin(c, Bin::Add, at, o);
                    let from = l.s.m.bin(c, Bin::LShr, at, two);
                    let x = match guard {
                        Some(g) => l.s.m.select(c, g, x, z),
                        None => x,
                    };
                    Ok((from, x, guard))
                })?;
                let read = [pick(self, x_lo, x_hi, from_lo), pick(self, x_lo, x_hi, from_hi)];
                let guards = [g_lo, g_hi];
                let reg = *reg;
                self.both(|l| {
                    let n = usize::from(l.upper);
                    l.write(inst, Reg::V(reg), read[n], guards[n]);
                    Ok(())
                })?;
                return Ok(());
            }
        }
        self.mirror(inst);
        Ok(())
    }

    /// Writes to buffers made before are seen, by every group, before those
    /// made after (a UAV fence, no group sync; victory-nv-lite 222f0be4).
    fn memory_fence(&mut self) {
        let (mode, void) = (self.s.m.i32(2), self.s.t.void);
        self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// The two host waves of a console wave meet (a group barrier with a shared-memory
    /// fence): LDS writes before are seen by reads after.
    fn lds_meeting(&mut self) {
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Whether `v` is a register no program reads as a number: a descriptor dword without
    /// a host value ([`Self::stale`]), a lane mask's dword (outside compute, where a ballot
    /// gives the mask as data), or a join of only such values. Compiled code joins numbers
    /// with numbers: where one of these meets numbers at a join, the register is dead on
    /// that path (a variable set in one arm of a branch, its use behind a flag kept in a
    /// VGPR).
    fn dead(&self, v: Value, seen: &mut Vec<Value>) -> bool {
        if self.stale.contains(&v) {
            return true;
        }
        let st = self.x.st;
        if self.mask_data != MaskData::Console
            && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
        {
            return true;
        }
        let Some(&(b, i)) = self.phi_at.get(&v) else {
            return false;
        };
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        self.x.p.blocks[b].phis[i]
            .args
            .iter()
            .all(|&a| self.dead(a, seen))
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let writer = |v: Value| -> Option<&'a Inst> {
            let b = *self.def_block.get(&v)?;
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.writes.iter().any(|w| w.1 == v))
        };
        let scalar = |i: &Inst, op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL && code != EXEC => i.read(Reg::S(code)),
            _ => None,
        };
        if !inst.name().starts_with("s_bcnt1_i32_") {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let Some(xor) = src.first().and_then(|o| scalar(inst, o)).and_then(writer) else {
            return false;
        };
        let Fields::Sop { src, .. } = &xor.fields else {
            return false;
        };
        if !matches!(xor.name(), "s_xor_b64" | "s_xor_b32")
            || !src
                .iter()
                .any(|o| matches!(o, Operand::Scalar { code: EXEC, .. }))
        {
            return false;
        }
        let Some(cmp) = src.iter().find_map(|o| scalar(xor, o)).and_then(writer) else {
            return false;
        };
        let Fields::Valu(f) = &cmp.fields else {
            return false;
        };
        if !matches!(cmp.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32") || f.sdwa.is_some() || f.dpp.is_some() {
            return false;
        }
        let lanes = f.src.iter().find_map(|o| match *o {
            Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
            _ => None,
        });
        let first = f.src.iter().find_map(|o| scalar(cmp, o)).and_then(writer);
        lanes.is_some()
            && first.is_some_and(|fl| {
                fl.name() == "v_readfirstlane_b32"
                    && matches!(&fl.fields, Fields::Valu(g)
                        if matches!(g.src.first(), Some(&Operand::Vector { reg, .. })
                            if fl.read(Reg::V(reg)) == lanes))
            })
    }

    fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

    fn sop(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Sop { dst, src, imm } = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let scc = inst.write(Reg::Scc);
        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let lo = dst_code.and_then(|c| inst.write(Reg::S(c)));
        if inst.write(Reg::S(EXEC)).is_some() || self.is_mask(lo) {
            return Err(LANE_MASK);
        }
        if matches!(
            name,
            "s_setreg_imm32_b32" | "s_setreg_b32" | "s_swappc_b64" | "s_version"
        ) || name.starts_with("s_waitcnt")
        {
            // shortcut: the float MODE register is not modelled; s_swappc_b64 is the
            // vertex fetch call, whose results arrive as inputs.
            return Err("a register the emitter does not model");
        }
        if name == "s_getpc_b64" {
            // The address of the next instruction is no number the host has: tables in
            // the code are read by their tracked address. As a number the counter is
            // that instruction's offset in the code, so an address paths join before
            // one load is the byte in the code, whichever table each path took
            // (resource tracking gives such a join as the computed term, with no base).
            let z = self.s.m.i32(0);
            let at = self.s.m.i32(inst.machine.offset as u32 + 4);
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            self.set(lo, Val::I32(at));
            self.set(hi, Val::I32(z));
            return Ok(());
        }
        let c = self.cur;
        let src32 = |l: &mut Self, k: usize| -> Result<V, Why> {
            // SOPK arithmetic reads its destination as the first source.
            if k == 0 && matches!(name, "s_addk_i32" | "s_mulk_i32") {
                let d = dst.as_ref().ok_or("a missing operand")?;
                return l.operand(inst, d);
            }
            let op = src.get(k).ok_or("a missing operand")?;
            l.operand(inst, op)
        };
        let sext16 = |l: &mut Self| l.s.m.i32(i32::from(imm.unwrap_or(0) as i16) as u32);
        // Dword `h` of 64-bit source `k` (inline constants sign-extend).
        let half = |l: &mut Self, k: usize, h: u8| -> Result<V, Why> {
            match src.get(k) {
                Some(&Operand::Scalar { code, .. }) if code != NULL => {
                    let v = inst.read(Reg::S(code + h)).ok_or("an unread operand")?;
                    l.i32_of(v)
                }
                Some(op) if h == 0 => l.operand(inst, op),
                Some(Operand::Const(k)) => {
                    let x = crate::resource::inline(*k).ok_or("a special operand")?;
                    Ok(l.s.m.i32(if (x as i32) < 0 { u32::MAX } else { 0 }))
                }
                _ => Ok(l.s.m.i32(0)),
            }
        };
        if let Some(op) = name.strip_prefix("s_bitcmp") {
            // SCC is whether bit src1 (mod 32, or mod 64 for the 64-bit form)
            // of src0 is clear (bitcmp0) or set (bitcmp1).
            let (bit, k31) = (src32(self, 1)?, self.s.m.i32(31));
            let idx = self.s.m.bin(c, Bin::And, bit, k31);
            let word = if op.ends_with("_b64") {
                let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                let k32 = self.s.m.i32(32);
                let upper = self.s.m.bin(c, Bin::And, bit, k32);
                let z = self.s.m.i32(0);
                let upper = self.s.m.cmp(c, pred::NE, upper, z);
                self.s.m.select(c, upper, b, a)
            } else {
                src32(self, 0)?
            };
            let shifted = self.s.m.bin(c, Bin::LShr, word, idx);
            let one = self.s.m.i32(1);
            let tested = self.s.m.bin(c, Bin::And, shifted, one);
            let want = self.s.m.i32(u32::from(op.starts_with('1')));
            let r = self.s.m.cmp(c, pred::EQ, tested, want);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").filter(|o| o.ends_with("_u64")) {
            // eq and lg only: both dwords.
            let mut r = None;
            for h in 0..2 {
                let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                let e = self.s.m.cmp(c, pred::EQ, a, b);
                r = Some(match r {
                    Some(x) => self.s.m.bin(c, Bin::And, x, e),
                    None => e,
                });
            }
            let mut r = r.expect("two dwords");
            if op.starts_with("lg") {
                let t = self.s.m.bool(true);
                r = self.s.m.bin(c, Bin::Xor, r, t);
            }
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("s_cmp_").or(name.strip_prefix("s_cmpk_")) {
            let (a, b) = if name.starts_with("s_cmpk_") {
                let b = if op.ends_with("_i32") {
                    sext16(self)
                } else {
                    self.s.m.i32(u32::from(imm.unwrap_or(0)))
                };
                (src32(self, 0)?, b)
            } else {
                if op.ends_with("64") {
                    return Err("a 64-bit scalar compare");
                }
                (src32(self, 0)?, src32(self, 1)?)
            };
            let signed = op.ends_with("_i32");
            let p = match &op[..2] {
                "eq" => pred::EQ,
                "lg" => pred::NE,
                "gt" if signed => pred::SGT,
                "ge" if signed => pred::SGE,
                "lt" if signed => pred::SLT,
                "le" if signed => pred::SLE,
                "gt" => pred::IUGT,
                "ge" => pred::IUGE,
                "lt" => pred::IULT,
                "le" => pred::IULE,
                _ => return Err("a scalar compare"),
            };
            let r = self.s.m.cmp(c, p, a, b);
            self.set(scc, Val::Bit(r));
            return Ok(());
        }
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64");
        if wide {
            let hi = dst_code.and_then(|c| inst.write(Reg::S(c + 1)));
            let nonzero = |l: &mut Self, a: V, b: V| {
                let o = l.s.m.bin(c, Bin::Or, a, b);
                let z = l.s.m.i32(0);
                l.s.m.cmp(c, pred::NE, o, z)
            };
            return match name {
                "s_bcnt1_i32_b64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let na = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[a]);
                    let nb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[b]);
                    let r = self.s.m.bin(c, Bin::Add, na, nb);
                    self.set(lo, Val::I32(r));
                    let z = self.s.m.i32(0);
                    let s = self.s.m.cmp(c, pred::NE, r, z);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_ff1_i32_b64" => {
                    // The lowest set bit; -1 for none (as DXIL's first bit low).
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let i32t = self.s.t.i32;
                    let fa = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[a]);
                    let fb = self
                        .s
                        .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[b]);
                    let (z, k32) = (self.s.m.i32(0), self.s.m.i32(32));
                    let fb32 = self.s.m.bin(c, Bin::Add, fb, k32);
                    let none = self.s.m.cmp(c, pred::EQ, b, z);
                    let fb = self.s.m.select(c, none, fb, fb32);
                    let low = self.s.m.cmp(c, pred::NE, a, z);
                    let r = self.s.m.select(c, low, fa, fb);
                    self.set(lo, Val::I32(r));
                    Ok(())
                }
                "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" | "s_not_b64" => {
                    let ones = self.s.m.i32(u32::MAX);
                    let mut r = Vec::new();
                    for h in 0..2u8 {
                        let a = half(self, 0, h)?;
                        let x = if name == "s_not_b64" {
                            self.s.m.bin(c, Bin::Xor, a, ones)
                        } else {
                            let mut b = half(self, 1, h)?;
                            if name.contains("n2") {
                                b = self.s.m.bin(c, Bin::Xor, b, ones);
                            }
                            let op = match &name[2..5] {
                                "and" | "nan" => Bin::And,
                                "or_" | "orn" | "nor" => Bin::Or,
                                _ => Bin::Xor,
                            };
                            let x = self.s.m.bin(c, op, a, b);
                            if matches!(name, "s_nand_b64" | "s_nor_b64" | "s_xnor_b64") {
                                self.s.m.bin(c, Bin::Xor, x, ones)
                            } else {
                                x
                            }
                        };
                        r.push(x);
                    }
                    self.set(lo, Val::I32(r[0]));
                    self.set(hi, Val::I32(r[1]));
                    let s = nonzero(self, r[0], r[1]);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                    let (a, b) = (half(self, 0, 0)?, half(self, 0, 1)?);
                    let n = src32(self, 1)?;
                    let i64t = self.s.m.int(64);
                    self.s.flags |= flags::INT64;
                    let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                    let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                    let k32 = self.s.m.int_const(i64t, 32);
                    let b = self.s.m.bin(c, Bin::Shl, b, k32);
                    let x = self.s.m.bin(c, Bin::Or, a, b);
                    let k63 = self.s.m.i32(63);
                    let n = self.s.m.bin(c, Bin::And, n, k63);
                    let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                    let op = match name {
                        "s_lshl_b64" => Bin::Shl,
                        "s_lshr_b64" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    let r = self.s.m.bin(c, op, x, n);
                    let rl = self.s.m.cast(c, Cast::Trunc, r, self.s.t.i32);
                    let rh = self.s.m.bin(c, Bin::LShr, r, k32);
                    let rh = self.s.m.cast(c, Cast::Trunc, rh, self.s.t.i32);
                    self.set(lo, Val::I32(rl));
                    self.set(hi, Val::I32(rh));
                    let s = nonzero(self, rl, rh);
                    self.set(scc, Val::Bit(s));
                    Ok(())
                }
                "s_mov_b64" => {
                    // Each half by itself: two numbers that travel as a pair (two scalars
                    // parked in neighbouring VGPR lanes, say) need not both have a value.
                    for (h, v) in [(0, lo), (1, hi)] {
                        let val = match half(self, 0, h) {
                            Ok(a) => Val::I32(a),
                            Err(why) => Val::Missing(why),
                        };
                        self.set(v, val);
                    }
                    Ok(())
                }
                "s_cselect_b64" => {
                    let cond = self.scc_in(inst)?;
                    for (h, v) in [(0, lo), (1, hi)] {
                        let (a, b) = (half(self, 0, h)?, half(self, 1, h)?);
                        let r = self.s.m.select(c, cond, a, b);
                        self.set(v, Val::I32(r));
                    }
                    Ok(())
                }
                _ => Err(name),
            };
        }
        let m = &mut self.s.m;
        let _ = m;
        let (r, carry): (V, Option<V>) = match name {
            "s_mov_b32" => (src32(self, 0)?, None),
            "s_movk_i32" => (sext16(self), None),
            "s_cselect_b32" => {
                let cond = self.scc_in(inst)?;
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.s.m.select(c, cond, a, b), None)
            }
            "s_brev_b32" => {
                let a = src32(self, 0)?;
                let r = self
                    .s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a]);
                (r, None)
            }
            "s_not_b32" => {
                let a = src32(self, 0)?;
                let ones = self.s.m.i32(u32::MAX);
                (self.s.m.bin(c, Bin::Xor, a, ones), None)
            }
            "s_add_u32" | "s_add_i32" | "s_addk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_addk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                let r = self.s.m.bin(c, Bin::Add, a, b);
                let carry = if name == "s_add_u32" {
                    Some(self.s.m.cmp(c, pred::IULT, r, a))
                } else {
                    None
                };
                (r, carry)
            }
            "s_sub_u32" | "s_sub_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let r = self.s.m.bin(c, Bin::Sub, a, b);
                let carry = (name == "s_sub_u32").then(|| self.s.m.cmp(c, pred::IULT, a, b));
                (r, carry)
            }
            "s_addc_u32" | "s_subb_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let cin = self.scc_in(inst)?;
                let (r, carry) = self.add_sub_carry(c, name == "s_addc_u32", a, b, Some(cin));
                (r, Some(carry))
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let a = src32(self, 0)?;
                let b = if name == "s_mulk_i32" {
                    sext16(self)
                } else {
                    src32(self, 1)?
                };
                (self.s.m.bin(c, Bin::Mul, a, b), None)
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                (self.mul_hi(a, b, name.ends_with("i32")), None)
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                // The first bit from the top (differing from the sign for
                // the signed form), -1 for none: DXIL's first-bit-high.
                let a = src32(self, 0)?;
                let op = if name == "s_flbit_i32_b32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_ff1_i32_b32" | "s_bcnt1_i32_b32" => {
                // First set bit (-1 for zero, as DXIL's), or the bit count.
                let a = src32(self, 0)?;
                let op = if name == "s_ff1_i32_b32" { 32 } else { 31 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                (r, None)
            }
            "s_bfe_u32" | "s_bfe_i32" => {
                // src1: offset in bits 0-4, width in bits 16-22.
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (k16, k127) = (self.s.m.i32(16), self.s.m.i32(0x7F));
                let w = self.s.m.bin(c, Bin::LShr, b, k16);
                let w = self.s.m.bin(c, Bin::And, w, k127);
                (self.bfe(a, b, w, name == "s_bfe_i32"), None)
            }
            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" => {
                let (a, mut b) = (src32(self, 0)?, src32(self, 1)?);
                let ones = self.s.m.i32(u32::MAX);
                if name.contains("n2") {
                    b = self.s.m.bin(c, Bin::Xor, b, ones);
                }
                let op = match &name[2..5] {
                    "and" | "nan" => Bin::And,
                    "or_" | "orn" | "nor" => Bin::Or,
                    _ => Bin::Xor,
                };
                let mut r = self.s.m.bin(c, op, a, b);
                if matches!(name, "s_nand_b32" | "s_nor_b32" | "s_xnor_b32") {
                    r = self.s.m.bin(c, Bin::Xor, r, ones);
                }
                (r, None)
            }
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let op = match name {
                    "s_lshl_b32" => Bin::Shl,
                    "s_lshr_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                (self.s.m.bin(c, op, a, b), None)
            }
            // Low or high halves of two dwords packed: s0's in bits 0-15.
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xffff));
                let a = if name == "s_pack_hh_b32_b16" { self.s.m.bin(c, Bin::LShr, a, k16) } else { a };
                let a = self.s.m.bin(c, Bin::And, a, low);
                let b = if name == "s_pack_ll_b32_b16" {
                    self.s.m.bin(c, Bin::Shl, b, k16)
                } else {
                    let high = self.s.m.i32(0xffff_0000);
                    self.s.m.bin(c, Bin::And, b, high)
                };
                (self.s.m.bin(c, Bin::Or, a, b), None)
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k = self.s.m.i32(u32::from(name.as_bytes()[6] - b'0'));
                let t = self.s.m.bin(c, Bin::Shl, a, k);
                (self.s.m.bin(c, Bin::Add, t, b), None)
            }
            "s_min_u32" | "s_max_u32" | "s_min_i32" | "s_max_i32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let p = match name {
                    "s_min_u32" => pred::IULT,
                    "s_max_u32" => pred::IUGT,
                    "s_min_i32" => pred::SLT,
                    _ => pred::SGT,
                };
                let t = self.s.m.cmp(c, p, a, b);
                (self.s.m.select(c, t, a, b), None)
            }
            "s_abs_i32" => {
                let a = src32(self, 0)?;
                let z = self.s.m.i32(0);
                let neg = self.s.m.cmp(c, pred::SLT, a, z);
                let n = self.s.m.bin(c, Bin::Sub, z, a);
                (self.s.m.select(c, neg, n, a), None)
            }
            "s_bitset0_b32" | "s_bitset1_b32" => {
                // Sets (clears) bit src[4:0] of the destination it reads.
                let old = self.operand(inst, dst.as_ref().ok_or("a missing operand")?)?;
                let a = src32(self, 0)?;
                let (k31, one) = (self.s.m.i32(31), self.s.m.i32(1));
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let bit = self.s.m.bin(c, Bin::Shl, one, a);
                if name == "s_bitset1_b32" {
                    (self.s.m.bin(c, Bin::Or, old, bit), None)
                } else {
                    let ones = self.s.m.i32(u32::MAX);
                    let nb = self.s.m.bin(c, Bin::Xor, bit, ones);
                    (self.s.m.bin(c, Bin::And, old, nb), None)
                }
            }
            "s_bfm_b32" => {
                let (a, b) = (src32(self, 0)?, src32(self, 1)?);
                let k31 = self.s.m.i32(31);
                let one = self.s.m.i32(1);
                let a = self.s.m.bin(c, Bin::And, a, k31);
                let b = self.s.m.bin(c, Bin::And, b, k31);
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                (self.s.m.bin(c, Bin::Shl, m, b), None)
            }
            _ => return Err(name),
        };
        self.set(lo, Val::I32(r));
        if let Some(scc) = scc {
            let val = match carry {
                Some(k) => Val::Bit(k),
                None if matches!(
                    name,
                    "s_mov_b32"
                        | "s_movk_i32"
                        | "s_cselect_b32"
                        | "s_brev_b32"
                        | "s_mul_i32"
                        | "s_mulk_i32"
                ) =>
                {
                    return Ok(());
                }
                None if name.starts_with("s_add") || name.starts_with("s_sub") => {
                    Val::Missing("the carry of a scalar operation")
                }
                None => {
                    let z = self.s.m.i32(0);
                    Val::Bit(self.s.m.cmp(c, pred::NE, r, z))
                }
            };
            self.vals.insert(scc, val);
        }
        Ok(())
    }

    /// `a + b (+ cin)` or `a - b (- cin)` with the carry (borrow) out, as the
    /// scalar and vector add-with-carry instructions set it.
    fn add_sub_carry(&mut self, c: usize, add: bool, a: V, b: V, cin: Option<V>) -> (V, V) {
        let op = if add { Bin::Add } else { Bin::Sub };
        let mut r = self.s.m.bin(c, op, a, b);
        // Without a carry in: a + b wraps below a; a - b borrows when a < b.
        let mut carry = if add {
            self.s.m.cmp(c, pred::IULT, r, a)
        } else {
            self.s.m.cmp(c, pred::IULT, a, b)
        };
        if let Some(cin) = cin {
            let one = self.s.m.cast(c, Cast::ZExt, cin, self.s.t.i32);
            let t = r;
            r = self.s.m.bin(c, op, t, one);
            // The carry in carries on when the partial result is all ones
            // (add) or zero (sub).
            let edge = self.s.m.i32(if add { u32::MAX } else { 0 });
            let at_edge = self.s.m.cmp(c, pred::EQ, t, edge);
            let more = self.s.m.bin(c, Bin::And, cin, at_edge);
            carry = self.s.m.bin(c, Bin::Or, carry, more);
        }
        (r, carry)
    }

    fn scc_in(&mut self, inst: &Inst) -> Result<V, Why> {
        let v = inst.read(Reg::Scc).ok_or("an unread SCC")?;
        match self.get(v)? {
            Val::Bit(x) => Ok(x),
            _ => Err("SCC without a value"),
        }
    }

    fn smem(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Fields::Smem {
            data,
            offset,
            soffset,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        self.root_copy = None;
        let name = inst.name();
        if let Some(a) = self.scalar.get(&site).copied().filter(|a| a.param == CODE) {
            return self.code_smem(inst, a);
        }
        if self.scalar.get(&site).is_some_and(|a| a.param == MEMORY) {
            return self.memory_smem(inst);
        }
        let Some(rest) = name.strip_prefix("s_buffer_load_dword") else {
            return self.descriptor_data(inst, site);
        };
        let count = match rest {
            "" => 1,
            "x2" => 2,
            "x4" => 4,
            "x8" => 8,
            "x16" => 16,
            _ => return Err("a scalar buffer load"),
        };
        let Some(Operand::Scalar { code, .. }) = *data else {
            return Err("a scalar buffer load");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked descriptor")?;
        let kind = self.used_kind(src);
        let c = self.cur;
        let (base, extra) = self.built_offset(src)?;
        let offset = &((*offset as u32).wrapping_add(base) as i32);
        let mut addr = self.s.m.i32(*offset as u32);
        if let Some(x) = extra {
            addr = self.s.m.bin(c, Bin::Add, addr, x);
        }
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(inst, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        if matches!(src, Source::Built { address, .. } if address.param == CODE) {
            // A descriptor built around a table in the code.
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let x = self.code_dword(a)?;
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        // A buffer the program picks from the view heap by an index it
        // computes (`ResourceHeap`) has no used-resource entry, and the
        // heap holds a buffer view there, not a constant buffer: read as
        // raw bytes, as a table's SRV is below. Read as a constant buffer
        // (the host's validation: "Descriptor Type in Heap: SRV, Register
        // Type: CBV", heap index 17) the loads gave nothing:
        // the title's meshlet culling (BatchCullMeshlets,
        // BatchCullPreSkinnedMeshlets, BatchCullBatchCSMeshlets) reads its
        // batch records, mesh headers and instance transforms this way, so
        // it passed no meshlet and every indirect mesh draw ran empty.
        // The host's table of strides by heap slot tells a buffer view
        // (not 0) from anything else, which is still read as a constant
        // buffer; only the load that fits the slot runs.
        let picked = match kind {
            None => self.slot_stride(src)?,
            Some(_) => None,
        };
        let wide_mode = super::shader_wide_sbuf();
        if let Some(stride) = picked {
            let zero = self.s.m.i32(0);
            let is_buffer = self.s.m.cmp(self.cur, pred::NE, stride, zero);
            let at = self.begin_guarded(Some(is_buffer));
            let h = self.handle(site, src, false, (11, 0))?;
            let mut raw = Vec::new();
            if wide_mode >= 2 && count > 1 {
                let dwords = self.raw_dwords_wide(h, addr, count, true);
                raw.extend(dwords.into_iter().map(|x| (x, zero)));
            } else {
                for k in 0..count {
                    let b = self.cur;
                    let off = self.s.m.i32(4 * k);
                    let a = self.s.m.bin(b, Bin::Add, addr, off);
                    let mask = self.s.m.i8(1);
                    let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
                    let r = self.s.op(
                        b,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, a, u, mask, al],
                    );
                    let x = self.s.m.extract(b, r, 0);
                    let x = self.as_int(x);
                    raw.push((x, zero));
                }
            }
            let raw = self.end_guarded(at, &raw);
            let other = self.s.m.cmp(self.cur, pred::EQ, stride, zero);
            let at = self.begin_guarded(Some(other));
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let mut both = Vec::new();
            if wide_mode != 0 && count > 1 && self.s.m.low_zero_bits(addr) >= 4 {
                let dwords = self.cbuffer_dwords_aligned(h, addr, count);
                for (x, &r) in dwords.into_iter().zip(&raw) {
                    both.push((x, r));
                }
            } else {
                for (k, &r) in raw.iter().enumerate() {
                    let b = self.cur;
                    let off = self.s.m.i32(4 * k as u32);
                    let a = self.s.m.bin(b, Bin::Add, addr, off);
                    let x = self.cbuffer_dword(h, a);
                    both.push((x, r));
                }
            }
            let both = self.end_guarded(at, &both);
            for (k, x) in both.into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        if kind.is_some_and(|u| u.kind == ResourceType::Srv) {
            // The size in a structure's header (its second dword), which a
            // copy of it loops over (victory-nv-lite 0fcac3ca).
            let size = *offset == 4
                && count == 1
                && extra.is_none()
                && matches!(soffset, Operand::Scalar { code: NULL, .. })
                && super::builder_bounds();
            let mut root = false;
            let h = match self.root_memory(src, addr, None, false) {
                Some((h, byte)) => {
                    addr = byte;
                    root = true;
                    h
                }
                None => self.handle(site, src, false, (11, 0))?,
            };
            let c = self.cur;
            if wide_mode >= 2 && count > 1 {
                // Both heap SRVs and `victory-gpu` root SRVs (`bounded_root_srvs() = true`)
                // are bounded raw views on the host; always guard wide raw loads with
                // `getDimensions` so a straddling load never zeroes all channels on NVIDIA.
                for (k, x) in self
                    .raw_dwords_wide(h, addr, count, true)
                    .into_iter()
                    .enumerate()
                {
                    self.write(inst, Reg::S(code + k as u8), x, None);
                }
                return Ok(());
            }
            for k in 0..count {
                let off = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, addr, off);
                let mask = self.s.m.i8(1);
                let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
                let r = self.s.op(
                    c,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    139,
                    &[h, a, u, mask, al],
                );
                let x = self.s.m.extract(c, r, 0);
                let mut x = self.as_int(x);
                if size && root {
                    let (most, zero) = (self.s.m.i32(1 << 20), self.s.m.i32(0));
                    let sane = self.s.m.cmp(c, pred::IULT, x, most);
                    x = self.s.m.select(c, sane, x, zero);
                }
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        let h = self.handle(site, src, false, (13, 0x1_0000))?;
        let constant = match addr {
            V::Const(_)
                if matches!(soffset, Operand::Scalar { code: NULL, .. }) && extra.is_none() =>
            {
                Some(*offset as u32)
            }
            _ => None,
        };
        if constant.is_none()
            && wide_mode != 0
            && count > 1
            && self.s.m.low_zero_bits(addr) >= 4
        {
            for (k, x) in self.cbuffer_dwords_aligned(h, addr, count).into_iter().enumerate() {
                self.write(inst, Reg::S(code + k as u8), x, None);
            }
            return Ok(());
        }
        let mut rows: HashMap<u32, V> = HashMap::new();
        for k in 0..count {
            let x = match constant {
                Some(base) => {
                    let byte = base + 4 * k;
                    let row = match rows.get(&(byte >> 4)) {
                        Some(&r) => r,
                        None => {
                            let ri = self.s.m.i32(byte >> 4);
                            let r = self.s.op(
                                c,
                                "cbufferLoadLegacy.i32",
                                Attr::ReadOnly,
                                self.s.t.cbuf_ret,
                                59,
                                &[h, ri],
                            );
                            rows.insert(byte >> 4, r);
                            r
                        }
                    };
                    self.s.m.extract(c, row, (byte >> 2) & 3)
                }
                None => {
                    let off = self.s.m.i32(4 * k);
                    let a = self.s.m.bin(c, Bin::Add, addr, off);
                    self.cbuffer_dword(h, a)
                }
            };
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// `s_load_dword*` from the program's constant table.
    fn code_smem(&mut self, inst: &Inst, a: Address) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } = inst.fields
        else {
            return Err("a scalar load");
        };
        let count = match inst.name().strip_prefix("s_load_dword") {
            Some("") => 1u32,
            Some("x2") => 2,
            Some("x4") => 4,
            Some("x8") => 8,
            Some("x16") => 16,
            _ => return Err("a scalar load from the code"),
        };
        let c = self.cur;
        let mut addr = self.s.m.i32(a.offset);
        if let Some(value) = a.dynamic {
            let mut d = self.i32_of(value)?;
            // A term held per lane reached the address through
            // `v_readfirstlane_b32`: the first lane's.
            let per_lane = self.def_block.get(&value).is_some_and(|&b| {
                let writes = |i: &Inst| i.writes.iter().any(|w| w.1 == value && matches!(w.0, Reg::V(_)));
                self.x.p.blocks[b].insts.iter().any(writes)
            });
            if per_lane {
                self.s.flags |= flags::WAVE_OPS;
                let i32t = self.s.t.i32;
                d = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[d]);
            }
            addr = self.s.m.bin(c, Bin::Add, addr, d);
        }
        for k in 0..count {
            let off = self.s.m.i32(4 * k);
            let at = self.s.m.bin(c, Bin::Add, addr, off);
            let x = self.code_dword(at)?;
            self.write(inst, Reg::S(code + k as u8), x, None);
        }
        Ok(())
    }

    /// `count` dwords from byte `addr` on of the raw view `h`, read by one
    /// `rawBufferLoad` call per four dwords (`VICTORY_SHADER_WIDE_SBUF=2`).
    ///
    /// On a `bounded` raw view (both heap SRVs and `victory-gpu` root SRVs when
    /// `bounded_root_srvs()` is enabled), RDNA2 §12.6 `S_BUFFER_LOAD_DWORD*`
    /// bounds-checks each dword independently while a host GPU may zero the
    /// whole wide call if the last dword crosses the view's byte length
    /// (`fxceless` b1d777a8). A single uniform
    /// `if (addr + 4*count <= size && addr + 4*count >= addr)` diamond runs the
    /// vectorized loads on the in-bounds fast path and falls back to per-dword
    /// loads only on partial OOB or 32-bit wrap.
    fn raw_dwords_wide(&mut self, h: V, addr: V, count: u32, bounded: bool) -> Vec<V> {
        let (u, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let emit_wide = |l: &mut Self| -> Vec<V> {
            let b = l.cur;
            let mut out = Vec::with_capacity(count as usize);
            for first in (0..count).step_by(4) {
                let n = (count - first).min(4);
                let at = if first == 0 {
                    addr
                } else {
                    let off = l.s.m.i32(4 * first);
                    l.s.m.bin(b, Bin::Add, addr, off)
                };
                let mask = l.s.m.i8((1u8 << n) - 1);
                let r = l.s.op(
                    b,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    l.s.t.res_ret,
                    139,
                    &[h, at, u, mask, al],
                );
                for k in 0..n {
                    let x = l.s.m.extract(b, r, k);
                    out.push(l.as_int(x));
                }
            }
            out
        };
        if !bounded || count <= 1 {
            return emit_wide(self);
        }
        let head = self.cur;
        let i32t = self.s.t.i32;
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let d = self
            .s
            .op(head, "getDimensions", Attr::ReadOnly, dims, 72, &[h, u]);
        let size = self.s.m.extract(head, d, 0);
        let bytes = self.s.m.i32(4 * count);
        let end = self.s.m.bin(head, Bin::Add, addr, bytes);
        let fits = self.s.m.cmp(head, pred::IULE, end, size);
        let no_wrap = self.s.m.cmp(head, pred::IUGE, end, addr);
        let inside = self.s.m.bin(head, Bin::And, fits, no_wrap);
        let wide_blk = self.s.m.new_block();
        let slow_blk = self.s.m.new_block();
        let join_blk = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(inside, wide_blk, slow_blk));
        self.cur = wide_blk;
        let wide = emit_wide(self);
        self.s.m.terminate(wide_blk, Term::Br(join_blk));
        self.cur = slow_blk;
        let mask1 = self.s.m.i8(1);
        let mut slow = Vec::with_capacity(count as usize);
        for k in 0..count {
            let at = if k == 0 {
                addr
            } else {
                let off = self.s.m.i32(4 * k);
                self.s.m.bin(slow_blk, Bin::Add, addr, off)
            };
            let r = self.s.op(
                slow_blk,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[h, at, u, mask1, al],
            );
            let x = self.s.m.extract(slow_blk, r, 0);
            slow.push(self.as_int(x));
        }
        self.s.m.terminate(slow_blk, Term::Br(join_blk));
        self.cur = join_blk;
        let mut joined = Vec::with_capacity(count as usize);
        for k in 0..count as usize {
            let phi = self.s.m.phi(join_blk, i32t);
            self.s
                .m
                .set_phi(phi, vec![(wide[k], wide_blk), (slow[k], slow_blk)]);
            joined.push(phi);
        }
        joined
    }

    /// `count` dwords from a provably 16-byte-aligned byte offset `addr` of
    /// constant buffer `h`, grouped into 4-dword `cbufferLoadLegacy` rows.
    fn cbuffer_dwords_aligned(&mut self, h: V, addr: V, count: u32) -> Vec<V> {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let base_row = self.s.m.bin(c, Bin::LShr, addr, four);
        let mut out = Vec::with_capacity(count as usize);
        for first in (0..count).step_by(4) {
            let n = (count - first).min(4);
            let ri = if first == 0 {
                base_row
            } else {
                let r_off = self.s.m.i32(first >> 2);
                self.s.m.bin(c, Bin::Add, base_row, r_off)
            };
            let row = self.s.op(
                c,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                self.s.t.cbuf_ret,
                59,
                &[h, ri],
            );
            for k in 0..n {
                out.push(self.s.m.extract(c, row, k));
            }
        }
        out
    }

    fn cbuffer_dword(&mut self, h: V, a: V) -> V {
        let c = self.cur;
        let four = self.s.m.i32(4);
        let ri = self.s.m.bin(c, Bin::LShr, a, four);
        let r = self.s.op(
            c,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.s.t.cbuf_ret,
            59,
            &[h, ri],
        );
        let two = self.s.m.i32(2);
        let three = self.s.m.i32(3);
        let comp = self.s.m.bin(c, Bin::LShr, a, two);
        let comp = self.s.m.bin(c, Bin::And, comp, three);
        let mut x = self.s.m.extract(c, r, 0);
        for j in 1..4 {
            let e = self.s.m.extract(c, r, j);
            let jc = self.s.m.i32(j);
            let is = self.s.m.cmp(c, pred::EQ, comp, jc);
            x = self.s.m.select(c, is, e, x);
        }
        x
    }

    /// `channels` channels of the element at byte `off` of raw buffer `h`,
    /// converted from the GFX10 buffer format `format` as the hardware's
    /// typed loads do (channels past the format's read 0, 0, 0, 1).
    // shortcut: the descriptor's channel swizzle is taken as the identity
    // (it is for raw views and the descriptors code builds), elements of 4
    // bytes or more as dword-aligned. Norm formats divide, which the AMD
    // driver does 1 ULP off the hardware's correctly rounded conversion for
    // some values; correct it with an integer check if a title compares
    // converted values exactly.
    fn format_load(&mut self, h: V, off: V, format: u8, channels: u32) -> Result<Vec<V>, Why> {
        let (bits, numeric) = buffer_format(format).ok_or("a buffer format")?;
        let c = self.cur;
        let total: u32 = bits.iter().sum();
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let load = |l: &mut Self, at: V, n: u32| -> Vec<V> {
            let mask = l.s.m.i8((1u8 << n) - 1);
            let r = l.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                l.s.t.res_ret,
                139,
                &[h, at, u, mask, align],
            );
            (0..n)
                .map(|k| {
                    let x = l.s.m.extract(c, r, k);
                    l.as_int(x)
                })
                .collect()
        };
        let words = if total < 32 {
            // A byte or half inside the dword that holds it.
            let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
            let at = self.s.m.bin(c, Bin::And, off, not3);
            let w = load(self, at, 1)[0];
            let byte = self.s.m.bin(c, Bin::And, off, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            vec![self.s.m.bin(c, Bin::LShr, w, sh)]
        } else {
            load(self, off, total / 32)
        };
        let float = |l: &mut Self, f: V| l.as_int(f);
        let mut out = Vec::new();
        let mut at = 0;
        for &w in bits {
            let word = words[(at / 32) as usize];
            let field = if w == 32 {
                word
            } else {
                let sh = self.s.m.i32(at % 32);
                let t = self.s.m.bin(c, Bin::LShr, word, sh);
                let m = self.s.m.i32((1 << w) - 1);
                self.s.m.bin(c, Bin::And, t, m)
            };
            at += w;
            // Sign-extended from the field's top bit.
            let signed = |l: &mut Self| {
                if w == 32 {
                    return field;
                }
                let k = l.s.m.i32(32 - w);
                let t = l.s.m.bin(c, Bin::Shl, field, k);
                l.s.m.bin(c, Bin::AShr, t, k)
            };
            let f32t = self.s.t.f32;
            let x = match numeric {
                Numeric::Unorm => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    let max = self.s.m.f32((((1u64 << w) - 1) as f32).to_bits());
                    let q = self.s.m.bin(c, Bin::SDiv, f, max);
                    float(self, q)
                }
                Numeric::Snorm => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    let max = self.s.m.f32((((1u64 << (w - 1)) - 1) as f32).to_bits());
                    let q = self.s.m.bin(c, Bin::SDiv, f, max);
                    let lo = self.s.m.f32((-1.0f32).to_bits());
                    let q = self.binary(35, q, lo);
                    float(self, q)
                }
                Numeric::Uscaled => {
                    let f = self.s.m.cast(c, Cast::UiToFp, field, f32t);
                    float(self, f)
                }
                Numeric::Sscaled => {
                    let s = signed(self);
                    let f = self.s.m.cast(c, Cast::SiToFp, s, f32t);
                    float(self, f)
                }
                Numeric::Uint => field,
                Numeric::Sint => signed(self),
                Numeric::Float if w == 32 => field,
                Numeric::Float => {
                    let h = match half_shift(w) {
                        0 => field,
                        k => {
                            let sh = self.s.m.i32(k);
                            self.s.m.bin(c, Bin::Shl, field, sh)
                        }
                    };
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    float(self, f)
                }
            };
            out.push(x);
        }
        let one = match numeric {
            Numeric::Uint | Numeric::Sint => 1,
            _ => 1.0f32.to_bits(),
        };
        for k in out.len() as u32..channels {
            out.push(self.s.m.i32(if k == 3 { one } else { 0 }));
        }
        out.truncate(channels as usize);
        Ok(out)
    }

    /// The byte offset a buffer descriptor built around a root descriptor adds
    /// (constant and computed parts); none for other descriptors.
    fn built_offset(&mut self, src: &Source) -> Result<(u32, Option<V>), Why> {
        match src {
            Source::Built { address, .. } => {
                let mut x = match address.dynamic {
                    Some(v) => Some(self.i32_of(v)?),
                    None => None,
                };
                if let Some(bias) = self.root_bias(address.param) {
                    x = Some(match x {
                        Some(d) => self.s.m.bin(self.cur, Bin::Add, d, bias),
                        None => bias,
                    });
                }
                Ok((address.offset, x))
            }
            _ => Ok((0, None)),
        }
    }

    /// For a root view the host binds as a raw view that may begin before
    /// the title's address (`shader.rs` `USER_VIEW_BIAS`): the bytes to add
    /// to offsets through it. Every root UAV, and the root SRVs of programs
    /// with a spilled user-data table (the others keep the views they
    /// have).
    fn root_bias(&mut self, param: usize) -> Option<V> {
        use super::shader::USER_VIEW_BIAS;
        let rp = *self.x.native.layout.get(param)?;
        // (Title memory by address where the user-data table is spilled, with
        // `VICTORY_BVH_ROOT_ADDRESS=1`: [`Lower::root_memory`].)
        if rp.root != RootType::Descriptor
            || super::root_addresses() && crate::spill::is_spilled(self.x.native)
        {
            return None;
        }
        let kind = self
            .x
            .native
            .used
            .iter()
            .find(|u| u.user_data == rp.user_data)
            .map(|u| u.kind);
        let biased = match kind {
            Some(ResourceType::Uav) => true,
            Some(ResourceType::Srv) => crate::spill::is_spilled(self.x.native),
            _ => false,
        };
        biased.then(|| self.host_word(RootType::Other(USER_VIEW_BIAS), rp.slot, 0))
    }

    /// The table descriptor `src` is, as (root parameter, dword in the
    /// table), when the code loads it from a fixed place in a table: the
    /// load's own place, not the start of the range its used-resource
    /// entry describes (a range of several descriptors starts before most
    /// of them). `None` for a descriptor picked at run time, built in the
    /// code or chosen by control flow.
    /// The table places of typed buffer UAVs (by the compiler's table) that
    /// the program changes with `buffer_atomic_*`, when
    /// `VICTORY_UINT_ATOMIC_VIEWS=1`: the host shows their R32 integer views
    /// there as they are, not as the float ones of the same layout it makes
    /// everywhere else (`victory-gpu` `descriptor::host::bit_exact_format`).
    fn places_with_typed_atomics(&self) -> std::collections::BTreeSet<(u8, u32)> {
        if !super::uint_atomic_views() {
            return Default::default();
        }
        self.x
            .res
            .descriptors
            .iter()
            .filter(|d| d.role == Role::Resource)
            .filter(|d| {
                self.x.p.blocks[d.site.0].insts[d.site.1]
                    .name()
                    .starts_with("buffer_atomic_")
            })
            .filter(|d| {
                self.table_entry(&d.source).is_some_and(|t| {
                    t.class == crate::native::CLASS_UAV && t.kind == crate::native::KIND_TYPED_BUFFER
                })
            })
            .filter_map(|d| self.table_place(&d.source))
            .collect()
    }

    fn table_place(&self, src: &Source) -> Option<(u8, u32)> {
        let Source::Loaded { load, first } = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        (rp.root == RootType::Table && a.dynamic.is_none())
            .then(|| (rp.slot, a.offset / 4 + u32::from(*first)))
    }

    /// The compiler's table entry of the load `src` reads, if it lists it.
    pub(super) fn table_entry(&self, src: &Source) -> Option<crate::native::DescLoad> {
        let Source::Loaded { load, .. } = src else {
            return None;
        };
        let inst = self.x.p.blocks.get(load.0)?.insts.get(load.1)?;
        if !matches!(inst.fields, Fields::Smem { .. }) {
            return None;
        }
        self.table.get(&(inst.machine.offset as u32)).copied()
    }

    /// The used-resource entry a descriptor loaded from a table falls in.
    fn used_kind(&self, src: &Source) -> Option<&'a UsedResource> {
        if let Source::Phi { args, .. } | Source::Select { args, .. } | Source::Lanes { args, .. } =
            src
        {
            return self.used_kind(args.first()?);
        }
        if let Source::LanePhi { args, .. } = src {
            return args.iter().flatten().find_map(|a| self.used_kind(a));
        }
        if let Source::Built { address, .. } = src {
            let rp = self.x.native.layout.get(address.param)?;
            return self
                .x
                .native
                .used
                .iter()
                .find(|u| u.root == RootType::Descriptor && u.user_data == rp.user_data);
        }
        let (Source::Loaded { load, first } | Source::Fetched { load, first }) = src else {
            return None;
        };
        let a = self.scalar.get(load)?;
        let rp = self.x.native.layout.get(a.param)?;
        if rp.root != RootType::Table {
            return None;
        }
        let dword = (a.offset / 4) + u32::from(*first);
        self.x
            .native
            .used
            .iter()
            .filter(|u| {
                u.root == RootType::Table
                    && u.user_data == rp.user_data
                    && u.table_offset_dwords <= dword
            })
            .max_by_key(|u| u.table_offset_dwords)
    }

    /// A handle for the descriptor `src` read at `site`.
    fn handle(
        &mut self,
        site: Site,
        src: &Source,
        sampler: bool,
        props: (u32, u32),
    ) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => {
                let key = (self.cur, *load, *first, sampler, props);
                if let Some(&h) = self.handles.get(&key) {
                    return Ok(h);
                }
                if std::env::var_os("VICTORY_DESC_KIND").is_some() {
                    // The view kind each heap descriptor load gets, for
                    // checks against the console compiler's own table.
                    eprintln!(
                        "DESC-KIND {:#x} sampler={} kind={} uav={}",
                        self.x.p.blocks[load.0].insts[load.1].machine.offset,
                        u8::from(sampler),
                        props.0 & 0xFFF,
                        u8::from(props.0 & 0x1000 != 0)
                    );
                }
                let index = self.heap_index(*load, *first, sampler)?;
                // A waterfall loop's load at the first lane's offset reads
                // each lane's own entry (see `resource::Waterfall`).
                let per_lane = self.x.res.waterfall.loads.contains(load);
                let h = self
                    .s
                    .heap_handle(self.cur, index, sampler, per_lane, props);
                self.handles.insert(key, h);
                Ok(h)
            }
            Source::Constant(words) if sampler => {
                let words: [u32; 4] = words
                    .get(..4)
                    .and_then(|w| w.try_into().ok())
                    .ok_or("a sampler constant")?;
                let n = match self.samplers.iter().position(|w| *w == words) {
                    Some(n) => n,
                    None => {
                        self.samplers.push(words);
                        self.samplers.len() - 1
                    }
                };
                if props.0 & 0x8000 != 0 {
                    // shortcut: one sampler used with and without comparison
                    // would need two static samplers; it becomes a comparison one.
                    self.s.cmp_samplers |= 1 << n;
                }
                Ok(self.s.sampler_handle(self.cur, n as u32))
            }
            Source::Constant(_) => Err("a constant resource descriptor"),
            Source::Built { .. } if self.root_copy.is_some() => self.root_copy.ok_or("no copy"),
            Source::Built { address, .. } => {
                let rp = *self
                    .x
                    .native
                    .layout
                    .get(address.param)
                    .ok_or("a descriptor built around a table in the code")?;
                let kind = self
                    .x
                    .native
                    .used
                    .iter()
                    .find(|u| u.user_data == rp.user_data)
                    .map(|u| u.kind);
                match (rp.root, kind, props.0) {
                    (RootType::Descriptor, Some(ResourceType::Cbv) | None, 13) => {
                        Ok(self.s.root_cbv_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 11) => {
                        Ok(self.s.root_srv_handle(rp.slot))
                    }
                    // A root UAV: a raw buffer whether the access reads
                    // (11) or writes (11 with the UAV bit). Indexed
                    // accesses reach here as raw ones at index times the
                    // entry's stride (`buffer`).
                    // (no rasterizer-ordered form: only heap views are ordered)
                    (RootType::Descriptor, Some(ResourceType::Uav), _) if self.s.ordered => {
                        Err("a root UAV of a pixel program ordered by primitive")
                    }
                    (RootType::Descriptor, Some(ResourceType::Uav), 11 | 0x100b) => {
                        Ok(self.s.root_uav_handle(rp.slot))
                    }
                    (RootType::Descriptor, Some(ResourceType::Srv), 0x100b) => {
                        Err("a write through a root SRV")
                    }
                    _ => Err("a typed root view"),
                }
            }
            Source::Phi { block, args } => {
                let _ = site;
                let phi = self.descriptor_phi(*block, args, sampler, 8)?;
                Ok(self.s.heap_handle(self.cur, phi, sampler, false, props))
            }
            Source::Select { scc, args } => {
                // The heap index of each choice, picked by SCC (uniform).
                let [
                    Source::Loaded { load: a, first: fa },
                    Source::Loaded { load: b, first: fb },
                ] = args[..]
                else {
                    return Err("a descriptor chosen by a condition");
                };
                let cond = match self.get(*scc)? {
                    Val::Bit(x) => x,
                    _ => return Err("SCC without a value"),
                };
                let set = self.heap_index(a, fa, sampler)?;
                let clear = self.heap_index(b, fb, sampler)?;
                let index = self.s.m.select(self.cur, cond, set, clear);
                Ok(self.s.heap_handle(self.cur, index, sampler, false, props))
            }
            Source::Fetched { .. } | Source::Lanes { .. } | Source::LanePhi { .. } => {
                // A descriptor each lane has its own of (a waterfall loop
                // reads it from the first active lane): each lane's heap
                // index, non-uniform.
                let index = self.lane_heap_index(src, sampler)?;
                Ok(self.s.heap_handle(self.cur, index, sampler, true, props))
            }
        }
    }

    /// The heap index a descriptor phi picks. Each predecessor computes its
    /// heap index at its end and the join picks one with a phi; a
    /// predecessor whose descriptor is itself chosen by control flow (a
    /// phi of an earlier join, which dominates it) gives that join's phi,
    /// at most `depth` joins deep.
    fn descriptor_phi(
        &mut self,
        block: usize,
        args: &[Source],
        sampler: bool,
        depth: u32,
    ) -> Result<V, Why> {
        const WHY: Why = CHOSEN;
        let p = self.x.p;
        let mut incoming = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let index = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, sampler);
                    self.cur = here;
                    index?
                }
                Source::Phi { block: inner, args: inner_args } if depth > 0 => {
                    self.descriptor_phi(*inner, inner_args, sampler, depth - 1)?
                }
                _ => return Err(WHY),
            };
            incoming.push((index, at));
        }
        let join = self.block[block].ok_or(WHY)?;
        let phi = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(phi, incoming);
        Ok(phi)
    }

    /// The bytes per element of the buffer view `src` names, if the program
    /// picks it from the view heap at an index it computes (root type
    /// `ResourceHeap`): read from the host's table by heap slot in the
    /// current block.
    fn slot_stride(&mut self, src: &Source) -> Result<Option<V>, Why> {
        let Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let heap = self
            .scalar
            .get(load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| p.root == RootType::ResourceHeap);
        if !heap {
            return Ok(None);
        }
        let key = (self.cur, *load, *first);
        if let Some(&v) = self.strides.get(&key) {
            return Ok(Some(v));
        }
        let c = self.cur;
        let slot = self.heap_index(*load, *first, false)?;
        // Inside the table whatever the index (lanes that do not run
        // compute one too): a root view has no bounds of its own.
        let last = self.s.m.i32(super::shader::SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(c, Bin::Shl, slot, two);
        let h = self.s.root_srv_handle(super::shader::SLOT_STRIDES);
        let iu = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let f = self.s.m.extract(c, r, 0);
        let v = self.as_int(f);
        self.strides.insert(key, v);
        Ok(Some(v))
    }

    /// The heap index of a descriptor that may differ between lanes,
    /// computed in the current block (or, chosen by control flow, at the
    /// join).
    fn lane_heap_index(&mut self, src: &Source, sampler: bool) -> Result<V, Why> {
        match src {
            Source::Loaded { load, first } => self.heap_index(*load, *first, sampler),
            Source::Fetched { load, first } => self.fetched_index(*load, *first, sampler),
            Source::Lanes { mask, args } | Source::Select { scc: mask, args } => {
                let [a, b] = &args[..] else {
                    return Err("a descriptor chosen per lane");
                };
                let cond = if matches!(src, Source::Lanes { .. }) {
                    let &m = self
                        .x
                        .st
                        .masks
                        .get(mask)
                        .ok_or("a descriptor chosen per lane by an untracked mask")?;
                    self.boolean(m, self.cur)?
                } else {
                    match self.get(*mask)? {
                        Val::Bit(x) => x,
                        _ => return Err("SCC without a value"),
                    }
                };
                let set = self.lane_heap_index(a, sampler)?;
                let clear = self.lane_heap_index(b, sampler)?;
                Ok(self.s.m.select(self.cur, cond, set, clear))
            }
            // (in the paired form a thread comes the wave's way, not each lane its own)
            Source::LanePhi { .. } if self.twin.is_some() => {
                Err("a per-lane descriptor chosen by the lanes' ways, in paired lanes")
            }
            Source::LanePhi { block, args } => {
                // Each predecessor computes its heap index at its end (what
                // it reads is there: the dwords are, on that edge); the join
                // picks the one of the edge the lane came by. An edge no
                // lane reading it takes gives index 0.
                let join =
                    self.block[*block].ok_or("a per-lane descriptor chosen by control flow")?;
                let mut incoming = Vec::new();
                for (&q, arg) in self.x.p.blocks[*block].preds.iter().zip(args) {
                    if self.block[q].is_none() {
                        continue;
                    }
                    let tail =
                        self.tail[q].ok_or("a per-lane descriptor joined from a later block")?;
                    let at = self.edges.get(&(q, *block)).copied().unwrap_or(tail);
                    let index = match arg {
                        Some(arg) => {
                            let here = std::mem::replace(&mut self.cur, at);
                            let index = self.lane_heap_index(arg, sampler);
                            self.cur = here;
                            index?
                        }
                        None => self.s.m.i32(0),
                    };
                    incoming.push((index, at));
                }
                let phi = self.s.m.phi(join, self.s.t.i32);
                self.s.m.set_phi(phi, incoming);
                Ok(phi)
            }
            _ => Err("a per-lane descriptor from neither a heap load nor a choice of them"),
        }
    }

    /// The heap index of the descriptor at dword `first` of what the global
    /// load at `load` reads, in each lane: its address (base plus offsets)
    /// over the descriptor size.
    fn fetched_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        const WHY: Why = "a per-lane descriptor load";
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            saddr,
            offset,
            ..
        } = li.fields
        else {
            return Err(WHY);
        };
        let c = self.cur;
        // The low dword of the address: SGPR base plus VGPR offset, or the
        // VGPR pair's low half (heap addresses fit in 32 bits).
        let mut at = self.i32_of(li.read(Reg::V(reg)).ok_or(WHY)?)?;
        if let Some(Operand::Scalar { code, .. }) = saddr
            && code != NULL
        {
            let base = self.i32_of(li.read(Reg::S(code)).ok_or(WHY)?)?;
            at = self.s.m.bin(c, Bin::Add, base, at);
        }
        let k = self
            .s
            .m
            .i32((offset as i32 as u32).wrapping_add(4 * u32::from(first)));
        at = self.s.m.bin(c, Bin::Add, at, k);
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, at, shift))
    }

    /// The heap index of the descriptor at dword `first` of what the scalar
    /// load at `load` reads, computed in the current block.
    fn heap_index(&mut self, load: Site, first: u8, sampler: bool) -> Result<V, Why> {
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap) => {}
            _ => return Err("a descriptor outside the heaps"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let k = self
            .s
            .m
            .i32((*offset as u32).wrapping_add(4 * u32::from(first)));
        addr = self.s.m.bin(c, Bin::Add, addr, k);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let shift = self.s.m.i32(if sampler { 4 } else { 5 });
        Ok(self.s.m.bin(c, Bin::LShr, addr, shift))
    }

    fn valu(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        if self.x.res.waterfall.compares.contains(&(b, i)) {
            // The first lane's dwords of a waterfall loop are each lane's
            // own (see `resource::Waterfall`).
            self.lane(inst, Some(true));
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("v_cmp_").or(name.strip_prefix("v_cmpx_")) {
            let r = if v.dpp.is_some() {
                Err("a compare with DPP")
            } else {
                self.compare(inst, rest)
            };
            if let Err(why) = r {
                for &(_, w) in &inst.writes {
                    self.lane_fail.insert(w, why);
                }
            }
            return r;
        }
        let mut guard = self.guard(b, i)?;
        if let Some(d) = v.dpp {
            let (x, enable) = self.dpp(inst, d)?;
            guard = match (guard, enable) {
                (Some(g), Some(e)) => Some(self.s.m.bin(self.cur, Bin::And, g, e)),
                (g, e) => g.or(e),
            };
            self.src0 = Some(x);
        }
        let r = self.valu_op(inst, guard);
        self.src0 = None;
        r
    }

    /// DPP: src0 as read from another lane, and which lanes write their
    /// result (none: all).
    fn dpp(&mut self, inst: &Inst, dpp: Dpp) -> Result<(V, Option<V>), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return Err("a DPP operand");
        };
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("a DPP operand")?)?;
        // Quad permutations and DPP8 stay in groups the pixel layout shares.
        let quad = matches!(dpp, Dpp::Row { ctrl: 0..=0xFF, .. });
        let mesh_quad = self.s.mesh.is_some() && quad;
        if !mesh_quad {
            self.cross_lane(quad)?;
        }
        let c = self.cur;
        let k = |l: &mut Self, n: u32| l.s.m.i32(n);
        let (mut r, inside, masks, zero, lane_opt) = if let Dpp::Row {
            ctrl: ctrl @ 0..=0xFF,
            row_mask,
            bank_mask,
            ..
        } = dpp
            && (mesh_quad || self.helpers_read(quad))
            && super::shader_quad_read()
        {
            let ctrl = u32::from(ctrl);
            let pattern = [0, 1, 2, 3].map(|q| (ctrl >> (2 * q)) & 3);
            let r = self.quad_read(
                x,
                |l| {
                    let lane = l.lane_index();
                    let (three, one, not3) = (k(l, 3), k(l, 1), k(l, !3));
                    let p = l.s.m.bin(c, Bin::And, lane, three);
                    let sh = l.s.m.bin(c, Bin::Shl, p, one);
                    let perm = k(l, ctrl);
                    let pick = l.s.m.bin(c, Bin::LShr, perm, sh);
                    let pick = l.s.m.bin(c, Bin::And, pick, three);
                    let base = l.s.m.bin(c, Bin::And, lane, not3);
                    l.s.m.bin(c, Bin::Or, base, pick)
                },
                pattern,
            );
            let masks = (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
            (r, None, masks, false, None)
        } else {
            let lane = self.lane_index();
            let (sixteen_mask, low) = (k(self, !15), k(self, 15));
            let row = self.s.m.bin(c, Bin::And, lane, sixteen_mask);
            let pos = self.s.m.bin(c, Bin::And, lane, low);
            // Source lane, and whether it lies in the row.
            let (src, inside, masks, zero) = match dpp {
                Dpp::Lanes { sel, .. } => {
                    let (seven, not7, three) = (k(self, 7), k(self, !7), k(self, 3));
                    let p = self.s.m.bin(c, Bin::And, lane, seven);
                    let sh = self.s.m.bin(c, Bin::Mul, p, three);
                    let sel = k(self, sel);
                    let pick = self.s.m.bin(c, Bin::LShr, sel, sh);
                    let pick = self.s.m.bin(c, Bin::And, pick, seven);
                    let base = self.s.m.bin(c, Bin::And, lane, not7);
                    (self.s.m.bin(c, Bin::Or, base, pick), None, None, false)
                }
                Dpp::Row {
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    ..
                } => {
                    let n = u32::from(ctrl & 15);
                    let (src, inside) = match ctrl {
                        0..=0xFF => {
                            let (three, one, not3) = (k(self, 3), k(self, 1), k(self, !3));
                            let p = self.s.m.bin(c, Bin::And, lane, three);
                            let sh = self.s.m.bin(c, Bin::Shl, p, one);
                            let perm = k(self, u32::from(ctrl));
                            let pick = self.s.m.bin(c, Bin::LShr, perm, sh);
                            let pick = self.s.m.bin(c, Bin::And, pick, three);
                            let base = self.s.m.bin(c, Bin::And, lane, not3);
                            (self.s.m.bin(c, Bin::Or, base, pick), None)
                        }
                        0x101..=0x10F | 0x111..=0x11F => {
                            let nn = k(self, n);
                            let left = ctrl < 0x110;
                            let (op, p) = if left {
                                (Bin::Add, pred::IULT)
                            } else {
                                (Bin::Sub, pred::IUGE)
                            };
                            let s = self.s.m.bin(c, op, lane, nn);
                            // Left: pos + n < 16; right: pos >= n.
                            let bound = if left { k(self, 16 - n) } else { nn };
                            (s, Some(self.s.m.cmp(c, p, pos, bound)))
                        }
                        0x121..=0x12F => {
                            let nn = k(self, n);
                            let t = self.s.m.bin(c, Bin::Sub, pos, nn);
                            let t = self.s.m.bin(c, Bin::And, t, low);
                            (self.s.m.bin(c, Bin::Or, row, t), None)
                        }
                        0x140 | 0x141 => {
                            let m = k(self, if ctrl == 0x140 { 15 } else { 7 });
                            let t = self.s.m.bin(c, Bin::Xor, lane, m);
                            (t, None)
                        }
                        0x150..=0x15F => {
                            let nn = k(self, n);
                            (self.s.m.bin(c, Bin::Or, row, nn), None)
                        }
                        0x160..=0x16F => {
                            let nn = k(self, n);
                            (self.s.m.bin(c, Bin::Xor, lane, nn), None)
                        }
                        _ => return Err("a DPP lane pattern"),
                    };
                    let masks =
                        (row_mask != 0xF || bank_mask != 0xF).then_some((row_mask, bank_mask));
                    (src, inside, masks, bound_ctrl)
                }
            };
            let r = if mesh_quad || self.helpers_read(quad) {
                self.quad_pick(x, src)
            } else {
                self.read_lane(x, src)
            };
            (r, inside, masks, zero, Some(lane))
        };
        let mut enable = None;
        if let Some(inside) = inside {
            if zero {
                let z = k(self, 0);
                r = self.s.m.select(c, inside, r, z);
            } else {
                enable = Some(inside);
            }
        }
        if let Some((rows, banks)) = masks {
            // Row (16 lanes) and bank (4 lanes of a row) write masks.
            let lane = lane_opt.unwrap_or_else(|| self.lane_index());
            let (four, two, three) = (k(self, 4), k(self, 2), k(self, 3));
            // (in the paired form rows 2 and 3 are the upper lanes')
            let row_lane = if self.twin.is_some() { self.console_lane() } else { lane };
            let ri = self.s.m.bin(c, Bin::LShr, row_lane, four);
            let ri = self.s.m.bin(c, Bin::And, ri, three);
            let bi = self.s.m.bin(c, Bin::LShr, lane, two);
            let bi = self.s.m.bin(c, Bin::And, bi, three);
            let (rm, bm) = (k(self, u32::from(rows)), k(self, u32::from(banks)));
            let rb = self.s.m.bin(c, Bin::LShr, rm, ri);
            let bb = self.s.m.bin(c, Bin::LShr, bm, bi);
            let both = self.s.m.bin(c, Bin::And, rb, bb);
            let (one, z) = (k(self, 1), k(self, 0));
            let both = self.s.m.bin(c, Bin::And, both, one);
            let on = self.s.m.cmp(c, pred::NE, both, z);
            enable = Some(match enable {
                Some(e) => self.s.m.bin(c, Bin::And, e, on),
                None => on,
            });
        }
        Ok((r, enable))
    }

    fn valu_op(&mut self, inst: &Inst, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let name = inst.name();
        let c = self.cur;
        let f = |l: &mut Self, k| l.fsrc(inst, k);
        let s = |l: &mut Self, k| l.src(inst, k);
        let float = |l: &mut Self, r: V| l.write_f(inst, r, guard);
        let int = |l: &mut Self, r: V| l.write_i(inst, r, guard);
        if let Some(r) = self.valu16(inst, name, guard) {
            return r;
        }
        if let Some(op) = name.strip_prefix("v_pk_") {
            return self.packed16(inst, op, guard);
        }
        if let Some(r) = self.valu_f64(inst, name, guard) {
            return r;
        }
        match name {
            "v_mad_u64_u32" => {
                // a * b + c, c and the result 64 bits wide; the carry out
                // of the sum is this lane's bit of the mask it names.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.src64(inst, 2)?;
                let i64t = self.s.m.int(64);
                self.s.flags |= flags::INT64;
                let a = self.s.m.cast(c, Cast::ZExt, a, i64t);
                let b = self.s.m.cast(c, Cast::ZExt, b, i64t);
                let product = self.s.m.bin(c, Bin::Mul, a, b);
                let r = self.s.m.bin(c, Bin::Add, product, x);
                let carry = self.s.m.cmp(c, pred::IULT, r, x);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let n = s(self, 0)?;
                let x = self.src64(inst, 1)?;
                let i64t = self.s.m.int(64);
                let k63 = self.s.m.i32(63);
                let n = self.s.m.bin(c, Bin::And, n, k63);
                let n = self.s.m.cast(c, Cast::ZExt, n, i64t);
                let op = match name {
                    "v_lshlrev_b64" => Bin::Shl,
                    "v_lshrrev_b64" => Bin::LShr,
                    _ => Bin::AShr,
                };
                let r = self.s.m.bin(c, op, x, n);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 64-bit result");
                };
                let (lo, hi) = self.split64(r);
                self.write(inst, Reg::V(reg), lo, guard);
                self.write(inst, Reg::V(reg + 1), hi, guard);
                Ok(())
            }
            "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
                // Cube-map face coordinates (AMD's ISA): the major axis is z
                // when |z| >= |x| and |z| >= |y|, else y when |y| >= |x|,
                // else x.
                let (x, y, z) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ax, ay, az) = (self.unary(6, x), self.unary(6, y), self.unary(6, z));
                let zx = self.s.m.cmp(c, pred::OGE, az, ax);
                let zy = self.s.m.cmp(c, pred::OGE, az, ay);
                let zmaj = self.s.m.bin(c, Bin::And, zx, zy);
                let ymaj = self.s.m.cmp(c, pred::OGE, ay, ax);
                let zero = self.s.m.f32(0);
                let neg = |l: &mut Self, v: V| l.s.m.cmp(c, pred::OLT, v, zero);
                let minus = |l: &mut Self, v: V| {
                    let z = l.s.m.f32(0x8000_0000);
                    l.s.m.bin(c, Bin::Sub, z, v)
                };
                let pick = |l: &mut Self, zv: V, yv: V, xv: V| {
                    let t = l.s.m.select(c, ymaj, yv, xv);
                    l.s.m.select(c, zmaj, zv, t)
                };
                let r = match name {
                    "v_cubeid_f32" => {
                        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                        let (nz, ny, nx) = (neg(self, z), neg(self, y), neg(self, x));
                        let (f5, f4, f3, f2, f1, f0) = (
                            k(self, 5.0),
                            k(self, 4.0),
                            k(self, 3.0),
                            k(self, 2.0),
                            k(self, 1.0),
                            k(self, 0.0),
                        );
                        let zf = self.s.m.select(c, nz, f5, f4);
                        let yf = self.s.m.select(c, ny, f3, f2);
                        let xf = self.s.m.select(c, nx, f1, f0);
                        pick(self, zf, yf, xf)
                    }
                    "v_cubesc_f32" => {
                        let (nz, nx) = (neg(self, z), neg(self, x));
                        let (mx, mz) = (minus(self, x), minus(self, z));
                        let zf = self.s.m.select(c, nz, mx, x);
                        let xf = self.s.m.select(c, nx, z, mz);
                        pick(self, zf, x, xf)
                    }
                    "v_cubetc_f32" => {
                        let ny = neg(self, y);
                        let (my, mz) = (minus(self, y), minus(self, z));
                        let yf = self.s.m.select(c, ny, mz, z);
                        pick(self, my, yf, my)
                    }
                    _ => {
                        let t = pick(self, z, y, x);
                        let two = self.s.m.f32(2.0f32.to_bits());
                        self.s.m.bin(c, Bin::Mul, t, two)
                    }
                };
                float(self, r)
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" => {
                // M0 indexes the source (movrels), the destination (movreld)
                // or both, from the encoded register up to the program's
                // VGPR count (the registers the instruction reads or writes).
                let m0 = self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("M0")?)?;
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("an M0-relative move");
                };
                let indexed_src = name != "v_movreld_b32";
                let value = if indexed_src {
                    let mut r = self.s.m.i32(0);
                    for k in 0..=(crate::ir::MAX_VGPRS - 1).saturating_sub(sreg) {
                        let Some(x) = inst.read(Reg::V(sreg + k)) else {
                            break;
                        };
                        let x = self.i32_of(x)?;
                        let kk = self.s.m.i32(u32::from(k));
                        let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                        r = self.s.m.select(c, is, x, r);
                    }
                    r
                } else {
                    s(self, 0)?
                };
                if name == "v_movrels_b32" {
                    return int(self, value);
                }
                for k in 0..=(crate::ir::MAX_VGPRS - 1).saturating_sub(dreg) {
                    let Some(_) = inst.write(Reg::V(dreg + k)) else {
                        break;
                    };
                    let old = match inst.read(Reg::V(dreg + k)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let kk = self.s.m.i32(u32::from(k));
                    let is = self.s.m.cmp(c, pred::EQ, m0, kk);
                    let x = self.s.m.select(c, is, value, old);
                    self.write_placed(inst, Reg::V(dreg + k), x, guard);
                }
                Ok(())
            }
            "v_swap_b32" => {
                let (
                    Some(&Operand::Vector { reg: sreg, .. }),
                    Some(Operand::Vector { reg: dreg, .. }),
                ) = (v.src.first(), v.dst)
                else {
                    return Err("v_swap_b32");
                };
                let a = self.i32_of(inst.read(Reg::V(dreg)).ok_or("v_swap_b32")?)?;
                let b = self.i32_of(inst.read(Reg::V(sreg)).ok_or("v_swap_b32")?)?;
                self.write_placed(inst, Reg::V(dreg), b, guard);
                if dreg != sreg {
                    self.write_placed(inst, Reg::V(sreg), a, guard);
                }
                Ok(())
            }
            "v_ffbh_u32" | "v_ffbh_i32" => {
                // Counted from the top bit, -1 when none (DXIL's too).
                let a = s(self, 0)?;
                let op = if name == "v_ffbh_u32" { 33 } else { 34 };
                let r = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, op, &[a]);
                int(self, r)
            }
            "v_mov_b32" => {
                if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
                    let a = f(self, 0)?;
                    return float(self, a);
                }
                let a = s(self, 0)?;
                int(self, a)?;
                if self.native_16bit
                    && guard.is_none()
                    && self.src0.is_none()
                    && Self::sdwa_dst(inst).is_none()
                    && Self::sdwa_src(inst, 0).is_none()
                    && let Some(Operand::Vector { reg: dreg, .. }) = v.dst
                    && let Some(new) = inst.write(Reg::V(dreg))
                    && let Some(op) = v.src.first()
                {
                    let src_reg = match *op {
                        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
                        Operand::Scalar { code, .. } if code != NULL => Some(Reg::S(code)),
                        _ => None,
                    };
                    if let Some(sr) = src_reg
                        && let Some(old) = inst.read(sr)
                    {
                        for high in [false, true] {
                            if let Some(&h) = self.half_floats.get(&(old, high)) {
                                self.half_floats.insert((new, high), h);
                            }
                            if let Some(&h) = self.half_ints.get(&(old, high)) {
                                self.half_ints.insert((new, high), h);
                            }
                        }
                    }
                }
                Ok(())
            }
            "v_add_f32" | "v_sub_f32" | "v_subrev_f32" | "v_mul_f32" | "v_mul_legacy_f32"
            | "v_max_f32" | "v_min_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let r = match name {
                    "v_add_f32" => self.s.m.bin(c, Bin::Add, a, bb),
                    "v_sub_f32" => self.s.m.bin(c, Bin::Sub, a, bb),
                    "v_subrev_f32" => self.s.m.bin(c, Bin::Sub, bb, a),
                    "v_mul_f32" => self.s.m.bin(c, Bin::Mul, a, bb),
                    "v_mul_legacy_f32" => self.legacy_mul(a, bb),
                    "v_max_f32" => self.max_min(true, a, bb),
                    _ => self.max_min(false, a, bb),
                };
                float(self, r)
            }
            "v_fma_f32" | "v_fmaak_f32" | "v_fmamk_f32" => {
                // shortcut: DXIL has no fused f32 multiply-add; FMad lets the driver fuse.
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = self.fmad(a, bb, cc);
                float(self, r)
            }
            "v_div_scale_f32" => {
                // RDNA2 ISA: src0 = value to scale, src1 = denominator, src2 = numerator.
                let (a, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (ai, ni, di) = (self.as_int(a), self.as_int(num), self.as_int(den));
                let (k23, k255, kabs) = (
                    self.s.m.i32(23),
                    self.s.m.i32(0xFF),
                    self.s.m.i32(0x7FFF_FFFF),
                );
                let (zero, k23_exp, k232_exp, k96) = (
                    self.s.m.i32(0),
                    self.s.m.i32(23),
                    self.s.m.i32(232),
                    self.s.m.i32(96),
                );
                let exp_of = |l: &mut Self, x: V| {
                    let s = l.s.m.bin(c, Bin::LShr, x, k23);
                    l.s.m.bin(c, Bin::And, s, k255)
                };
                let (e1, e2) = (exp_of(self, ni), exp_of(self, di));
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let z1 = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let z2 = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let any_zero = self.s.m.bin(c, Bin::Or, z1, z2);
                let special = {
                    let s1 = self.s.m.cmp(c, pred::EQ, e1, k255);
                    let s2 = self.s.m.cmp(c, pred::EQ, e2, k255);
                    let a12 = self.s.m.bin(c, Bin::Or, s1, s2);
                    self.s.m.bin(c, Bin::Or, a12, any_zero)
                };
                let is_den = self.s.m.cmp(c, pred::EQ, ai, di);
                let diff = self.s.m.bin(c, Bin::Sub, e2, e1);
                let den_tiny = self.s.m.cmp(c, pred::IULE, e2, k23_exp);
                let den_huge = self.s.m.cmp(c, pred::IUGE, e2, k232_exp);
                let num_tiny_exp = self.s.m.cmp(c, pred::IULE, e1, k23_exp);
                let num_huge = self.s.m.cmp(c, pred::IUGE, e1, k232_exp);
                let num_gap = self.s.m.cmp(c, pred::SGE, diff, k96);
                let not_den_huge = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, den_huge, t)
                };
                let num_gap = self.s.m.bin(c, Bin::And, num_gap, not_den_huge);
                let num_tiny = self.s.m.bin(c, Bin::Or, num_tiny_exp, num_gap);
                let up_raw = self.s.m.select(c, is_den, den_tiny, num_tiny);
                let dn_raw = self.s.m.select(c, is_den, den_huge, num_huge);
                let not_special = {
                    let t = self.s.m.bool(true);
                    self.s.m.bin(c, Bin::Xor, special, t)
                };
                let up = self.s.m.bin(c, Bin::And, up_raw, not_special);
                let dn = self.s.m.bin(c, Bin::And, dn_raw, not_special);
                let uncancelled = {
                    let x_tiny = self.s.m.bin(c, Bin::Xor, den_tiny, num_tiny);
                    let x_huge = self.s.m.bin(c, Bin::Xor, den_huge, num_huge);
                    self.s.m.bin(c, Bin::Or, x_tiny, x_huge)
                };
                let flag_raw = self.s.m.select(c, is_den, uncancelled, up_raw);
                let flag = self.s.m.bin(c, Bin::And, flag_raw, not_special);
                let k_up = self.s.m.f32(0x5F80_0000);
                let k_dn = self.s.m.f32(0x1F80_0000);
                let a_up = self.s.m.bin(c, Bin::Mul, a, k_up);
                let a_dn = self.s.m.bin(c, Bin::Mul, a, k_dn);
                let r = self.s.m.select(c, dn, a_dn, a);
                let r = self.s.m.select(c, up, a_up, r);
                let qnan = self.s.m.f32(0x7FC0_0000);
                let r = self.s.m.select(c, any_zero, qnan, r);
                float(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, flag);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_div_fmas_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = inst
                    .read(Reg::S(crate::ir::VCC))
                    .and_then(|v| self.x.st.masks.get(&v).copied())
                    .ok_or("v_div_fmas_f32 without VCC")?;
                let vcc = self.boolean(m, c)?;
                let tmp = self.fmad(a, bb, cc);
                let ci = self.as_int(cc);
                let (k23, k255, k128) = (self.s.m.i32(23), self.s.m.i32(0xFF), self.s.m.i32(128));
                let sh = self.s.m.bin(c, Bin::LShr, ci, k23);
                let exp = self.s.m.bin(c, Bin::And, sh, k255);
                let exp_ge = self.s.m.cmp(c, pred::IUGE, exp, k128);
                let (k_up, k_dn) = (self.s.m.f32(0x5F80_0000), self.s.m.f32(0x1F80_0000));
                let scale = self.s.m.select(c, exp_ge, k_up, k_dn);
                let scaled = self.s.m.bin(c, Bin::Mul, tmp, scale);
                let r = self.s.m.select(c, vcc, scaled, tmp);
                float(self, r)
            }
            "v_div_fixup_f32" => {
                if self.idiom && self.div_idioms.contains(&inst.machine.offset) {
                    let (den, num) = (f(self, 1)?, f(self, 2)?);
                    let r = self.s.m.bin(c, Bin::SDiv, num, den);
                    return float(self, r);
                }
                let (q, den, num) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let (qi, di, ni) = (self.as_int(q), self.as_int(den), self.as_int(num));
                let (ksign, kabs, kinf) = (
                    self.s.m.i32(0x8000_0000),
                    self.s.m.i32(0x7FFF_FFFF),
                    self.s.m.i32(0x7F80_0000),
                );
                let (kqnan_bit, kneg_qnan, zero) = (
                    self.s.m.i32(0x0040_0000),
                    self.s.m.i32(0xFFC0_0000),
                    self.s.m.i32(0),
                );
                let sign = {
                    let x = self.s.m.bin(c, Bin::Xor, ni, di);
                    self.s.m.bin(c, Bin::And, x, ksign)
                };
                let q_abs = self.s.m.bin(c, Bin::And, qi, kabs);
                let d_abs = self.s.m.bin(c, Bin::And, di, kabs);
                let n_abs = self.s.m.bin(c, Bin::And, ni, kabs);
                let q_nan = self.s.m.cmp(c, pred::IUGT, q_abs, kinf);
                let d_nan = self.s.m.cmp(c, pred::IUGT, d_abs, kinf);
                let n_nan = self.s.m.cmp(c, pred::IUGT, n_abs, kinf);
                let d_inf = self.s.m.cmp(c, pred::EQ, d_abs, kinf);
                let n_inf = self.s.m.cmp(c, pred::EQ, n_abs, kinf);
                let d_zero = self.s.m.cmp(c, pred::EQ, d_abs, zero);
                let n_zero = self.s.m.cmp(c, pred::EQ, n_abs, zero);
                let both_inf = self.s.m.bin(c, Bin::And, n_inf, d_inf);
                let both_zero = self.s.m.bin(c, Bin::And, n_zero, d_zero);
                let invalid = self.s.m.bin(c, Bin::Or, both_inf, both_zero);
                let make_inf = self.s.m.bin(c, Bin::Or, n_inf, d_zero);
                let make_zero = self.s.m.bin(c, Bin::Or, d_inf, n_zero);
                let signed_q = self.s.m.bin(c, Bin::Or, sign, q_abs);
                let signed_inf = self.s.m.bin(c, Bin::Or, sign, kinf);
                let n_qnan = self.s.m.bin(c, Bin::Or, ni, kqnan_bit);
                let d_qnan = self.s.m.bin(c, Bin::Or, di, kqnan_bit);
                // Priority (highest to lowest): n_nan, d_nan, invalid (0/0 or
                // Inf/Inf), make_inf (n_inf or d_zero), make_zero (d_inf or
                // n_zero), q_nan (overflowed quotient -> signed Inf), signed_q.
                // `q_nan` must stay below `make_zero` because `v_div_scale_f32`
                // and `v_fma_f32(-Inf, 0, 1)` produce qNaN on `0 / x` and `x / Inf`.
                let r = self.s.m.select(c, q_nan, signed_inf, signed_q);
                let r = self.s.m.select(c, make_zero, sign, r);
                let r = self.s.m.select(c, make_inf, signed_inf, r);
                let r = self.s.m.select(c, invalid, kneg_qnan, r);
                let r = self.s.m.select(c, d_nan, d_qnan, r);
                let r = self.s.m.select(c, n_nan, n_qnan, r);
                let rf = self.as_float(r);
                float(self, rf)
            }
            "v_fmac_f32" | "v_mac_f32" | "v_mac_legacy_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let acc = inst.read(Reg::V(reg)).ok_or("an accumulator")?;
                let acc = match self.floats.get(&acc) {
                    Some(&x) => x,
                    None => {
                        let x = self.i32_of(acc)?;
                        self.as_float(x)
                    }
                };
                let r = match name {
                    "v_fmac_f32" => self.fmad(a, bb, acc),
                    "v_mac_f32" => {
                        let m = self.s.m.bin(c, Bin::Mul, a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                    _ => {
                        let m = self.legacy_mul(a, bb);
                        self.s.m.bin(c, Bin::Add, m, acc)
                    }
                };
                float(self, r)
            }
            "v_mad_f32" | "v_madak_f32" | "v_madmk_f32" | "v_mad_legacy_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let m = if name == "v_mad_legacy_f32" {
                    self.legacy_mul(a, bb)
                } else {
                    self.s.m.bin(c, Bin::Mul, a, bb)
                };
                let r = self.s.m.bin(c, Bin::Add, m, cc);
                float(self, r)
            }
            "v_max3_f32" | "v_min3_f32" | "v_med3_f32" => {
                let (a, bb, cc) = (f(self, 0)?, f(self, 1)?, f(self, 2)?);
                let r = match name {
                    "v_max3_f32" => {
                        let t = self.max_min(true, a, bb);
                        self.max_min(true, t, cc)
                    }
                    "v_min3_f32" => {
                        let t = self.max_min(false, a, bb);
                        self.max_min(false, t, cc)
                    }
                    _ => self.med3(a, bb, cc),
                };
                float(self, r)
            }
            "v_rcp_f32" | "v_rcp_iflag_f32" => {
                // shortcut: the hardware reciprocal is approximate (1 ULP); this divides.
                let a = f(self, 0)?;
                let one = self.s.m.f32(1.0f32.to_bits());
                let r = self.s.m.bin(c, Bin::SDiv, one, a);
                float(self, r)
            }
            "v_rsq_f32" | "v_sqrt_f32" | "v_log_f32" | "v_exp_f32" | "v_fract_f32"
            | "v_trunc_f32" | "v_floor_f32" | "v_ceil_f32" | "v_rndne_f32" | "v_sin_f32"
            | "v_cos_f32" => {
                let a = f(self, 0)?;
                let op = match name {
                    "v_rsq_f32" => 25,
                    "v_sqrt_f32" => 24,
                    "v_log_f32" => 23,
                    "v_exp_f32" => 21,
                    "v_fract_f32" => 22,
                    "v_trunc_f32" => 29,
                    "v_floor_f32" => 27,
                    "v_ceil_f32" => 28,
                    "v_rndne_f32" => 26,
                    "v_sin_f32" => 13,
                    _ => 12,
                };
                let r = match op {
                    12 | 13 => self.trig_turns(a, op == 12),
                    22 => self.fract(a, 1.0, f32::from_bits(0x3F7F_FFFF)),
                    23 if super::precise_log() => self.log2_near_one(a),
                    _ => self.unary(op, a),
                };
                float(self, r)
            }
            "v_cvt_i32_f32" | "v_cvt_u32_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => {
                let mut a = f(self, 0)?;
                if name == "v_cvt_rpi_i32_f32" {
                    let h = self.s.m.f32(0.5f32.to_bits());
                    a = self.s.m.bin(c, Bin::Add, a, h);
                }
                if name != "v_cvt_i32_f32" && name != "v_cvt_u32_f32" {
                    a = self.unary(27, a);
                }
                // D3D's conversions saturate and give 0 for NaN, as the
                // hardware does (checked on the RX 6700 XT and WARP).
                let op = if name == "v_cvt_u32_f32" {
                    Cast::FpToUi
                } else {
                    Cast::FpToSi
                };
                let r = self.s.m.cast(c, op, a, self.s.t.i32);
                int(self, r)
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // Each lane reads src0 of a lane of its own 32-lane half,
                // picked by nibble (lane & 15) of {src2, src1}: within its
                // own row of 16 (`v_permlane16`) or the other row of its
                // half (`v_permlanex16`). The pick stays inside a half, so a
                // console wave of 64 run as two host waves of 32 needs no
                // exchange.
                // shortcut (unless `VICTORY_SHADER_PERMLANE_FI=1`,
                // [`super::shader_permlane_fi`]): a source lane with EXEC clear
                // is read as the host gives it (the console keeps vdst unless
                // op_sel's fetch inactive bit is set).
                self.cross_lane(false)?;
                let x = s(self, 0)?;
                let (s1, s2) = (s(self, 1)?, s(self, 2)?);
                let i32t = self.s.t.i32;
                let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
                let [k15, k8, k7, k2, k16, not31, not15] =
                    [15, 8, 7, 2, 16, !31, !15].map(|x| self.s.m.i32(x));
                let low = self.s.m.bin(c, Bin::And, lane, k15);
                // nibble `low` of the 64-bit selector: src1 holds lanes 0-7
                let hi_word = self.s.m.cmp(c, pred::IUGE, low, k8);
                let word = self.s.m.select(c, hi_word, s2, s1);
                let n = self.s.m.bin(c, Bin::And, low, k7);
                let sh = self.s.m.bin(c, Bin::Shl, n, k2);
                let pick = self.s.m.bin(c, Bin::LShr, word, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, k15);
                let row = if name == "v_permlanex16_b32" {
                    // the other row of this half
                    let half = self.s.m.bin(c, Bin::And, lane, not31);
                    let other = self.s.m.bin(c, Bin::And, lane, k16);
                    let other = self.s.m.bin(c, Bin::Xor, other, k16);
                    self.s.m.bin(c, Bin::Or, half, other)
                } else {
                    self.s.m.bin(c, Bin::And, lane, not15)
                };
                let from = self.s.m.bin(c, Bin::Or, row, pick);
                let r = self.read_lane(x, from);
                // OP_SEL[0] fetch inactive: the source lane is read whatever its EXEC bit (here,
                // where guards are selects, it computed `x` too). Else a source lane outside EXEC
                // (guard clear, or a lane that is elsewhere) supplies nothing: the lane keeps
                // its old destination, or gets 0 with OP_SEL[1] bound_ctrl.
                let (fetch_inactive, bound_ctrl) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
                let r = if super::shader_permlane_fi() && !fetch_inactive && self.twin.is_none() {
                    let here = guard.unwrap_or_else(|| self.s.m.bool(true));
                    let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                    let ballot = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[here]);
                    let (lo, hi) = (self.s.m.extract(c, ballot, 0), self.s.m.extract(c, ballot, 1));
                    let (k31, k32, one) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(1));
                    let upper = self.s.m.cmp(c, pred::IUGE, from, k32);
                    let word = self.s.m.select(c, upper, hi, lo);
                    let bit = self.s.m.bin(c, Bin::And, from, k31);
                    let bit = self.s.m.bin(c, Bin::LShr, word, bit);
                    let bit = self.s.m.bin(c, Bin::And, bit, one);
                    let z = self.s.m.i32(0);
                    let active = self.s.m.cmp(c, pred::NE, bit, z);
                    let otherwise = if bound_ctrl {
                        z
                    } else {
                        let Some(Operand::Vector { reg, .. }) = v.dst else {
                            return Err("a permute result outside a VGPR");
                        };
                        match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                            Some(Ok(old)) => old,
                            // (no value before: the validator refuses reads of undef)
                            _ => z,
                        }
                    };
                    self.s.m.select(c, active, r, otherwise)
                } else {
                    r
                };
                int(self, r)
            }
            "v_cvt_f32_i32" | "v_cvt_f32_u32" | "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1"
            | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
                let mut a = s(self, 0)?;
                if let Some(n) = name.strip_prefix("v_cvt_f32_ubyte") {
                    let sh = self.s.m.i32(8 * u32::from(n.as_bytes()[0] - b'0'));
                    let ff = self.s.m.i32(0xff);
                    a = self.s.m.bin(c, Bin::LShr, a, sh);
                    a = self.s.m.bin(c, Bin::And, a, ff);
                }
                let op = if name == "v_cvt_f32_i32" {
                    Cast::SiToFp
                } else {
                    Cast::UiToFp
                };
                let r = self.s.m.cast(c, op, a, self.s.t.f32);
                float(self, r)
            }
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                // Each source is f32, or with op_sel_hi the low (op_sel: high)
                // f16 half; neg_hi is the absolute value here.
                let mut xs = Vec::new();
                for i in 0..3 {
                    let op = v.src.get(i).ok_or("a missing operand")?;
                    let mut x = if v.opsel_hi >> i & 1 != 0 {
                        let high = v.opsel >> i & 1 != 0;
                        if self.native_16bit
                            && let Some(h) = self.cached_f16_op(inst, op, high, false)
                        {
                            self.s.m.cast(c, Cast::FpExt, h, self.s.t.f32)
                        } else {
                            let x = self.f16_operand(inst, op)?;
                            let h = if high {
                                let k16 = self.s.m.i32(16);
                                self.s.m.bin(c, Bin::LShr, x, k16)
                            } else {
                                x
                            };
                            self.s
                                .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[h])
                        }
                    } else {
                        let x = self.operand(inst, op)?;
                        self.as_float(x)
                    };
                    if v.neg_hi >> i & 1 != 0 {
                        x = self.unary(6, x);
                    }
                    if v.neg >> i & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        x = self.s.m.bin(c, Bin::Sub, z, x);
                    }
                    xs.push(x);
                }
                let mut r = self.fmad(xs[0], xs[1], xs[2]);
                if name == "v_fma_mix_f32" {
                    return float(self, r);
                }
                if v.clamp {
                    r = self.unary(7, r);
                }
                // The f16 result goes to one half; the other half stays.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a mixed-precision result");
                };
                // (a first interpolation half held there before keeps nothing anyone reads:
                // its pair is evaluated by the second half, and code reads the f16 result's
                // half of the register)
                let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    Some(Err(FIRST_HALF)) | None => self.s.m.i32(0),
                    Some(Err(why)) => return Err(why),
                };
                let high = name == "v_fma_mixhi_f16";
                let dst_uses_16 = inst
                    .write(Reg::V(reg))
                    .is_some_and(|w| self.uses_16bit.contains(&w));
                if self.native_16bit && !f16_nearest_on() && dst_uses_16 {
                    let half_ty = self.s.m.half();
                    let h = self.s.m.cast(c, Cast::FpTrunc, r, half_ty);
                    let i16t = self.s.m.int(16);
                    let hb = self.s.m.cast(c, Cast::Bitcast, h, i16t);
                    let hz = self.s.m.cast(c, Cast::ZExt, hb, self.s.t.i32);
                    let (keep, placed) = if high {
                        let k16 = self.s.m.i32(16);
                        (0xFFFF, self.s.m.bin(c, Bin::Shl, hz, k16))
                    } else {
                        (0xFFFF_0000, hz)
                    };
                    let keep = self.s.m.i32(keep);
                    let old_masked = self.s.m.bin(c, Bin::And, old, keep);
                    let x = self.s.m.bin(c, Bin::Or, old_masked, placed);
                    self.write(inst, Reg::V(reg), x, guard);
                    if guard.is_none()
                        && let Some(new) = inst.write(Reg::V(reg))
                    {
                        self.half_floats.insert((new, high), h);
                        if let Some(prev) = inst.read(Reg::V(reg)) {
                            if let Some(&other) = self.half_floats.get(&(prev, !high)) {
                                self.half_floats.insert((new, !high), other);
                            }
                            if let Some(&other) = self.half_ints.get(&(prev, !high)) {
                                self.half_ints.insert((new, !high), other);
                            }
                        }
                    }
                    return Ok(());
                }
                let h = self
                    .s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[r]);
                let (keep, h) = if high {
                    let k16 = self.s.m.i32(16);
                    (0xFFFF, self.s.m.bin(c, Bin::Shl, h, k16))
                } else {
                    (0xFFFF_0000, h)
                };
                let keep = self.s.m.i32(keep);
                let old = self.s.m.bin(c, Bin::And, old, keep);
                let x = self.s.m.bin(c, Bin::Or, old, h);
                self.write(inst, Reg::V(reg), x, guard);
                Ok(())
            }
            "v_cvt_pkrtz_f16_f32" => {
                let (a, bb) = (f(self, 0)?, f(self, 1)?);
                let lo = self.f16_toward_zero(a);
                let hi = self.f16_toward_zero(bb);
                let sh = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, hi, sh);
                let r = self.s.m.bin(c, Bin::Or, lo, hi);
                int(self, r)
            }
            "v_cvt_f16_f32" if v.opsel == 0 => {
                // Rounded to nearest even (the MODE default) into the low half.
                let a = f(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, self.s.t.i32, 130, &[a]);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a 16-bit result outside a VGPR");
                };
                let r = self.low_half(inst, reg, r);
                int(self, r)
            }
            "v_pack_b32_f16" => {
                // Two f16 sources (op_sel: their high halves; abs and neg on
                // the sign bit) into the low and high half.
                let pack_native = self.native_16bit && {
                    let dst_wants = match v.dst {
                        Some(Operand::Vector { reg, .. }) => inst
                            .write(Reg::V(reg))
                            .is_some_and(|w| self.uses_16bit.contains(&w)),
                        _ => false,
                    };
                    let srcs_cached = (0..2).all(|k| {
                        v.src.get(k).is_some_and(|op| {
                            self.cached_f16_op(inst, op, v.opsel >> k & 1 != 0, false)
                                .is_some()
                        })
                    });
                    dst_wants || srcs_cached
                };
                if pack_native {
                    if v.clamp || v.omod != 0 {
                        return Err("integer output modifiers");
                    }
                    let Some(Operand::Vector { reg, .. }) = v.dst else {
                        return Err("a packed result outside a VGPR");
                    };
                    let half_ty = self.s.m.half();
                    let mut hs = [self.s.m.f16(0); 2];
                    for k in 0..2 {
                        let op = v.src.get(k).ok_or("a missing operand")?;
                        let high = v.opsel >> k & 1 != 0;
                        let h = if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 {
                            let mut b = self.half_i16_from_op(inst, op, high, true, false)?;
                            if v.abs >> k & 1 != 0 {
                                let m = self.s.m.i16(0x7FFF);
                                b = self.s.m.bin(c, Bin::And, b, m);
                            }
                            if v.neg >> k & 1 != 0 {
                                let sign = self.s.m.i16(0x8000);
                                b = self.s.m.bin(c, Bin::Xor, b, sign);
                            }
                            self.s.m.cast(c, Cast::Bitcast, b, half_ty)
                        } else {
                            self.half_f16_from_op(inst, op, high, false)?
                        };
                        hs[k] = h;
                    }
                    self.write_packed_16(inst, reg, hs[0], hs[1], true, guard);
                    return Ok(());
                }
                let mut halves = Vec::new();
                for k in 0..2 {
                    let op = v.src.get(k).ok_or("a missing operand")?;
                    let mut x = self.f16_operand(inst, op)?;
                    if v.opsel >> k & 1 != 0 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    let mask = if v.abs >> k & 1 != 0 { 0x7FFF } else { 0xFFFF };
                    let mask = self.s.m.i32(mask);
                    x = self.s.m.bin(c, Bin::And, x, mask);
                    if v.neg >> k & 1 != 0 {
                        let sign = self.s.m.i32(0x8000);
                        x = self.s.m.bin(c, Bin::Xor, x, sign);
                    }
                    halves.push(x);
                }
                let k16 = self.s.m.i32(16);
                let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
                let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
                int(self, r)
            }
            "v_cvt_f32_f16" if v.opsel == 0 => {
                let a = s(self, 0)?;
                let r = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, self.s.t.f32, 131, &[a]);
                float(self, r)
            }
            "v_cndmask_b32" => {
                let mask = match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                    _ => None,
                };
                const UNTRACKED: Why = "a select on an untracked mask";
                let cond = match mask.and_then(|m| self.x.st.masks.get(&m).copied()) {
                    Some(m) => self.boolean(m, c)?,
                    // A mask the code holds as a number (a constant bit
                    // pattern: every other lane, every other pair...):
                    // this lane's bit of it. Exact where host lanes are
                    // the console's.
                    None if self.mask_data == MaskData::Console => {
                        // Each host wave taken as a wave of its own has no
                        // console lane numbers to pick the bits by.
                        // (approximate mode: lanes numbered by the group's flat thread
                        // index, the console's numbering where its waves run consecutive
                        // threads, as compute and mesh groups do)
                        let threads = matches!(self.x.native.stage, HwStage::Cs | HwStage::Ms);
                        if self.local && !(self.local_any && threads) {
                            return Err("a constant lane mask in a half-wave");
                        }
                        let m = mask.ok_or(UNTRACKED)?;
                        let lo = self.i32_of(m).map_err(|_| UNTRACKED)?;
                        // wave64: the register after it holds lanes 32-63.
                        let high = match v.src.get(2) {
                            Some(&Operand::Scalar { code, .. }) if self.x.native.wave64 => {
                                Some(inst.read(Reg::S(code + 1)).ok_or(UNTRACKED)?)
                            }
                            _ => None,
                        };
                        let hi = match high {
                            Some(h) => Some(self.i32_of(h).map_err(|_| UNTRACKED)?),
                            None => None,
                        };
                        self.cross_lane(false)?;
                        self.lane_bit(c, lo, hi)
                    }
                    None => return Err(UNTRACKED),
                };
                if v.abs != 0 || v.neg != 0 {
                    let (a, bb) = (f(self, 0)?, f(self, 1)?);
                    let r = self.s.m.select(c, cond, bb, a);
                    return float(self, r);
                }
                let (a, bb) = (s(self, 0)?, s(self, 1)?);
                let r = self.s.m.select(c, cond, bb, a);
                int(self, r)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32"
            | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                // The carry (borrow) out is a lane mask: this lane's bit.
                let (mut a, mut bb) = (s(self, 0)?, s(self, 1)?);
                if name.contains("subrev") {
                    std::mem::swap(&mut a, &mut bb);
                }
                let cin = if name.ends_with("_ci_u32") {
                    let m = match v.src.get(2) {
                        Some(&Operand::Scalar { code, .. }) => inst.read(Reg::S(code)),
                        _ => None,
                    };
                    let m = m
                        .and_then(|m| self.x.st.masks.get(&m).copied())
                        .ok_or("a carry-in from an untracked mask")?;
                    Some(self.boolean(m, c)?)
                } else {
                    None
                };
                let (r, carry) = self.add_sub_carry(c, name.starts_with("v_add"), a, bb, cin);
                int(self, r)?;
                if let Some(Operand::Scalar { code, .. }) = v.carry
                    && let Some(w) = inst.write(Reg::S(code))
                {
                    self.lane_bits.insert(w, carry);
                }
                for &(_, w) in &inst.writes {
                    self.vals
                        .entry(w)
                        .or_insert(Val::Missing("a lane mask read as data"));
                }
                Ok(())
            }
            "v_readlane_b32" => {
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                // A computed lane in a pixel or vertex program is a host lane
                // (from a mask or `v_mbcnt`); a constant one is the console's.
                if self.mask_data == MaskData::Host && !matches!(lane, V::Const(_)) {
                    self.s.flags |= flags::WAVE_OPS;
                } else {
                    self.cross_lane(false)?;
                }
                if let Some(slot) = self.exchange.as_ref().map(|e| e.0) {
                    if self.local && self.local_any {
                        // this host wave's lane of that number (lanes 32..63 are 0..31 here)
                        let k31 = self.s.m.i32(31);
                        let here = self.s.m.bin(self.cur, Bin::And, lane, k31);
                        let r = self.read_lane(a, here);
                        return int(self, r);
                    }
                    if self.local {
                        return Err("a lane read in a half-wave");
                    }
                    if self.exchange.as_ref().is_some_and(|e| e.1) {
                        // a group of 32 or fewer: the lane is in this host wave
                        let r = self.read_lane(a, lane);
                        return int(self, r);
                    }
                    // the lane that holds it may be in the other host wave: it gives it through LDS
                    if !self.all_lanes(self.cur_ir) {
                        need(self.cur_ir);
                        return Err("a lane read where not every lane runs");
                    }
                    let cl = self.console_lane();
                    let is = self.s.m.cmp(self.cur, pred::EQ, cl, lane);
                    let pair = self.exchange_pair(slot);
                    let ping_pong = self.exchange_mode == ExchangeMode::PingPongPair;
                    let k = if ping_pong {
                        let p = self.exchange_parity.expect("exchange parity");
                        let two = self.s.m.i32(2);
                        let off = self.s.m.bin(self.cur, Bin::Shl, p, two);
                        self.s.m.bin(self.cur, Bin::Add, pair, off)
                    } else {
                        pair
                    };
                    let at = self.begin_guarded(Some(is));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, k);
                    self.s.m.store(self.cur, ptr, a);
                    self.end_guarded(at, &[]);
                    let c2 = self.cur;
                    self.group_sync(c2);
                    let ptr = self.s.m.element(c2, lds, k);
                    let r = self.s.m.load(c2, ptr);
                    if ping_pong {
                        let p = self.exchange_parity.expect("exchange parity");
                        let one = self.s.m.i32(1);
                        self.exchange_parity = Some(self.s.m.bin(c2, Bin::Xor, p, one));
                    } else {
                        self.group_sync(c2);
                    }
                    return int(self, r);
                }
                let r = self.read_lane(a, lane);
                int(self, r)
            }
            "v_writelane_b32" => {
                // The lane given takes the scalar; the others keep their value.
                let (a, lane) = (s(self, 0)?, s(self, 1)?);
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("a lane write");
                };
                let old = match inst.read(Reg::V(reg)) {
                    Some(o) => self.i32_of(o)?,
                    None => self.s.m.i32(0),
                };
                self.cross_lane(false)?;
                if self.local && !self.local_any {
                    return Err("a lane write in a half-wave");
                }
                let me = self.console_lane();
                // (the paired form: a wave64 lane select takes the low six bits)
                let lane = match self.twin {
                    Some(_) => {
                        let k63 = self.s.m.i32(63);
                        self.s.m.bin(c, Bin::And, lane, k63)
                    }
                    None => lane,
                };
                let is = self.s.m.cmp(c, pred::EQ, me, lane);
                let r = self.s.m.select(c, is, a, old);
                // RDNA 2 ISA §12.12, opcode 865: "Ignores exec mask" (VICTORY_WRITELANE_ALL=1;
                // the lane outside EXEC kept its old value before).
                let g = if super::shader_writelane_all() { None } else { guard };
                self.write_i(inst, r, g)
            }
            "v_readfirstlane_b32"
                if inst
                    .writes
                    .first()
                    .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)) =>
            {
                // A waterfall loop's read of a descriptor dword: the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32"
                if matches!(v.src.first(), Some(&Operand::Vector { reg, .. })
                    if inst.read(Reg::V(reg)).is_some_and(|x| self.own_bits.alike.contains(&x))) =>
            {
                // The bits a loop over a wave OR has still to visit (`own_bits`): every lane of
                // the host wave holds the same, so the first lane's is the lane's own.
                let a = s(self, 0)?;
                int(self, a)
            }
            "v_readfirstlane_b32" => {
                let a = s(self, 0)?;
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let alike = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => {
                        inst.read(Reg::V(reg)).is_some_and(|x| self.uniform.contains(&x))
                    }
                    _ => true,
                };
                let halves = self.exchange.as_ref().is_some_and(|e| !e.1) && !self.local;
                // Alike in every lane the console runs: threads past a DispatchX count
                // (`partial_active`) skipped the LDS and memory reads it is made of and hold
                // another value, so the first lane is the first of the others (the structure
                // builder's prefix sums: `s17 + lds[s18 * 4]`; fxceless 1320dfd7).
                let guard = match (guard, self.partial_active) {
                    (g, Some(on)) if halves && alike => {
                        Some(g.map_or(on, |g| self.s.m.bin(self.cur, Bin::And, g, on)))
                    }
                    (g, _) => g,
                };
                let (mine, any) = self.first_lane(a, guard);
                let r = if halves && !alike {
                    if !self.all_lanes(self.cur_ir) {
                        // shortcut: `VICTORY_FIRSTLANE_OWN=1` takes the host wave's own
                        // first lane, exact when the value is the same in every lane of
                        // the console wave (the ray-tracing builder's scans read a sum of
                        // scalars this way, inside a loop whose exit is per console wave).
                        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        if *OWN.get_or_init(|| std::env::var_os("VICTORY_FIRSTLANE_OWN").is_some_and(|v| v == "1")) {
                            return int(self, mine);
                        }
                        need(self.cur_ir);
                        return Err("a first-lane read where not every lane runs");
                    }
                    let c = self.cur;
                    if guard.is_none() && super::shader_opt() & super::bitcode::opt::FIRST != 0 {
                        // Every lane is in EXEC: the console's first lane is
                        // lane 0, which the lower half of every console wave
                        // has. No half needs to ask the other whether it has
                        // a lane (an exchange of the constant 1: two group
                        // barriers), and the lower half's value is the answer.
                        let (lo, _) = self.exchange_halves_inline(c, mine, true);
                        lo
                    } else {
                        let i32t = self.s.t.i32;
                        let has = self.s.m.cast(c, Cast::ZExt, any, i32t);
                        let ((lo_has, hi_has), (lo, hi)) =
                            self.exchange_halves_pair(c, has, mine);
                        let z = self.s.m.i32(0);
                        let in_lo = self.s.m.cmp(c, pred::NE, lo_has, z);
                        let in_hi = self.s.m.cmp(c, pred::NE, hi_has, z);
                        // neither half has a lane in EXEC: the console reads lane 0
                        let hi = self.s.m.select(c, in_hi, hi, lo);
                        self.s.m.select(c, in_lo, lo, hi)
                    }
                } else {
                    mine
                };
                let r = self.helper_reads_own(a, r);
                int(self, r)
            }
            _ => {
                let r = self.integer(inst, name)?;
                int(self, r)
            }
        }
    }

    /// A 64-bit source (a register pair; inline constants sign-extend).
    fn src64(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.abs >> k & 1 != 0 || v.neg >> k & 1 != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return Err("64-bit operand modifiers");
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        self.s.flags |= flags::INT64;
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let pair = |l: &mut Self, r: Reg, r1: Reg| -> Result<V, Why> {
            let lo = l.i32_of(inst.read(r).ok_or("an unread operand")?)?;
            let hi = l.i32_of(inst.read(r1).ok_or("an unread operand")?)?;
            Ok(l.join64(lo, hi))
        };
        match op {
            Operand::Vector { reg, .. } => pair(self, Reg::V(reg), Reg::V(reg + 1)),
            Operand::Scalar { code, .. } if code != NULL => {
                pair(self, Reg::S(code), Reg::S(code + 1))
            }
            Operand::Const(k @ 128..=208) => {
                let x = crate::resource::inline(k).ok_or("a special operand")?;
                Ok(self.s.m.int_const(i64t, i64::from(x as i32)))
            }
            _ => {
                // Literals and the null register: zero-extended.
                let x = self.operand(inst, &op)?;
                Ok(self.s.m.cast(c, Cast::ZExt, x, i64t))
            }
        }
    }

    fn join64(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let ty = self.s.m.int(64);
        let lo = self.s.m.cast(c, Cast::ZExt, lo, ty);
        let hi = self.s.m.cast(c, Cast::ZExt, hi, ty);
        let shift = self.s.m.int_const(ty, 32);
        let hi = self.s.m.bin(c, Bin::Shl, hi, shift);
        self.s.m.bin(c, Bin::Or, lo, hi)
    }

    /// The low and high dwords of an i64.
    fn split64(&mut self, x: V) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, x, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, x, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        (lo, hi)
    }

    /// Source `k` of a 16-bit operation in the low 16 bits (the rest 0):
    /// op_sel (or an SDWA word select) picks the high half; inline float
    /// constants are f16 values here.
    fn unary_f16(&mut self, op: u32, h: V) -> V {
        let half = self.s.m.half();
        self.s
            .op(self.cur, "unary.f16", Attr::ReadNone, half, op, &[h])
    }

    fn binary_f16(&mut self, op: u32, a: V, b: V) -> V {
        let half = self.s.m.half();
        self.s
            .op(self.cur, "binary.f16", Attr::ReadNone, half, op, &[a, b])
    }

    fn binary_i16(&mut self, op: u32, a: V, b: V) -> V {
        let i16t = self.s.m.int(16);
        self.s
            .op(self.cur, "binary.i16", Attr::ReadNone, i16t, op, &[a, b])
    }

    fn fmad_f16(&mut self, a: V, b: V, c: V) -> V {
        let half = self.s.m.half();
        self.s
            .op(self.cur, "tertiary.f16", Attr::ReadNone, half, 46, &[a, b, c])
    }

    fn is_nan_f16(&mut self, h: V) -> V {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let bits = self.s.m.cast(c, Cast::Bitcast, h, i16t);
        let mask = self.s.m.i16(0x7FFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mask);
        let inf = self.s.m.i16(0x7C00);
        self.s.m.cmp(c, pred::IUGT, abs, inf)
    }

    /// Native `half` hardware max/min matching RDNA2 §12.7 `V_MAX_F16`/`V_MIN_F16`.
    fn max_min_f16(&mut self, max: bool, a: V, b: V) -> V {
        let r = self.binary_f16(if max { 35 } else { 36 }, a, b);
        if self.idiom && !self.ieee_mode {
            return r;
        }
        let c = self.cur;
        let (i16t, half) = (self.s.m.int(16), self.s.m.half());
        let ia = self.s.m.cast(c, Cast::Bitcast, a, i16t);
        let ib = self.s.m.cast(c, Cast::Bitcast, b, i16t);
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let magnitude = self.s.m.i16(0x7FFF);
        let either = self.s.m.bin(c, Bin::And, either, magnitude);
        let zero = self.s.m.i16(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let signed = self.s.m.cast(c, Cast::Bitcast, sign, half);
        self.s.m.select(c, zeros, signed, r)
    }

    /// Native `half` median of three matching RDNA2 §12.12 `V_MED3_F16`.
    fn med3_f16(&mut self, a: V, b: V, third: V) -> V {
        let c = self.cur;
        if self.idiom && !self.ieee_mode {
            let vals = [a, b, third];
            let kbits = vals.map(|v| {
                self.s
                    .m
                    .half_value(v)
                    .filter(|&bits| (bits & 0x7FFF) <= 0x7C00)
            });
            let const_idx: Vec<usize> = (0..3).filter(|&k| kbits[k].is_some()).collect();
            if const_idx.len() >= 2 {
                let (i0, i1) = (const_idx[0], const_idx[1]);
                let x = vals[3 - i0 - i1];
                let (b0, b1) = (kbits[i0].unwrap(), kbits[i1].unwrap());
                let (f0, f1) = (
                    f32::from_bits(super::bitcode::Module::f16_to_f32_bits(b0)),
                    f32::from_bits(super::bitcode::Module::f16_to_f32_bits(b1)),
                );
                let swap = f0 > f1 || (f0 == 0.0 && f1 == 0.0 && b0 == 0 && b1 == 0x8000);
                let (lo_v, lo_b, hi_v, hi_b) = if swap {
                    (vals[i1], b1, vals[i0], b0)
                } else {
                    (vals[i0], b0, vals[i1], b1)
                };
                if lo_b == 0x0000 && hi_b == 0x3C00 {
                    return self.unary_f16(7, x);
                }
                let t = self.binary_f16(35, x, lo_v);
                return self.binary_f16(36, t, hi_v);
            }
            let lo = self.binary_f16(36, a, b);
            let hi = self.binary_f16(35, a, b);
            let t = self.binary_f16(36, hi, third);
            let median = self.binary_f16(35, lo, t);
            let least = self.binary_f16(36, lo, third);
            let mut nan: Option<V> = None;
            for (k, &v) in vals.iter().enumerate() {
                if kbits[k].is_some() {
                    continue;
                }
                let n = self.is_nan_f16(v);
                nan = Some(match nan {
                    None => n,
                    Some(prev) => self.s.m.bin(c, Bin::Or, prev, n),
                });
            }
            return match nan {
                None => median,
                Some(nan) => self.s.m.select(c, nan, least, median),
            };
        }
        let lo = self.binary_f16(36, a, b);
        let hi = self.binary_f16(35, a, b);
        let t = self.binary_f16(36, hi, third);
        let median = self.binary_f16(35, lo, t);
        let least = self.binary_f16(36, lo, third);
        let nan_a = self.is_nan_f16(a);
        let nan_b = self.is_nan_f16(b);
        let nan_3 = self.is_nan_f16(third);
        let nan_ab = self.s.m.bin(c, Bin::Or, nan_a, nan_b);
        let nan = self.s.m.bin(c, Bin::Or, nan_ab, nan_3);
        self.s.m.select(c, nan, least, median)
    }

    /// Native `half` `v_sin_f16`/`v_cos_f16`: cancels `theta * (1/2pi)` directly
    /// in `half`, otherwise widens to `f32` for exact `2*pi` range reduction.
    fn trig_turns_f16(&mut self, x: V, cosine: bool) -> V {
        const INV_2PI_F16: u16 = 0x3118;
        const NEG_INV_2PI_F16: u16 = 0xB118;
        let c = self.cur;
        if self.idiom {
            let op = if cosine { 12 } else { 13 };
            if let Some(theta) = self.s.m.mul_by_const_f16(x, INV_2PI_F16) {
                return self.unary_f16(op, theta);
            }
            if let Some(theta) = self.s.m.mul_by_const_f16(x, NEG_INV_2PI_F16) {
                let arg = if cosine {
                    theta
                } else {
                    let z = self.s.m.f16(0x8000);
                    self.s.m.bin(c, Bin::Sub, z, theta)
                };
                return self.unary_f16(op, arg);
            }
            if let Some(inner) = self.s.m.fneg_of_f16(x)
                && let Some(theta) = self.s.m.mul_by_const_f16(inner, INV_2PI_F16)
            {
                let arg = if cosine {
                    theta
                } else {
                    let z = self.s.m.f16(0x8000);
                    self.s.m.bin(c, Bin::Sub, z, theta)
                };
                return self.unary_f16(op, arg);
            }
            if let Some(inner) = self.s.m.fabs_of_f16(x)
                && let Some(theta) = self
                    .s
                    .m
                    .mul_by_const_f16(inner, INV_2PI_F16)
                    .or_else(|| self.s.m.mul_by_const_f16(inner, NEG_INV_2PI_F16))
            {
                let arg = if cosine {
                    theta
                } else {
                    self.unary_f16(6, theta)
                };
                return self.unary_f16(op, arg);
            }
        }
        let f = self.s.m.cast(c, Cast::FpExt, x, self.s.t.f32);
        let r = self.trig_turns(f, cosine);
        let half = self.s.m.half();
        self.s.m.cast(c, Cast::FpTrunc, r, half)
    }

    fn i32_to_i16_half(&mut self, x: V, high: bool) -> V {
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let i16t = self.s.m.int(16);
        self.s.m.cast(c, Cast::Trunc, x, i16t)
    }

    fn half_i16_from_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        high: bool,
        float_const: bool,
        use_src0: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        if use_src0 && let Some(x) = self.src0 {
            return Ok(self.i32_to_i16_half(x, high));
        }
        match *op {
            Operand::Const(k @ 240..=248) if float_const => {
                let bits = if high { 0 } else { inline_f16(k) as u16 };
                return Ok(self.s.m.i16(bits));
            }
            Operand::Literal(x) => {
                let bits = if high { (x >> 16) as u16 } else { x as u16 };
                return Ok(self.s.m.i16(bits));
            }
            Operand::Vector { .. } | Operand::Scalar { .. }
                if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
            {
                let r = match *op {
                    Operand::Vector { reg, .. } => Reg::V(reg),
                    Operand::Scalar { code, .. } => Reg::S(code),
                    _ => unreachable!(),
                };
                let val = inst.read(r).ok_or("an unread operand")?;
                if let Some(&h) = self.half_ints.get(&(val, high)) {
                    return Ok(h);
                }
                if let Some(&hf) = self.half_floats.get(&(val, high)) {
                    let i16t = self.s.m.int(16);
                    return Ok(self.s.m.cast(c, Cast::Bitcast, hf, i16t));
                }
                let x = self.i32_of(val)?;
                return Ok(self.i32_to_i16_half(x, high));
            }
            _ => {}
        }
        let x = if float_const {
            self.f16_operand(inst, op)?
        } else {
            self.operand(inst, op)?
        };
        Ok(self.i32_to_i16_half(x, high))
    }

    /// Returns the cached native `half` for `(op, high)` if one is already
    /// available in `half_floats` (without emitting `trunc`+`bitcast`).
    fn cached_f16_op(&self, inst: &Inst, op: &Operand, high: bool, use_src0: bool) -> Option<V> {
        if use_src0 && self.src0.is_some() {
            return None;
        }
        let r = match *op {
            Operand::Vector { reg, .. } => Reg::V(reg),
            Operand::Scalar { code, .. } if code != NULL => Reg::S(code),
            _ => return None,
        };
        let val = inst.read(r)?;
        self.half_floats.get(&(val, high)).copied()
    }

    fn half_f16_from_op(
        &mut self,
        inst: &Inst,
        op: &Operand,
        high: bool,
        use_src0: bool,
    ) -> Result<V, Why> {
        let c = self.cur;
        let half = self.s.m.half();
        if !use_src0 || self.src0.is_none() {
            match *op {
                Operand::Const(k @ 240..=248) => {
                    let bits = if high { 0 } else { inline_f16(k) as u16 };
                    return Ok(self.s.m.f16(bits));
                }
                Operand::Literal(x) => {
                    let bits = if high { (x >> 16) as u16 } else { x as u16 };
                    return Ok(self.s.m.f16(bits));
                }
                Operand::Vector { .. } | Operand::Scalar { .. }
                    if !matches!(op, Operand::Scalar { code: NULL, .. }) =>
                {
                    let r = match *op {
                        Operand::Vector { reg, .. } => Reg::V(reg),
                        Operand::Scalar { code, .. } => Reg::S(code),
                        _ => unreachable!(),
                    };
                    let val = inst.read(r).ok_or("an unread operand")?;
                    if let Some(&hf) = self.half_floats.get(&(val, high)) {
                        return Ok(hf);
                    }
                    if let Some(&hi) = self.half_ints.get(&(val, high)) {
                        return Ok(self.s.m.cast(c, Cast::Bitcast, hi, half));
                    }
                    let x = self.i32_of(val)?;
                    let b = self.i32_to_i16_half(x, high);
                    return Ok(self.s.m.cast(c, Cast::Bitcast, b, half));
                }
                _ => {}
            }
        }
        let b = self.half_i16_from_op(inst, op, high, true, use_src0)?;
        Ok(self.s.m.cast(c, Cast::Bitcast, b, half))
    }

    fn half_src_high(inst: &Inst, k: usize) -> Result<bool, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        Ok(high)
    }

    fn half_i16_src(&mut self, inst: &Inst, k: usize, float_const: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let high = Self::half_src_high(inst, k)?;
        self.half_i16_from_op(inst, &op, high, float_const, k == 0)
    }

    fn half_f16_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let high = Self::half_src_high(inst, k)?;
        let mut h = self.half_f16_from_op(inst, &op, high, k == 0)?;
        if v.abs >> k & 1 != 0 {
            h = self.unary_f16(6, h);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f16(0x8000);
            h = self.s.m.bin(self.cur, Bin::Sub, z, h);
        }
        Ok(h)
    }

    /// Decodes an SDWA destination for a 16-bit result into `(high, keep, sext)`.
    /// When `sext_on` (`VICTORY_SDWA_SEXT=1`, upstream VIctory #3124) is active,
    /// `(WORD_0=4, UNUSED_SEXT=1)` sign-extends bit 15 into bits 31..16 and
    /// reserved `dst_unused=3` is rejected; when off, preserves legacy padding.
    fn decode_half_sdwa(
        dst_sel: u8,
        dst_unused: u8,
        opsel_high: bool,
        sext_on: bool,
    ) -> Result<(bool, bool, bool), Why> {
        if sext_on {
            match (dst_sel, dst_unused) {
                (4, 2) => Ok((opsel_high, true, false)),
                (5, 2) => Ok((true, true, false)),
                (4, 1) => Ok((false, false, true)),
                (4, 0) | (6, 0..=2) => Ok((opsel_high, false, false)),
                (5, 0 | 1) => Ok((true, false, false)),
                _ => Err("an SDWA destination of a 16-bit operation"),
            }
        } else {
            match (dst_sel, dst_unused) {
                (4, 2) => Ok((opsel_high, true, false)),
                (5, 2) => Ok((true, true, false)),
                (4 | 6, _) => Ok((opsel_high, false, false)),
                (5, _) => Ok((true, false, false)),
                _ => Err("an SDWA destination of a 16-bit operation"),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn write_half_16(
        &mut self,
        inst: &Inst,
        reg: u16,
        high: bool,
        keep: bool,
        sext: bool,
        val_16: V,
        is_float: bool,
        guard: Option<V>,
    ) {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let bits16 = if is_float {
            self.s.m.cast(c, Cast::Bitcast, val_16, i16t)
        } else {
            val_16
        };
        let r = if sext {
            self.s.m.cast(c, Cast::SExt, bits16, self.s.t.i32)
        } else {
            let zext = self.s.m.cast(c, Cast::ZExt, bits16, self.s.t.i32);
            let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                Some(Ok(o)) if keep => o,
                _ => self.s.m.i32(0),
            };
            if high {
                let low = self.s.m.i32(0xFFFF);
                let k16 = self.s.m.i32(16);
                let o = self.s.m.bin(c, Bin::And, old, low);
                let shifted = self.s.m.bin(c, Bin::Shl, zext, k16);
                self.s.m.bin(c, Bin::Or, o, shifted)
            } else {
                let keep_mask = self.s.m.i32(0xFFFF_0000);
                let o = self.s.m.bin(c, Bin::And, old, keep_mask);
                self.s.m.bin(c, Bin::Or, o, zext)
            }
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        if guard.is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            if is_float {
                self.half_floats.insert((new, high), val_16);
            } else {
                self.half_ints.insert((new, high), val_16);
            }
            if keep {
                if let Some(prev) = inst.read(Reg::V(reg)) {
                    if let Some(&other) = self.half_floats.get(&(prev, !high)) {
                        self.half_floats.insert((new, !high), other);
                    }
                    if let Some(&other) = self.half_ints.get(&(prev, !high)) {
                        self.half_ints.insert((new, !high), other);
                    }
                }
            } else if !sext {
                let zf = self.s.m.f16(0);
                let zi = self.s.m.i16(0);
                self.half_floats.insert((new, !high), zf);
                self.half_ints.insert((new, !high), zi);
            }
        }
    }

    fn write_half_valu16(
        &mut self,
        inst: &Inst,
        val_16: V,
        is_float: bool,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let opsel_high = v.opsel >> 3 & 1 != 0;
        let (high, keep, sext) = if let Some(sd) = v.sdwa {
            Self::decode_half_sdwa(sd.dst_sel, sd.dst_unused, opsel_high, super::sdwa_sext())?
        } else {
            (opsel_high, true, false)
        };
        self.write_half_16(inst, reg, high, keep, sext, val_16, is_float, guard);
        Ok(())
    }

    fn write_packed_16(
        &mut self,
        inst: &Inst,
        reg: u16,
        lo_16: V,
        hi_16: V,
        is_float: bool,
        guard: Option<V>,
    ) {
        let c = self.cur;
        let i16t = self.s.m.int(16);
        let lo_b = if is_float {
            self.s.m.cast(c, Cast::Bitcast, lo_16, i16t)
        } else {
            lo_16
        };
        let hi_b = if is_float {
            self.s.m.cast(c, Cast::Bitcast, hi_16, i16t)
        } else {
            hi_16
        };
        let lo_z = self.s.m.cast(c, Cast::ZExt, lo_b, self.s.t.i32);
        let hi_z = self.s.m.cast(c, Cast::ZExt, hi_b, self.s.t.i32);
        let k16 = self.s.m.i32(16);
        let hi_s = self.s.m.bin(c, Bin::Shl, hi_z, k16);
        let packed = self.s.m.bin(c, Bin::Or, lo_z, hi_s);
        self.write(inst, Reg::V(reg), packed, guard);
        if guard.is_none()
            && Self::sdwa_dst(inst).is_none()
            && let Some(new) = inst.write(Reg::V(reg))
        {
            if is_float {
                self.half_floats.insert((new, false), lo_16);
                self.half_floats.insert((new, true), hi_16);
            } else {
                self.half_ints.insert((new, false), lo_16);
                self.half_ints.insert((new, true), hi_16);
            }
        }
    }

    fn half_src(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let mut high = v.opsel >> k & 1 != 0;
        if let Some(sd) = v.sdwa {
            match sd.src_sel.get(k).copied().unwrap_or(6) {
                4 => {}
                5 => high = true,
                6 => {}
                _ => return Err("a byte select on a 16-bit operation"),
            }
        }
        let x = match self.src0 {
            Some(x) if k == 0 => x,
            _ => self.f16_operand(inst, &op)?,
        };
        let c = self.cur;
        let x = if high {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// An f16 source as an f32 (exact), with its abs/neg modifiers.
    fn half_fsrc(&mut self, inst: &Inst, k: usize) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let h = self.half_src(inst, k)?;
        let f32t = self.s.t.f32;
        let mut f = self
            .s
            .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        if v.abs >> k & 1 != 0 {
            f = self.unary(6, f);
        }
        if v.neg >> k & 1 != 0 {
            let z = self.s.m.f32(0x8000_0000);
            f = self.s.m.bin(self.cur, Bin::Sub, z, f);
        }
        Ok(f)
    }

    /// Writes a 16-bit result (low bits of `x`) into the destination's low
    /// half, or its high half with op_sel bit 3 (or an SDWA WORD_1 select);
    /// the other half is kept (GFX10).
    fn write_half(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a 16-bit result outside a VGPR");
        };
        let opsel_high = v.opsel >> 3 & 1 != 0;
        // SDWA: the word written, the other one kept (preserve), bit 15 copied
        // upward (sext: dst_unused 1 with WORD_0 when VICTORY_SDWA_SEXT=1), or
        // zero (pad; a sign extension above the high word or a whole dword adds
        // nothing). Reserved dst_unused 3 is refused when VICTORY_SDWA_SEXT=1.
        let (high, keep, sext) = if let Some(sd) = v.sdwa {
            Self::decode_half_sdwa(sd.dst_sel, sd.dst_unused, opsel_high, super::sdwa_sext())?
        } else {
            (opsel_high, true, false)
        };
        let c = self.cur;
        let (k16, low) = (self.s.m.i32(16), self.s.m.i32(0xFFFF));
        let r = if sext {
            let t = self.s.m.bin(c, Bin::Shl, x, k16);
            self.s.m.bin(c, Bin::AShr, t, k16)
        } else {
            let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
                Some(Ok(o)) if keep => o,
                _ => self.s.m.i32(0),
            };
            let x = self.s.m.bin(c, Bin::And, x, low);
            if high {
                let o = self.s.m.bin(c, Bin::And, old, low);
                let x = self.s.m.bin(c, Bin::Shl, x, k16);
                self.s.m.bin(c, Bin::Or, o, x)
            } else {
                let keep = self.s.m.i32(0xFFFF_0000);
                let o = self.s.m.bin(c, Bin::And, old, keep);
                self.s.m.bin(c, Bin::Or, o, x)
            }
        };
        self.write_placed(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    /// 16-bit operations, computed in f32 or i32: f16 sums, differences and
    /// products are exact there and round once to f16 (f32 has the 2 x 11 +
    /// 2 bits that make double rounding harmless); `None` if `name` is none.
    fn valu16(&mut self, inst: &Inst, name: &str, guard: Option<V>) -> Option<Result<(), Why>> {
        const FLOAT2: &[&str] = &[
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_max_f16",
            "v_min_f16",
        ];
        const FLOAT3: &[&str] = &[
            "v_fma_f16",
            "v_mad_f16",
            "v_fmac_f16",
            "v_mac_f16",
            "v_max3_f16",
            "v_min3_f16",
            "v_med3_f16",
        ];
        const FLOAT1: &[&str] = &[
            "v_rcp_f16",
            "v_sqrt_f16",
            "v_rsq_f16",
            "v_log_f16",
            "v_exp_f16",
            "v_fract_f16",
            "v_trunc_f16",
            "v_floor_f16",
            "v_ceil_f16",
            "v_rndne_f16",
            "v_sin_f16",
            "v_cos_f16",
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
        ];
        const INT: &[&str] = &[
            "v_add_nc_u16",
            "v_sub_nc_u16",
            "v_subrev_nc_u16",
            "v_mul_lo_u16",
            "v_lshlrev_b16",
            "v_lshrrev_b16",
            "v_ashrrev_i16",
            "v_max_u16",
            "v_max_i16",
            "v_min_u16",
            "v_min_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
            "v_cvt_norm_i16_f16",
            "v_cvt_norm_u16_f16",
        ];
        let all = [FLOAT1, FLOAT2, FLOAT3, INT];
        if !all.iter().any(|l| l.contains(&name))
            && !matches!(name, "v_cvt_f16_f32" | "v_cvt_f32_f16")
        {
            return None;
        }
        Some(self.valu16_op(inst, name, guard, FLOAT1, FLOAT2, FLOAT3))
    }

    #[allow(clippy::too_many_arguments)]
    fn valu16_op(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
        float1: &[&str],
        float2: &[&str],
        float3: &[&str],
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let i32t = self.s.t.i32;
        let f32t = self.s.t.f32;
        if self.native_16bit && !matches!(name, "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16") {
            if name == "v_cvt_f32_f16" {
                let op = *v.src.first().ok_or("a missing operand")?;
                let high = Self::half_src_high(inst, 0)?;
                if let Some(mut h) = self.cached_f16_op(inst, &op, high, true) {
                    if v.abs & 1 != 0 {
                        h = self.unary_f16(6, h);
                    }
                    if v.neg & 1 != 0 {
                        let z = self.s.m.f16(0x8000);
                        h = self.s.m.bin(c, Bin::Sub, z, h);
                    }
                    let f = self.s.m.cast(c, Cast::FpExt, h, f32t);
                    return self.write_f(inst, f, guard);
                }
                let f = self.half_fsrc(inst, 0)?;
                return self.write_f(inst, f, guard);
            }
            if !f16_nearest_on() {
                let half_result = |l: &mut Self, mut h: V| -> Result<(), Why> {
                    match v.omod {
                        0 => {}
                        k => {
                            let factor = [0x3C00u16, 0x4000, 0x4400, 0x3800][usize::from(k)];
                            let kf = l.s.m.f16(factor);
                            h = l.s.m.bin(l.cur, Bin::Mul, h, kf);
                        }
                    }
                    if v.clamp {
                        h = l.unary_f16(7, h);
                    }
                    l.write_half_valu16(inst, h, true, guard)
                };
                if name == "v_cvt_f16_f32" {
                    let dst_uses_16 = match v.dst {
                        Some(Operand::Vector { reg, .. }) => inst
                            .write(Reg::V(reg))
                            .is_some_and(|w| self.uses_16bit.contains(&w)),
                        _ => false,
                    };
                    if dst_uses_16 {
                        let f = self.fsrc(inst, 0)?;
                        let half = self.s.m.half();
                        let h = self.s.m.cast(c, Cast::FpTrunc, f, half);
                        return half_result(self, h);
                    }
                }
                if float2.contains(&name) {
                    let (a, b) = (self.half_f16_src(inst, 0)?, self.half_f16_src(inst, 1)?);
                    let r = match name {
                        "v_add_f16" => self.s.m.bin(c, Bin::Add, a, b),
                        "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a, b),
                        "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b, a),
                        "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a, b),
                        "v_max_f16" => self.max_min_f16(true, a, b),
                        _ => self.max_min_f16(false, a, b),
                    };
                    return half_result(self, r);
                }
                if float3.contains(&name) {
                    let (a, b) = (self.half_f16_src(inst, 0)?, self.half_f16_src(inst, 1)?);
                    let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                        let Some(Operand::Vector { reg, .. }) = v.dst else {
                            return Err("an accumulator");
                        };
                        let dst_op = Operand::Vector { reg, dwords: 1 };
                        let high = v.opsel >> 3 & 1 != 0;
                        self.half_f16_from_op(inst, &dst_op, high, false)
                            .map_err(|_| "an accumulator")?
                    } else {
                        self.half_f16_src(inst, 2)?
                    };
                    let r = match name {
                        "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => {
                            self.fmad_f16(a, b, acc)
                        }
                        "v_max3_f16" => {
                            let t = self.max_min_f16(true, a, b);
                            self.max_min_f16(true, t, acc)
                        }
                        "v_min3_f16" => {
                            let t = self.max_min_f16(false, a, b);
                            self.max_min_f16(false, t, acc)
                        }
                        _ => self.med3_f16(a, b, acc),
                    };
                    return half_result(self, r);
                }
                if float1.contains(&name) {
                    let r = match name {
                        "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                            let x = self.half_i16_src(inst, 0, true)?;
                            let op = if name == "v_cvt_f16_i16" {
                                Cast::SiToFp
                            } else {
                                Cast::UiToFp
                            };
                            let half = self.s.m.half();
                            self.s.m.cast(c, op, x, half)
                        }
                        "v_rcp_f16" => {
                            let a = self.half_f16_src(inst, 0)?;
                            let one = self.s.m.f16(0x3C00);
                            self.s.m.bin(c, Bin::SDiv, one, a)
                        }
                        _ => {
                            let a = self.half_f16_src(inst, 0)?;
                            let op = match name {
                                "v_sqrt_f16" => 24,
                                "v_rsq_f16" => 25,
                                "v_log_f16" => 23,
                                "v_exp_f16" => 21,
                                "v_fract_f16" => 22,
                                "v_trunc_f16" => 29,
                                "v_floor_f16" => 27,
                                "v_ceil_f16" => 28,
                                "v_rndne_f16" => 26,
                                "v_sin_f16" => 13,
                                _ => 12,
                            };
                            match op {
                                12 | 13 => self.trig_turns_f16(a, op == 12),
                                22 => {
                                    // Any f16 in (-2^-11, 0) rounds fract to 1.0h; clamp to 0x3BFF.
                                    let r = self.unary_f16(22, a);
                                    let one = self.s.m.f16(0x3C00);
                                    let below = self.s.m.f16(0x3BFF);
                                    let over = self.s.m.cmp(c, pred::OGE, r, one);
                                    self.s.m.select(c, over, below, r)
                                }
                                _ => self.unary_f16(op, a),
                            }
                        }
                    };
                    return half_result(self, r);
                }
            }
            if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
                if v.clamp || v.omod != 0 {
                    return Err("modifiers on a 16-bit integer operation");
                }
                let h = self.half_f16_src(inst, 0)?;
                let a = self.s.m.cast(c, Cast::FpExt, h, f32t);
                let (lo, hi) = if name == "v_cvt_u16_f16" {
                    (0.0f32, 65535.0f32)
                } else {
                    (-32768.0, 32767.0)
                };
                let (lo, hi) = (self.s.m.f32(lo.to_bits()), self.s.m.f32(hi.to_bits()));
                let t = self.binary(35, a, lo);
                let t = self.binary(36, t, hi);
                let r = self.s.m.cast(c, Cast::FpToSi, t, i32t);
                let nan = if super::shader_fast_bits() != 0 {
                    self.is_nan_f32(a)
                } else {
                    self.s.m.cmp(c, pred::UNO, a, a)
                };
                let z = self.s.m.i32(0);
                let r = self.s.m.select(c, nan, z, r);
                let i16t = self.s.m.int(16);
                let r16 = self.s.m.cast(c, Cast::Trunc, r, i16t);
                return self.write_half_valu16(inst, r16, false, guard);
            }
            if !float1.contains(&name)
                && !float2.contains(&name)
                && !float3.contains(&name)
                && name != "v_cvt_f16_f32"
            {
                if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
                    return Err("modifiers on a 16-bit integer operation");
                }
                let (a, b) = (
                    self.half_i16_src(inst, 0, true)?,
                    self.half_i16_src(inst, 1, true)?,
                );
                let r = match name {
                    "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
                    "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
                    "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
                    "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
                    "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                        let k15 = self.s.m.i16(15);
                        let sh = self.s.m.bin(c, Bin::And, a, k15);
                        let op = match name {
                            "v_lshlrev_b16" => Bin::Shl,
                            "v_lshrrev_b16" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        self.s.m.bin(c, op, b, sh)
                    }
                    "v_max_i16" => self.binary_i16(37, a, b),
                    "v_min_i16" => self.binary_i16(38, a, b),
                    "v_max_u16" => self.binary_i16(39, a, b),
                    _ => self.binary_i16(40, a, b),
                };
                return self.write_half_valu16(inst, r, false, guard);
            }
        }
        if name == "v_cvt_f32_f16" {
            let f = self.half_fsrc(inst, 0)?;
            return self.write_f(inst, f, guard);
        }
        let float_result = |l: &mut Self, mut f: V| -> Result<(), Why> {
            match v.omod {
                0 => {}
                k => {
                    let factor = [1.0f32, 2.0, 4.0, 0.5][usize::from(k)];
                    let k = l.s.m.f32(factor.to_bits());
                    f = l.s.m.bin(l.cur, Bin::Mul, f, k);
                }
            }
            if v.clamp {
                f = l.unary(7, f);
            }
            // The console rounds to nearest; the host's conversion may round toward zero
            // (NVIDIA's does), one step of the last place lower where the two differ.
            // shortcut: the host's conversion unless `VICTORY_F16_NEAREST=1`
            // ([`f16_nearest_on`]), which costs a dozen instructions per result.
            let h = if f16_nearest_on() {
                l.f16_nearest(f)
            } else {
                l.s.op(l.cur, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            };
            l.write_half(inst, h, guard)
        };
        if name == "v_cvt_f16_f32" {
            let f = self.fsrc(inst, 0)?;
            return float_result(self, f);
        }
        if float2.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let r = match name {
                "v_add_f16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_f16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_f16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_f16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_max_f16" => self.max_min(true, a, b),
                _ => self.max_min(false, a, b),
            };
            return float_result(self, r);
        }
        if float3.contains(&name) {
            let (a, b) = (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?);
            let acc = if matches!(name, "v_fmac_f16" | "v_mac_f16") {
                // The accumulator is the destination's half that is written.
                let Some(Operand::Vector { reg, .. }) = v.dst else {
                    return Err("an accumulator");
                };
                let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
                let x = if v.opsel >> 3 & 1 != 0 {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                let m = self.s.m.i32(0xFFFF);
                let x = self.s.m.bin(c, Bin::And, x, m);
                self.s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
            } else {
                self.half_fsrc(inst, 2)?
            };
            let r = match name {
                // shortcut: fused f16 multiply-adds as FMad in f32 (the
                // product is exact; the sum rounds twice).
                "v_fma_f16" | "v_fmac_f16" | "v_mad_f16" | "v_mac_f16" => self.fmad(a, b, acc),
                "v_max3_f16" => {
                    let t = self.max_min(true, a, b);
                    self.max_min(true, t, acc)
                }
                "v_min3_f16" => {
                    let t = self.max_min(false, a, b);
                    self.max_min(false, t, acc)
                }
                _ => self.med3(a, b, acc),
            };
            return float_result(self, r);
        }
        if float1.contains(&name) {
            let r = match name {
                "v_cvt_f16_u16" | "v_cvt_f16_i16" => {
                    let mut x = self.half_src(inst, 0)?;
                    let op = if name == "v_cvt_f16_i16" {
                        let k16 = self.s.m.i32(16);
                        let t = self.s.m.bin(c, Bin::Shl, x, k16);
                        x = self.s.m.bin(c, Bin::AShr, t, k16);
                        Cast::SiToFp
                    } else {
                        Cast::UiToFp
                    };
                    self.s.m.cast(c, op, x, f32t)
                }
                "v_rcp_f16" => {
                    let a = self.half_fsrc(inst, 0)?;
                    let one = self.s.m.f32(1.0f32.to_bits());
                    self.s.m.bin(c, Bin::SDiv, one, a)
                }
                _ => {
                    let a = self.half_fsrc(inst, 0)?;
                    let op = match name {
                        "v_sqrt_f16" => 24,
                        "v_rsq_f16" => 25,
                        "v_log_f16" => 23,
                        "v_exp_f16" => 21,
                        "v_fract_f16" => 22,
                        "v_trunc_f16" => 29,
                        "v_floor_f16" => 27,
                        "v_ceil_f16" => 28,
                        "v_rndne_f16" => 26,
                        "v_sin_f16" => 13,
                        _ => 12,
                    };
                    match op {
                        12 | 13 => self.trig_turns(a, op == 12),
                        // Any f16 in (-2^-11, 0) has fract >= 1 - 2^-12; clamp to 0x3bff (1 - 2^-11).
                        22 => self.fract(a, 1.0 - 1.0 / 4096.0, 1.0 - 1.0 / 2048.0),
                        _ => self.unary(op, a),
                    }
                }
            };
            return float_result(self, r);
        }
        if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            // Toward zero, saturating at the 16-bit range (infinities
            // included); NaN gives 0. Clamped in f32 first, where every
            // f16 is exact, so the conversion never leaves i32's range
            // (upstream PR #384's arithmetic; the source's abs and neg
            // modifiers are applied by `half_fsrc`, as before).
            let a = self.half_fsrc(inst, 0)?;
            let (lo, hi) = if name == "v_cvt_u16_f16" {
                (0.0f32, 65535.0f32)
            } else {
                (-32768.0, 32767.0)
            };
            let (lo, hi) = (self.s.m.f32(lo.to_bits()), self.s.m.f32(hi.to_bits()));
            let t = self.binary(35, a, lo);
            let t = self.binary(36, t, hi);
            let r = self.s.m.cast(c, Cast::FpToSi, t, i32t);
            let nan = if super::shader_fast_bits() != 0 {
                self.is_nan_f32(a)
            } else {
                self.s.m.cmp(c, pred::UNO, a, a)
            };
            let z = self.s.m.i32(0);
            let r = self.s.m.select(c, nan, z, r);
            return self.write_half(inst, r, guard);
        }
        if matches!(name, "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16") {
            if v.clamp || v.omod != 0 {
                return Err("modifiers on a 16-bit integer operation");
            }
            let r = self.cvt_norm16(inst, name == "v_cvt_norm_i16_f16")?;
            return self.write_half(inst, r, guard);
        }
        // 16-bit integers: computed on the low halves, the low 16 bits kept.
        if v.clamp || v.omod != 0 || v.abs != 0 || v.neg != 0 {
            return Err("modifiers on a 16-bit integer operation");
        }
        let r = {
            let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
            let k16 = self.s.m.i32(16);
            let sext = |l: &mut Self, x: V| {
                let t = l.s.m.bin(c, Bin::Shl, x, k16);
                l.s.m.bin(c, Bin::AShr, t, k16)
            };
            if name.ends_with("_i16") {
                a = sext(self, a);
                b = sext(self, b);
            }
            let k15 = self.s.m.i32(15);
            match name {
                "v_add_nc_u16" => self.s.m.bin(c, Bin::Add, a, b),
                "v_sub_nc_u16" => self.s.m.bin(c, Bin::Sub, a, b),
                "v_subrev_nc_u16" => self.s.m.bin(c, Bin::Sub, b, a),
                "v_mul_lo_u16" => self.s.m.bin(c, Bin::Mul, a, b),
                "v_lshlrev_b16" | "v_lshrrev_b16" | "v_ashrrev_i16" => {
                    // src0 is the shift (4 bits), src1 the value.
                    let sh = self.s.m.bin(c, Bin::And, a, k15);
                    let x = if name == "v_ashrrev_i16" {
                        sext(self, b)
                    } else {
                        b
                    };
                    let op = match name {
                        "v_lshlrev_b16" => Bin::Shl,
                        "v_lshrrev_b16" => Bin::LShr,
                        _ => Bin::AShr,
                    };
                    self.s.m.bin(c, op, x, sh)
                }
                _ => {
                    let p = match name {
                        "v_max_u16" => pred::IUGT,
                        "v_min_u16" => pred::IULT,
                        "v_max_i16" => pred::SGT,
                        _ => pred::SLT,
                    };
                    let t = self.s.m.cmp(c, p, a, b);
                    self.s.m.select(c, t, a, b)
                }
            }
        };
        self.write_half(inst, r, guard)
    }

    /// `v_cvt_norm_i16_f16` / `v_cvt_norm_u16_f16`: the f16 source (with its
    /// abs/neg modifiers) clamped to [-1, 1] or [0, 1], times 32767 or 65535,
    /// rounded to nearest even once from the exact product; NaN gives 0.
    /// Worked on the f16's bits in integers, because in f32 the product
    /// (up to 26 significant bits) would round before the rounding to an
    /// integer.
    fn cvt_norm16(&mut self, inst: &Inst, signed: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let mut h = self.half_src(inst, 0)?;
        if v.abs & 1 != 0 {
            let m = k(self, 0x7FFF);
            h = self.s.m.bin(c, Bin::And, h, m);
        }
        if v.neg & 1 != 0 {
            let m = k(self, 0x8000);
            h = self.s.m.bin(c, Bin::Xor, h, m);
        }
        let scale = if signed { 0x7FFF } else { 0xFFFF };
        let (k0, k1, k10) = (k(self, 0), k(self, 1), k(self, 10));
        let mag_mask = k(self, 0x7FFF);
        let mag = self.s.m.bin(c, Bin::And, h, mag_mask);
        let k15 = k(self, 15);
        let neg = self.s.m.bin(c, Bin::LShr, h, k15);
        let neg = self.s.m.cmp(c, pred::NE, neg, k0);
        // |x| < 1: x = m * 2^-s with m < 2^11 and 11 <= s <= 24.
        let exp = self.s.m.bin(c, Bin::LShr, mag, k10);
        let man_mask = k(self, 0x3FF);
        let man = self.s.m.bin(c, Bin::And, mag, man_mask);
        let implicit = k(self, 0x400);
        let normal = self.s.m.bin(c, Bin::Or, man, implicit);
        let sub = self.s.m.cmp(c, pred::EQ, exp, k0);
        let m = self.s.m.select(c, sub, man, normal);
        let k25 = k(self, 25);
        let s_norm = self.s.m.bin(c, Bin::Sub, k25, exp);
        let k24 = k(self, 24);
        let sh = self.s.m.select(c, sub, k24, s_norm);
        let ks = k(self, scale);
        let p = self.s.m.bin(c, Bin::Mul, m, ks);
        let q = self.s.m.bin(c, Bin::LShr, p, sh);
        let one_s = self.s.m.bin(c, Bin::Shl, k1, sh);
        let low_mask = self.s.m.bin(c, Bin::Sub, one_s, k1);
        let rem = self.s.m.bin(c, Bin::And, p, low_mask);
        let half = self.s.m.bin(c, Bin::LShr, one_s, k1);
        let above = self.s.m.cmp(c, pred::IUGT, rem, half);
        let tie = self.s.m.cmp(c, pred::EQ, rem, half);
        let odd = self.s.m.bin(c, Bin::And, q, k1);
        let odd = self.s.m.cmp(c, pred::NE, odd, k0);
        let tie_up = self.s.m.bin(c, Bin::And, tie, odd);
        let up = self.s.m.bin(c, Bin::Or, above, tie_up);
        let r = self.s.m.select(c, up, k1, k0);
        let r = self.s.m.bin(c, Bin::Add, q, r);
        // |x| >= 1 (and infinity) saturates; NaN gives 0.
        let one_h = k(self, 0x3C00);
        let big = self.s.m.cmp(c, pred::IUGE, mag, one_h);
        let r = self.s.m.select(c, big, ks, r);
        let inf = k(self, 0x7C00);
        let nan = self.s.m.cmp(c, pred::IUGT, mag, inf);
        let r = self.s.m.select(c, nan, k0, r);
        let r = if signed {
            let n = self.s.m.bin(c, Bin::Sub, k0, r);
            self.s.m.select(c, neg, n, r)
        } else {
            self.s.m.select(c, neg, k0, r)
        };
        let m16 = k(self, 0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, r, m16))
    }

    /// Half `high` of source `k` of a packed (VOP3P) operation, in the low
    /// 16 bits: op_sel picks the half the low result reads, op_sel_hi the
    /// half the high result reads. Packed integer instructions see the f32
    /// bits of an inline float constant.
    fn packed_src(&mut self, inst: &Inst, k: usize, high: bool, float: bool) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let op = *v.src.get(k).ok_or("a missing operand")?;
        let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
        let x = if float {
            self.f16_operand(inst, &op)?
        } else {
            self.operand(inst, &op)?
        };
        let c = self.cur;
        let x = if sel {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }

    /// Packed 16-bit operations (`v_pk_*`): each half computed as the
    /// 16-bit operation does, f16 through f32 as in [`Self::valu16`].
    fn packed16(&mut self, inst: &Inst, op: &str, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let float = op.ends_with("_f16");
        let n = match op {
            "fma_f16" | "mad_u16" | "mad_i16" => 3,
            "add_f16" | "mul_f16" | "min_f16" | "max_f16" | "add_u16" | "sub_u16" | "add_i16"
            | "sub_i16" | "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16"
            | "max_u16" | "min_u16" | "max_i16" | "min_i16" => 2,
            _ => return Err("a packed 16-bit operation"),
        };
        if v.omod != 0 || !float && (v.clamp || v.neg != 0 || v.neg_hi != 0) {
            return Err("modifiers on a packed integer operation");
        }
        let c = self.cur;
        if self.native_16bit && (!float || !f16_nearest_on()) {
            let Some(Operand::Vector { reg, .. }) = v.dst else {
                return Err("a packed result outside a VGPR");
            };
            let mut halves = Vec::with_capacity(2);
            for high in [false, true] {
                let mut xs = Vec::with_capacity(n);
                for k in 0..n {
                    let src_op = *v.src.get(k).ok_or("a missing operand")?;
                    let sel = if high { v.opsel_hi } else { v.opsel } >> k & 1 != 0;
                    if float {
                        let mut h = self.half_f16_from_op(inst, &src_op, sel, false)?;
                        let neg = if high { v.neg_hi } else { v.neg };
                        if neg >> k & 1 != 0 {
                            let z = self.s.m.f16(0x8000);
                            h = self.s.m.bin(c, Bin::Sub, z, h);
                        }
                        xs.push(h);
                    } else {
                        let x = self.half_i16_from_op(inst, &src_op, sel, false, false)?;
                        xs.push(x);
                    }
                }
                let r = if float {
                    let mut h = match op {
                        "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                        "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                        "min_f16" => self.max_min_f16(false, xs[0], xs[1]),
                        "max_f16" => self.max_min_f16(true, xs[0], xs[1]),
                        _ => self.fmad_f16(xs[0], xs[1], xs[2]),
                    };
                    if v.clamp {
                        h = self.unary_f16(7, h);
                    }
                    h
                } else {
                    match op {
                        "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                        "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                        "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                        "mad_u16" | "mad_i16" => {
                            let m = self.s.m.bin(c, Bin::Mul, xs[0], xs[1]);
                            self.s.m.bin(c, Bin::Add, m, xs[2])
                        }
                        "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                            let k15 = self.s.m.i16(15);
                            let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                            let o = match op {
                                "lshlrev_b16" => Bin::Shl,
                                "lshrrev_b16" => Bin::LShr,
                                _ => Bin::AShr,
                            };
                            self.s.m.bin(c, o, xs[1], sh)
                        }
                        "max_i16" => self.binary_i16(37, xs[0], xs[1]),
                        "min_i16" => self.binary_i16(38, xs[0], xs[1]),
                        "max_u16" => self.binary_i16(39, xs[0], xs[1]),
                        _ => self.binary_i16(40, xs[0], xs[1]),
                    }
                };
                halves.push(r);
            }
            self.write_packed_16(inst, reg, halves[0], halves[1], float, guard);
            return Ok(());
        }
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let mut halves = Vec::new();
        for high in [false, true] {
            let mut xs = Vec::new();
            for k in 0..n {
                let h = self.packed_src(inst, k, high, float)?;
                if float {
                    let mut f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
                    let neg = if high { v.neg_hi } else { v.neg };
                    if neg >> k & 1 != 0 {
                        let z = self.s.m.f32(0x8000_0000);
                        f = self.s.m.bin(c, Bin::Sub, z, f);
                    }
                    xs.push(f);
                } else {
                    xs.push(h);
                }
            }
            let r = if float {
                let mut f = match op {
                    "add_f16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "mul_f16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "min_f16" => self.max_min(false, xs[0], xs[1]),
                    "max_f16" => self.max_min(true, xs[0], xs[1]),
                    // shortcut: FMad in f32, as v_fma_f16.
                    _ => self.fmad(xs[0], xs[1], xs[2]),
                };
                if v.clamp {
                    f = self.unary(7, f);
                }
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
            } else {
                let k16 = self.s.m.i32(16);
                let sext = |l: &mut Self, x: V| {
                    let t = l.s.m.bin(c, Bin::Shl, x, k16);
                    l.s.m.bin(c, Bin::AShr, t, k16)
                };
                if op.ends_with("_i16") {
                    for x in &mut xs {
                        *x = sext(self, *x);
                    }
                }
                let k15 = self.s.m.i32(15);
                match op {
                    "add_u16" | "add_i16" => self.s.m.bin(c, Bin::Add, xs[0], xs[1]),
                    "sub_u16" | "sub_i16" => self.s.m.bin(c, Bin::Sub, xs[0], xs[1]),
                    "mul_lo_u16" => self.s.m.bin(c, Bin::Mul, xs[0], xs[1]),
                    "mad_u16" | "mad_i16" => {
                        let m = self.s.m.bin(c, Bin::Mul, xs[0], xs[1]);
                        self.s.m.bin(c, Bin::Add, m, xs[2])
                    }
                    "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" => {
                        let sh = self.s.m.bin(c, Bin::And, xs[0], k15);
                        let o = match op {
                            "lshlrev_b16" => Bin::Shl,
                            "lshrrev_b16" => Bin::LShr,
                            _ => Bin::AShr,
                        };
                        let x = if op == "ashrrev_i16" {
                            sext(self, xs[1])
                        } else {
                            xs[1]
                        };
                        self.s.m.bin(c, o, x, sh)
                    }
                    _ => {
                        let p = match op {
                            "max_u16" => pred::IUGT,
                            "min_u16" => pred::IULT,
                            "max_i16" => pred::SGT,
                            _ => pred::SLT,
                        };
                        let t = self.s.m.cmp(c, p, xs[0], xs[1]);
                        self.s.m.select(c, t, xs[0], xs[1])
                    }
                }
            };
            let m = self.s.m.i32(0xFFFF);
            halves.push(self.s.m.bin(c, Bin::And, r, m));
        }
        let k16 = self.s.m.i32(16);
        let hi = self.s.m.bin(c, Bin::Shl, halves[1], k16);
        let r = self.s.m.bin(c, Bin::Or, halves[0], hi);
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("a packed result outside a VGPR");
        };
        self.write(inst, Reg::V(reg), r, guard);
        Ok(())
    }

    fn integer(&mut self, inst: &Inst, name: &'static str) -> Result<V, Why> {
        let c = self.cur;
        let s = |l: &mut Self, k| l.src(inst, k);
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let m31 = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            l.s.m.bin(c, Bin::And, x, k31)
        };
        Ok(match name {
            "v_and_b32" | "v_or_b32" | "v_xor_b32" | "v_add_nc_u32" | "v_sub_nc_u32"
            | "v_subrev_nc_u32" | "v_mul_lo_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (op, a, b) = match name {
                    "v_and_b32" => (Bin::And, a, b),
                    "v_or_b32" => (Bin::Or, a, b),
                    "v_xor_b32" => (Bin::Xor, a, b),
                    "v_add_nc_u32" => (Bin::Add, a, b),
                    "v_sub_nc_u32" => (Bin::Sub, a, b),
                    "v_subrev_nc_u32" => (Bin::Sub, b, a),
                    _ => (Bin::Mul, a, b),
                };
                self.s.m.bin(c, op, a, b)
            }
            "v_xnor_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let x = self.s.m.bin(c, Bin::Xor, a, b);
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, x, ones)
            }
            "v_not_b32" => {
                let a = s(self, 0)?;
                let ones = k(self, u32::MAX);
                self.s.m.bin(c, Bin::Xor, a, ones)
            }
            "v_lshlrev_b32" | "v_lshrrev_b32" | "v_ashrrev_i32" => {
                let (sh, a) = (s(self, 0)?, s(self, 1)?);
                let sh = m31(self, sh);
                let op = match name {
                    "v_lshlrev_b32" => Bin::Shl,
                    "v_lshrrev_b32" => Bin::LShr,
                    _ => Bin::AShr,
                };
                self.s.m.bin(c, op, a, sh)
            }
            "v_lshl_add_u32" | "v_lshl_or_b32" | "v_add_lshl_u32" | "v_and_or_b32"
            | "v_or3_b32" | "v_xad_u32" | "v_add3_u32" | "v_xor3_b32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                match name {
                    "v_lshl_add_u32" | "v_lshl_or_b32" => {
                        let b = m31(self, b);
                        let t = self.s.m.bin(c, Bin::Shl, a, b);
                        let op = if name == "v_lshl_add_u32" {
                            Bin::Add
                        } else {
                            Bin::Or
                        };
                        self.s.m.bin(c, op, t, d)
                    }
                    "v_add_lshl_u32" => {
                        let t = self.s.m.bin(c, Bin::Add, a, b);
                        let d = m31(self, d);
                        self.s.m.bin(c, Bin::Shl, t, d)
                    }
                    _ => {
                        let (o1, o2) = match name {
                            "v_and_or_b32" => (Bin::And, Bin::Or),
                            "v_or3_b32" => (Bin::Or, Bin::Or),
                            "v_xad_u32" => (Bin::Xor, Bin::Add),
                            "v_add3_u32" => (Bin::Add, Bin::Add),
                            _ => (Bin::Xor, Bin::Xor),
                        };
                        let t = self.s.m.bin(c, o1, a, b);
                        self.s.m.bin(c, o2, t, d)
                    }
                }
            }
            "v_mul_u32_u24" | "v_mul_i32_i24" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let (sh, op) = (
                    k(self, 8),
                    if name == "v_mul_i32_i24" {
                        Bin::AShr
                    } else {
                        Bin::LShr
                    },
                );
                let a = self.s.m.bin(c, Bin::Shl, a, sh);
                let a = self.s.m.bin(c, op, a, sh);
                let b = self.s.m.bin(c, Bin::Shl, b, sh);
                let b = self.s.m.bin(c, op, b, sh);
                self.s.m.bin(c, Bin::Mul, a, b)
            }
            "v_bfe_u32" | "v_bfe_i32" => {
                let (a, off, w) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let w = m31(self, w);
                self.bfe(a, off, w, name == "v_bfe_i32")
            }
            "v_bfi_b32" => {
                let (m, a, b) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let ones = k(self, u32::MAX);
                let nm = self.s.m.bin(c, Bin::Xor, m, ones);
                let x = self.s.m.bin(c, Bin::And, m, a);
                let y = self.s.m.bin(c, Bin::And, nm, b);
                self.s.m.bin(c, Bin::Or, x, y)
            }
            "v_max_i32" | "v_min_i32" | "v_max_u32" | "v_min_u32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let p = match name {
                    "v_max_i32" => pred::SGT,
                    "v_min_i32" => pred::SLT,
                    "v_max_u32" => pred::IUGT,
                    _ => pred::IULT,
                };
                let t = self.s.m.cmp(c, p, a, b);
                self.s.m.select(c, t, a, b)
            }
            "v_mul_hi_u32" | "v_mul_hi_i32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                self.mul_hi(a, b, name == "v_mul_hi_i32")
            }
            "v_alignbit_b32" | "v_alignbyte_b32" => {
                // The low dword of {a, b} >> shift.
                let (a, b, sh) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let sh = if name == "v_alignbyte_b32" {
                    let three = k(self, 3);
                    let t = self.s.m.bin(c, Bin::And, sh, three);
                    let k3 = k(self, 3);
                    self.s.m.bin(c, Bin::Shl, t, k3)
                } else {
                    m31(self, sh)
                };
                let k32 = k(self, 32);
                let lo = self.s.m.bin(c, Bin::LShr, b, sh);
                let left = self.s.m.bin(c, Bin::Sub, k32, sh);
                let left = m31(self, left);
                let hi = self.s.m.bin(c, Bin::Shl, a, left);
                let zero = k(self, 0);
                let none = self.s.m.cmp(c, pred::EQ, sh, zero);
                let hi = self.s.m.select(c, none, zero, hi);
                self.s.m.bin(c, Bin::Or, lo, hi)
            }
            "v_bfrev_b32" => {
                let a = s(self, 0)?;
                self.s
                    .op(c, "unary.i32", Attr::ReadNone, self.s.t.i32, 30, &[a])
            }
            "v_bcnt_u32_b32" => {
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[a]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let (sh, op) = (
                    k(self, 8),
                    if name == "v_mad_i32_i24" {
                        Bin::AShr
                    } else {
                        Bin::LShr
                    },
                );
                let a = self.s.m.bin(c, Bin::Shl, a, sh);
                let a = self.s.m.bin(c, op, a, sh);
                let b = self.s.m.bin(c, Bin::Shl, b, sh);
                let b = self.s.m.bin(c, op, b, sh);
                let m = self.s.m.bin(c, Bin::Mul, a, b);
                self.s.m.bin(c, Bin::Add, m, d)
            }
            "v_min3_i32" | "v_max3_i32" | "v_min3_u32" | "v_max3_u32" | "v_med3_i32"
            | "v_med3_u32" => {
                let (a, b, d) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                let signed = name.ends_with("i32");
                let (lt, gt) = if signed {
                    (pred::SLT, pred::SGT)
                } else {
                    (pred::IULT, pred::IUGT)
                };
                let pick = |l: &mut Self, p, x, y| {
                    let t = l.s.m.cmp(c, p, x, y);
                    l.s.m.select(c, t, x, y)
                };
                match &name[2..6] {
                    "min3" => {
                        let t = pick(self, lt, a, b);
                        pick(self, lt, t, d)
                    }
                    "max3" => {
                        let t = pick(self, gt, a, b);
                        pick(self, gt, t, d)
                    }
                    _ => {
                        let lo = pick(self, lt, a, b);
                        let hi = pick(self, gt, a, b);
                        let t = pick(self, lt, hi, d);
                        pick(self, gt, lo, t)
                    }
                }
            }
            "v_perm_b32" => {
                // Byte i of the result is byte S of {src0, src1} (src1 the
                // low dword) for selector byte S below 8; 8-11 repeat the
                // sign of bytes 1 and 3 of src1, then of src0; 12 is 0x00,
                // higher 0xFF.
                let Fields::Valu(v) = &inst.fields else {
                    unreachable!()
                };
                let sel = match v.src.get(2) {
                    Some(&Operand::Literal(x)) => x,
                    Some(&Operand::Const(k)) => crate::resource::inline(k).ok_or(name)?,
                    _ => {
                        // A computed selector: each byte picked at run time.
                        let (a, b, sv) = (s(self, 0)?, s(self, 1)?, s(self, 2)?);
                        let mut r = k(self, 0);
                        for i in 0..4u32 {
                            let (sh, ff) = (k(self, 8 * i), k(self, 0xFF));
                            let sel = self.s.m.bin(c, Bin::LShr, sv, sh);
                            let sel = self.s.m.bin(c, Bin::And, sel, ff);
                            // Select a dword and a byte within it.
                            // Later selects handle codes 8 and above.
                            let four = k(self, 4);
                            let zero = k(self, 0);
                            let high = self.s.m.bin(c, Bin::And, sel, four);
                            let high = self.s.m.cmp(c, pred::NE, high, zero);
                            let word = self.s.m.select(c, high, a, b);
                            let three = k(self, 3);
                            let index = self.s.m.bin(c, Bin::And, sel, three);
                            let bits = self.s.m.bin(c, Bin::Shl, index, three);
                            let x = self.s.m.bin(c, Bin::LShr, word, bits);
                            let mut byte = self.s.m.bin(c, Bin::And, x, ff);
                            // 8-11: the sign of bytes 1, 3 of src1, then of src0.
                            for (n, src, bit) in [(8, b, 15), (9, b, 31), (10, a, 15), (11, a, 31)]
                            {
                                let left = k(self, 31 - bit);
                                let t = self.s.m.bin(c, Bin::Shl, src, left);
                                let k31 = k(self, 31);
                                let t = self.s.m.bin(c, Bin::AShr, t, k31);
                                let t = self.s.m.bin(c, Bin::And, t, ff);
                                let kn = k(self, n);
                                let is = self.s.m.cmp(c, pred::EQ, sel, kn);
                                byte = self.s.m.select(c, is, t, byte);
                            }
                            let (k12, z) = (k(self, 12), k(self, 0));
                            let is12 = self.s.m.cmp(c, pred::EQ, sel, k12);
                            byte = self.s.m.select(c, is12, z, byte);
                            let above = self.s.m.cmp(c, pred::IUGT, sel, k12);
                            byte = self.s.m.select(c, above, ff, byte);
                            let at = k(self, 8 * i);
                            let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                            r = self.s.m.bin(c, Bin::Or, r, byte);
                        }
                        return Ok(r);
                    }
                };
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let mut r = k(self, 0);
                for i in 0..4 {
                    let pick = sel >> (8 * i) & 0xFF;
                    let byte = match pick {
                        0..=7 => {
                            let (src, n) = if pick < 4 { (b, pick) } else { (a, pick - 4) };
                            let sh = k(self, 8 * n);
                            let t = self.s.m.bin(c, Bin::LShr, src, sh);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        8..=11 => {
                            let src = if pick < 10 { b } else { a };
                            let bit = if pick % 2 == 0 { 15 } else { 31 };
                            let left = k(self, 31 - bit);
                            let t = self.s.m.bin(c, Bin::Shl, src, left);
                            let k31 = k(self, 31);
                            let t = self.s.m.bin(c, Bin::AShr, t, k31);
                            let ff = k(self, 0xFF);
                            self.s.m.bin(c, Bin::And, t, ff)
                        }
                        12 => continue,
                        _ => k(self, 0xFF),
                    };
                    let at = k(self, 8 * i);
                    let byte = self.s.m.bin(c, Bin::Shl, byte, at);
                    r = self.s.m.bin(c, Bin::Or, r, byte);
                }
                r
            }
            "v_bfm_b32" => {
                // ((1 << src0[4:0]) - 1) << src1[4:0]
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                let one = k(self, 1);
                let (a, b) = (m31(self, a), m31(self, b));
                let m = self.s.m.bin(c, Bin::Shl, one, a);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                self.s.m.bin(c, Bin::Shl, m, b)
            }
            "v_cvt_pk_u8_f32" => {
                // src0 rounded to nearest even and saturated to a byte, into
                // byte src1[1:0] of src2.
                let f = self.fsrc(inst, 0)?;
                let (b, d) = (s(self, 1)?, s(self, 2)?);
                let f = self.unary(26, f);
                let (zero, max) = (self.s.m.f32(0), self.s.m.f32(255.0f32.to_bits()));
                let f = self.binary(35, f, zero);
                let f = self.binary(36, f, max);
                let x = self.s.m.cast(c, Cast::FpToUi, f, self.s.t.i32);
                let (three, k3) = (k(self, 3), k(self, 3));
                let sh = self.s.m.bin(c, Bin::And, b, three);
                let sh = self.s.m.bin(c, Bin::Shl, sh, k3);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let ff = k(self, 0xFF);
                let hole = self.s.m.bin(c, Bin::Shl, ff, sh);
                let ones = k(self, u32::MAX);
                let hole = self.s.m.bin(c, Bin::Xor, hole, ones);
                let d = self.s.m.bin(c, Bin::And, d, hole);
                self.s.m.bin(c, Bin::Or, d, x)
            }
            "v_ffbl_b32" => {
                // -1 for zero, as DXIL's first-bit-low.
                let a = s(self, 0)?;
                self.s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 32, &[a])
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                // Bits of the mask's low (high) half below this lane, plus src1:
                // with an all-ones mask, the lane index.
                let (a, b) = (s(self, 0)?, s(self, 1)?);
                // Mesh lanes are the console's by construction; pixel and
                // vertex lanes are the host's, as their masks are.
                if self.mask_data == MaskData::Host {
                    // Host lanes: the mask must be one (a ballot) or all lanes.
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let host = match v.src.first() {
                        Some(&Operand::Const(193)) => true,
                        Some(&Operand::Scalar { code, .. }) => {
                            inst.read(Reg::S(code)).is_some_and(|m| {
                                self.x.st.masks.contains_key(&m) || self.x.st.highs.contains_key(&m)
                            })
                        }
                        _ => false,
                    };
                    if !host {
                        return Err("v_mbcnt of a mask that is no ballot (console lane layout)");
                    }
                    self.s.flags |= flags::WAVE_OPS;
                } else if self.s.mesh.is_none() {
                    self.cross_lane(false)?;
                }
                let lane = self.console_lane();
                let below = if name == "v_mbcnt_lo_u32_b32" {
                    lane
                } else {
                    let (k32, z) = (k(self, 32), k(self, 0));
                    let t = self.s.m.bin(c, Bin::Sub, lane, k32);
                    let low = self.s.m.cmp(c, pred::IULT, lane, k32);
                    self.s.m.select(c, low, z, t)
                };
                // (1 << below) - 1, all ones from 32 on.
                let (one, k32, ones) = (k(self, 1), k(self, 32), k(self, u32::MAX));
                let sh = m31(self, below);
                let m = self.s.m.bin(c, Bin::Shl, one, sh);
                let m = self.s.m.bin(c, Bin::Sub, m, one);
                let full = self.s.m.cmp(c, pred::IUGE, below, k32);
                let m = self.s.m.select(c, full, ones, m);
                let x = self.s.m.bin(c, Bin::And, a, m);
                let n = self
                    .s
                    .op(c, "unaryBits.i32", Attr::ReadNone, self.s.t.i32, 31, &[x]);
                self.s.m.bin(c, Bin::Add, n, b)
            }
            _ => return Err(name),
        })
    }

    fn compare(&mut self, inst: &Inst, rest: &str) -> Result<(), Why> {
        let (op, ty) = rest.rsplit_once('_').ok_or("a compare")?;
        let c = self.cur;
        let r = match ty {
            "f32" | "f16" if op == "class" => {
                // Bit k of src1 tests class k: signalling NaN, quiet NaN,
                // -inf, -normal, -denormal, -0, +0, +denormal, +normal, +inf.
                let f16 = ty == "f16";
                let x = if f16 {
                    let Fields::Valu(v) = &inst.fields else {
                        unreachable!()
                    };
                    let mut h = self.half_src(inst, 0)?;
                    if v.abs & 1 != 0 {
                        let m = self.s.m.i32(0x7FFF);
                        h = self.s.m.bin(c, Bin::And, h, m);
                    }
                    if v.neg & 1 != 0 {
                        let s = self.s.m.i32(0x8000);
                        h = self.s.m.bin(c, Bin::Xor, h, s);
                    }
                    h
                } else {
                    let x = self.fsrc(inst, 0)?;
                    self.as_int(x)
                };
                let mask = self.src(inst, 1)?;
                let k = |l: &mut Self, v: u32| l.s.m.i32(v);
                let (exp_sh, sign_sh, exp_mask, mant_mask, quiet_bit) = if f16 {
                    (10, 15, 0x1F, 0x03FF, 0x0200)
                } else {
                    (23, 31, 0xFF, 0x7F_FFFF, 0x40_0000)
                };
                let (k_exp, k_sign, k_emax, mant, quiet) = (
                    k(self, exp_sh),
                    k(self, sign_sh),
                    k(self, exp_mask),
                    k(self, mant_mask),
                    k(self, quiet_bit),
                );
                let e = self.s.m.bin(c, Bin::LShr, x, k_exp);
                let e = self.s.m.bin(c, Bin::And, e, k_emax);
                let m = self.s.m.bin(c, Bin::And, x, mant);
                let neg = self.s.m.bin(c, Bin::LShr, x, k_sign);
                let zero = k(self, 0);
                let (e0, emax) = (
                    self.s.m.cmp(c, pred::EQ, e, zero),
                    self.s.m.cmp(c, pred::EQ, e, k_emax),
                );
                let m0 = self.s.m.cmp(c, pred::EQ, m, zero);
                let q = self.s.m.bin(c, Bin::And, x, quiet);
                let q = self.s.m.cmp(c, pred::NE, q, zero);
                // Positive classes 6-9; negative ones are 11 minus those.
                let (normal, inf, zero_c, denorm) =
                    (k(self, 8), k(self, 9), k(self, 6), k(self, 7));
                let t = self.s.m.select(c, m0, zero_c, denorm);
                let t = self.s.m.select(c, e0, t, normal);
                let t = self.s.m.select(c, emax, inf, t);
                let eleven = k(self, 11);
                let mirrored = self.s.m.bin(c, Bin::Sub, eleven, t);
                let is_neg = self.s.m.cmp(c, pred::NE, neg, zero);
                let t = self.s.m.select(c, is_neg, mirrored, t);
                let (one, snan) = (k(self, 1), k(self, 0));
                let nan_class = self.s.m.select(c, q, one, snan);
                let yes = self.s.m.bool(true);
                let nan = self.s.m.bin(c, Bin::Xor, m0, yes);
                let nan = self.s.m.bin(c, Bin::And, nan, emax);
                let t = self.s.m.select(c, nan, nan_class, t);
                let bit = self.s.m.bin(c, Bin::LShr, mask, t);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                self.s.m.cmp(c, pred::NE, bit, zero)
            }
            "f32" | "f16" => {
                let (a, b) = if ty == "f16" {
                    if self.native_16bit {
                        (self.half_f16_src(inst, 0)?, self.half_f16_src(inst, 1)?)
                    } else {
                        (self.half_fsrc(inst, 0)?, self.half_fsrc(inst, 1)?)
                    }
                } else {
                    (self.fsrc(inst, 0)?, self.fsrc(inst, 1)?)
                };
                if op == "lg" {
                    // Ordered and not equal, false for a NaN, as `olt | ogt`.
                    // `fcmp one` means the same, but the AMD D3D12 driver
                    // runs it as unordered (true for a NaN) where NVIDIA
                    // and WARP do not; olt and ogt agree on all three.
                    let lt = self.s.m.cmp(c, pred::OLT, a, b);
                    let gt = self.s.m.cmp(c, pred::OGT, a, b);
                    self.s.m.bin(c, Bin::Or, lt, gt)
                } else {
                    let p = match op {
                        "f" => pred::FALSE,
                        "lt" => pred::OLT,
                        "eq" => pred::OEQ,
                        "le" => pred::OLE,
                        "gt" => pred::OGT,
                        "ge" => pred::OGE,
                        "o" => pred::ORD,
                        "u" => pred::UNO,
                        "nge" => pred::ULT,
                        "nlg" => pred::UEQ,
                        "ngt" => pred::ULE,
                        "nle" => pred::UGT,
                        "neq" => pred::UNE,
                        "nlt" => pred::UGE,
                        "tru" => pred::TRUE,
                        _ => return Err(inst.name()),
                    };
                    self.s.m.cmp(c, p, a, b)
                }
            }
            "u64" | "i64" => {
                let (a, b) = (self.src64(inst, 0)?, self.src64(inst, 1)?);
                let signed = ty == "i64";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    _ => return Err("a 64-bit compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            "u32" | "i32" | "u16" | "i16" => {
                let (a, b) = if ty.ends_with("16") {
                    if self.native_16bit {
                        (
                            self.half_i16_src(inst, 0, true)?,
                            self.half_i16_src(inst, 1, true)?,
                        )
                    } else {
                        let (mut a, mut b) = (self.half_src(inst, 0)?, self.half_src(inst, 1)?);
                        if ty == "i16" {
                            let k16 = self.s.m.i32(16);
                            for x in [&mut a, &mut b] {
                                let t = self.s.m.bin(c, Bin::Shl, *x, k16);
                                *x = self.s.m.bin(c, Bin::AShr, t, k16);
                            }
                        }
                        (a, b)
                    }
                } else {
                    (self.src(inst, 0)?, self.src(inst, 1)?)
                };
                let signed = ty == "i32" || ty == "i16";
                let p = match op {
                    "eq" => pred::EQ,
                    "ne" | "lg" => pred::NE,
                    "lt" if signed => pred::SLT,
                    "le" if signed => pred::SLE,
                    "gt" if signed => pred::SGT,
                    "ge" if signed => pred::SGE,
                    "lt" => pred::IULT,
                    "le" => pred::IULE,
                    "gt" => pred::IUGT,
                    "ge" => pred::IUGE,
                    "f" | "t" => {
                        self.lane(inst, Some(op == "t"));
                        return Ok(());
                    }
                    _ => return Err("an integer compare"),
                };
                self.s.m.cmp(c, p, a, b)
            }
            _ => return Err(inst.name()),
        };
        self.lane_bits_for(inst, r);
        Ok(())
    }

    fn lane(&mut self, inst: &Inst, value: Option<bool>) {
        let b = self.s.m.bool(value == Some(true));
        self.lane_bits_for(inst, b);
    }

    fn lane_bits_for(&mut self, inst: &Inst, r: V) {
        let Fields::Valu(v) = &inst.fields else {
            return;
        };
        let code = if inst.name().starts_with("v_cmpx") {
            Some(EXEC)
        } else {
            match v.dst {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            }
        };
        if let Some(lo) = code.and_then(|c| inst.write(Reg::S(c))) {
            self.lane_bits.insert(lo, r);
        }
        for &(_, w) in &inst.writes {
            self.vals
                .entry(w)
                .or_insert(Val::Missing("a lane mask read as data"));
        }
    }

    fn interp(&mut self, inst: &Inst, site: Site) -> Result<(), Why> {
        let Some(&interp) = self.interps.get(&site) else {
            // The first half of a pair: its second half interpolates the attribute itself, so
            // this half has no value of its own. Where its register is kept, a 16-bit write over
            // it reads 0 for the half it keeps (`v_fma_mix*`); read as data, the program is
            // translated once more with first halves evaluated as the pairs they start
            // ([`with_first_half_pairs`]). (Writing 0 here for every first half changed 59 of
            // the title's pixel programs that translated already, and translated none more.)
            return Err(FIRST_HALF);
        };
        let name = inst.name();
        let (dst, src) = match &inst.fields {
            Fields::Vintrp { dst, src, .. } => (*dst, Some(*src)),
            Fields::Valu(v) => {
                if v.abs != 0 || v.neg != 0 {
                    return Err("interpolation operand modifiers");
                }
                (v.dst.ok_or("an interpolation")?, v.src.get(1).copied())
            }
            _ => unreachable!(),
        };
        let Operand::Vector { reg, .. } = dst else {
            return Err("an interpolation");
        };
        // A float operand of the instruction.
        let float = |l: &mut Self, op: Option<Operand>| -> Result<V, Why> {
            let x = l.operand(inst, &op.ok_or("an interpolation operand")?)?;
            Ok(l.as_float(x))
        };
        // What the result adds to the evaluated channel (a second half's
        // first half, when the halves evaluate on their own).
        let mut add = None;
        let (attribute, eval) = match *interp {
            Interp::Interpolated {
                attribute,
                barycentric,
                ..
            } => {
                let mode = interp_mode(barycentric).ok_or("pull-model interpolation")?;
                let eval = if self.per_vertex(attribute.row) {
                    // The element is read per vertex elsewhere, so it is
                    // constant: weigh its vertices with SV_Barycentrics.
                    let mut ij = [None; 2];
                    for (index, w) in ij.iter_mut().enumerate() {
                        let x = match self.barycentric(barycentric, index as u8) {
                            Val::I32(x) => x,
                            Val::Missing(w) => return Err(w),
                            Val::Bit(_) => unreachable!(),
                        };
                        *w = Some(self.as_float(x));
                    }
                    Eval::Weights {
                        p0: true,
                        i: ij[0],
                        j: ij[1],
                    }
                } else {
                    Eval::Mode(mode)
                };
                (attribute, eval)
            }
            // P0, the provoking vertex: a flat (nointerpolation) input.
            Interp::Vertex {
                attribute,
                vertex: 2,
            } => (attribute, Eval::Mode(1)),
            // P10 and P20: what the first and second halves weigh, P1 - P0
            // and P2 - P0, which is what the hardware holds for an
            // attribute the program also interpolates.
            Interp::Vertex { attribute, vertex } if self.interpolated(attribute.row) => {
                let one = Some(self.s.m.f32(1f32.to_bits()));
                let (i, j) = if vertex == 0 {
                    (one, None)
                } else {
                    (None, one)
                };
                (attribute, Eval::Weights { p0: false, i, j })
            }
            Interp::Vertex { .. } => return Err("a non-provoking vertex value"),
            // A half of an interpolation with computed i or j: P0 + i P10,
            // or the old dst (f16: the third operand) + j P20.
            Interp::Weighted { attribute } if name.starts_with("v_interp_p1") => {
                let i = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: true,
                        i,
                        j: None,
                    },
                )
            }
            Interp::Weighted { attribute } => {
                let old = match &inst.fields {
                    Fields::Valu(v) => v.src.get(2).copied(),
                    _ => Some(dst),
                };
                add = Some(float(self, old)?);
                let j = Some(float(self, src)?);
                (
                    attribute,
                    Eval::Weights {
                        p0: false,
                        i: None,
                        j,
                    },
                )
            }
        };
        let packing = match &self.x.native.io {
            StageIo::Ps { inputs, .. } => inputs
                .iter()
                .find(|i| i.row == attribute.row && i.fp16)
                .map(|i| {
                    let packs = if i.pack2 {
                        input_packs(&self.x.native.io, &self.s.inputs)
                    } else {
                        Vec::new()
                    };
                    (i.pack2, packs)
                }),
            _ => None,
        };
        let f16 = name.ends_with("_f16");
        // The evaluated channel plus `add`, as a float.
        let total = |l: &mut Self, row: u8, ch: u8| -> Result<V, Why> {
            let x = l.eval_channel(row, ch, eval)?;
            let x = l.as_float(x);
            Ok(match add {
                Some(a) => l.s.m.bin(l.cur, Bin::Add, a, x),
                None => x,
            })
        };
        let x = match packing {
            None if f16 || attribute.high => return Err("a 16-bit read of a 32-bit input"),
            None => {
                let x = total(self, attribute.row, attribute.channel)?;
                self.as_int(x)
            }
            Some((pack2, packs)) => {
                // 16-bit values: one in the low half of each dword, or two
                // per dword (`packed_half`); the host's are 32-bit floats.
                let half = |l: &mut Self, h: u8| -> Result<Option<V>, Why> {
                    let src = if pack2 {
                        packed_half(&l.s.inputs, &packs, attribute.row, h)
                    } else {
                        h.is_multiple_of(2).then_some((attribute.row, h / 2))
                    };
                    match src {
                        Some((row, ch)) => total(l, row, ch).map(Some),
                        None => Ok(None),
                    }
                };
                let to_f16 = |l: &mut Self, f: V| {
                    let i32t = l.s.t.i32;
                    l.s.op(l.cur, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
                };
                let h = 2 * attribute.channel + u8::from(attribute.high);
                let c = self.cur;
                if name == "v_interp_p1ll_f16" {
                    // An f32 result from 16-bit vertex values.
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    self.as_int(f)
                } else if f16 {
                    let f = half(self, h)?.ok_or("a packed input half no element holds")?;
                    let lo = to_f16(self, f);
                    self.low_half(inst, reg, lo)
                } else if matches!(eval, Eval::Mode(1)) {
                    // The whole dword of a flat input: both halves.
                    let h = 2 * attribute.channel;
                    let z = self.s.m.i32(0);
                    let lo = match half(self, h)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let hi = match half(self, h + 1)? {
                        Some(f) => to_f16(self, f),
                        None => z,
                    };
                    let k16 = self.s.m.i32(16);
                    let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                    self.s.m.bin(c, Bin::Or, lo, hi)
                } else {
                    return Err("32-bit interpolation of a 16-bit input");
                }
            }
        };
        // A pixel interpolates in every lane; guards only hide inactive ones.
        self.write(inst, Reg::V(reg), x, None);
        Ok(())
    }

    /// Whether the program reads attribute row `row` per vertex (an
    /// interpolation with computed barycentrics, or P10 or P20): then its
    /// element is declared constant and read with `attributeAtVertex`.
    fn per_vertex(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Weighted { attribute } => attribute.row == row,
            Interp::Vertex { attribute, vertex } => {
                attribute.row == row && vertex != 2 && self.interpolated(row)
            }
            Interp::Interpolated { .. } => false,
        })
    }

    /// Whether the program interpolates attribute row `row` (so the
    /// hardware holds P1 - P0 and P2 - P0 for it).
    fn interpolated(&self, row: u8) -> bool {
        self.x.io.interps.iter().any(|(_, i)| match *i {
            Interp::Interpolated { attribute, .. } | Interp::Weighted { attribute } => {
                attribute.row == row
            }
            Interp::Vertex { .. } => false,
        })
    }

    /// Channel `ch` of input row `row` evaluated as `eval` says, as raw bits.
    fn eval_channel(&mut self, row: u8, ch: u8, eval: Eval) -> Result<V, Why> {
        let (id, col) = self
            .find_input(row, ch)
            .ok_or("an input the signature lacks")?;
        let mode = match eval {
            Eval::Mode(mode) => mode,
            Eval::Weights { .. } => 1,
        };
        let e = &mut self.s.inputs[id];
        if e.interp != mode && e.usage != 0 {
            return Err("one input interpolated two ways");
        }
        e.interp = mode;
        let Eval::Weights { p0, i, j } = eval else {
            return match self.load_any_input(id, col) {
                Val::I32(x) => Ok(x),
                _ => Err("an input"),
            };
        };
        let v0 = self.vertex_input(id, col, 0);
        let c = self.cur;
        let mut acc = p0.then_some(v0);
        for (k, w) in [(1, i), (2, j)] {
            let Some(w) = w else { continue };
            let vk = self.vertex_input(id, col, k);
            let d = self.s.m.bin(c, Bin::Sub, vk, v0);
            acc = Some(match acc {
                Some(a) => self.fmad(w, d, a),
                None => self.s.m.bin(c, Bin::Mul, w, d),
            });
        }
        let acc = acc.ok_or("an interpolation")?;
        Ok(self.as_int(acc))
    }

    /// Vertex `k` (0 the provoking vertex, as `barycentric` orders them)
    /// of a constant input element's channel, as a float.
    fn vertex_input(&mut self, id: usize, col: u8, k: u8) -> V {
        let e = &mut self.s.inputs[id];
        e.usage |= 1 << col;
        let int = e.comp != 9;
        let (ty, suffix) = if int {
            (self.s.t.i32, ".i32")
        } else {
            (self.s.t.f32, ".f32")
        };
        self.s.flags |= flags::BARYCENTRICS;
        let entry = self.s.entry;
        let sig = self.sig_id(true, id);
        let args = [
            self.s.m.i32(sig),
            self.s.m.i32(0),
            self.s.m.i8(col),
            self.s.m.i8(k),
        ];
        let v = self.s.op(
            entry,
            &format!("attributeAtVertex{suffix}"),
            Attr::ReadNone,
            ty,
            137,
            &args,
        );
        if int {
            self.s.m.cast(entry, Cast::Bitcast, v, self.s.t.f32)
        } else {
            v
        }
    }

    /// `x` (an f16 in the low bits) as the low half of VGPR `reg`: 16-bit
    /// results keep the register's high half (GFX10).
    fn low_half(&mut self, inst: &Inst, reg: u16, x: V) -> V {
        let c = self.cur;
        let old = match inst.read(Reg::V(reg)).map(|o| self.i32_of(o)) {
            Some(Ok(o)) => o,
            _ => self.s.m.i32(0),
        };
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let old = self.s.m.bin(c, Bin::And, old, high);
        let x = self.s.m.bin(c, Bin::And, x, low);
        self.s.m.bin(c, Bin::Or, old, x)
    }

    fn image(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.effect_guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (5, 3)
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + u16::from(k)));
            }
        }
        // Full 32-bit address VGPR at `reg_idx` (offset, bias, z-compare).
        let addr_u32 = |l: &mut Self, reg_idx: usize| -> Result<V, Why> {
            let r = *regs.get(reg_idx).ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            l.i32_of(v)
        };
        // With a16, two 16-bit components per VGPR starting at `base_reg`, low half first.
        let addr_packed = |l: &mut Self, base_reg: usize, k: usize| -> Result<V, Why> {
            let x = addr_u32(l, base_reg + if *a16 { k / 2 } else { k })?;
            if !*a16 {
                return Ok(x);
            }
            let c = l.cur;
            let (sh, mask) = (l.s.m.i32(16 * (k as u32 % 2)), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> { addr_packed(l, 0, k) };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav);
        // A cube or cube array the code samples as a 2D array (layer = 6 x
        // index + face, face coordinates in 0..1), by the compiler's table
        // (`VICTORY_DESC_TABLE=1`): sampled as the cube (array) it is, so the
        // handle matches the cube view the host keeps in its slot.
        let cube_layers = (*dim == 5
            && !*unorm
            && matches!(
                name,
                "image_sample"
                    | "image_sample_cl"
                    | "image_sample_lz"
                    | "image_sample_l"
                    | "image_sample_b"
                    | "image_sample_b_cl"
                    | "image_sample_c"
                    | "image_sample_c_cl"
                    | "image_sample_c_lz"
            ))
        .then(|| self.table_entry(src))
        .flatten()
        .map(|d| d.kind)
        .filter(|&k| k == crate::native::KIND_CUBE || k == crate::native::KIND_CUBE_ARRAY);
        let kind = cube_layers.map_or(kind, u32::from);
        let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // GLC returns the old value. DXIL implements subtraction by adding
            // the two's complement of the operand at the same width.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            if *d16 || *a16 {
                return Err("a 16-bit image atomic");
            }
            // Compare-exchange consumes a replacement followed by a comparand.
            let compare = code == u32::MAX;
            let wide = match (compare, *dmask) {
                (false, 1) | (true, 3) => false,
                (false, 3) | (true, 15) => true,
                _ => return Err("an image atomic data mask"),
            };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let width = if wide { 2 } else { 1 };
            let vals = self.vgprs(inst, data, if compare { 2 * width } else { width })?;
            let (ty, component) = if wide {
                self.s.flags |= flags::INT64 | flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64;
                (self.s.m.int(64), 0x107) // one uint64_t in an R32G32_UINT view
            } else {
                (self.s.t.i32, 0x105)
            };
            let original = if wide {
                self.join64(vals[0], vals[1])
            } else {
                vals[0]
            };
            let value = if op == "sub" {
                let zero = self.s.m.int_const(ty, 0);
                self.s.m.bin(c, Bin::Sub, zero, original)
            } else {
                original
            };
            let h = self.handle(site, src, false, (kind | 0x1000, component))?;
            let mut args = vec![h];
            let (intrinsic, opcode) = if compare {
                let comparand = if wide {
                    self.join64(vals[2], vals[3])
                } else {
                    vals[1]
                };
                args.extend(cs);
                args.extend([comparand, value]);
                let intrinsic = if wide {
                    "atomicCompareExchange.i64"
                } else {
                    "atomicCompareExchange.i32"
                };
                (intrinsic, 79)
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                (
                    if wide {
                        "atomicBinOp.i64"
                    } else {
                        "atomicBinOp.i32"
                    },
                    78,
                )
            };
            let at = self.begin_guarded(guard);
            let r = self
                .s
                .op(self.cur, intrinsic, Attr::NoUnwind, ty, opcode, &args);
            if cache.glc {
                let old = self.end_guarded(at, &[(r, original)])[0];
                if wide {
                    let (lo, hi) = self.split64(old);
                    self.write(inst, Reg::V(reg), lo, None);
                    self.write(inst, Reg::V(reg + 1), hi, None);
                } else {
                    self.write(inst, Reg::V(reg), old, None);
                }
            } else {
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if store {
            if name != "image_store" {
                return Err("an image store to a mip level");
            }
            // shortcut: stores are taken to write all four channels of a
            // float format (the console converts by the view's format).
            if *dmask != 0xF {
                return Err("an image store of some channels");
            }
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            let mut vals = Vec::new();
            for k in 0..4u8 {
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + u16::from(r))).ok_or("image store data")?;
                vals.push(if *d16 {
                    if self.native_16bit
                        && let Some(&hf) = self.half_floats.get(&(v, k % 2 == 1))
                    {
                        self.s.m.cast(self.cur, Cast::FpExt, hf, self.s.t.f32)
                    } else {
                        let mut x = self.i32_of(v)?;
                        if k % 2 == 1 {
                            let k16 = self.s.m.i32(16);
                            x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                        }
                        let f32t = self.s.t.f32;
                        self.s
                            .op(self.cur, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x])
                    }
                } else {
                    self.float_of(v)?
                });
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let has_cl = name.ends_with("_cl");
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" | "image_sample_cl" => (60, true),
            "image_sample_lz" | "image_sample_l" | "image_sample_lz_o" => (62, true),
            "image_sample_b" | "image_sample_b_cl" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_sample_c_cl" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l" | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            let mip = if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                self.write(inst, Reg::V(reg + k as u16), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let h = self.handle(site, src, false, props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        // A gather at a named level, done as four texel reads (below).
        let mut gathered: Option<[V; 4]> = None;
        let r = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let sh = self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?;
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only).
            let offset_word = name.ends_with("_o");
            let first = usize::from(offset_word)
                + usize::from(name.starts_with("image_sample_b"))
                + usize::from(cmp);
            // Coordinates the size divides (not the array slice); explicit
            // gradients (x then y) come before the coordinates.
            let spatial = coords - usize::from(kind == 6 || kind == 7);
            // A cube's gradients are the two of its face coordinates.
            let grads = if kind == 5 { 2 } else { spatial };
            let deriv_regs = if op == 63 {
                if *a16 {
                    grads.div_ceil(2)
                } else {
                    grads
                }
            } else {
                0
            };
            let coord_base = first + 2 * deriv_regs;
            let mut cs = vec![fu; 4];
            // With a16, sampling coordinates, gradients, LOD and clamp are f16.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    let f = l.s.t.f32;
                    l.s.op(l.cur, "legacyF16ToF32", Attr::ReadNone, f, 131, &[x])
                } else {
                    l.as_float(x)
                }
            };
            if kind == 5 && (*unorm || op == 81) {
                return Err("a cube sample with texel coordinates or a level query");
            }
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                let x = addr_packed(self, coord_base, k)?;
                *slot = to_float(self, x);
            }
            if cube_layers.is_some() {
                // The layer rounds to the nearest whole one (even on a tie);
                // its face is the layer mod 6, the cube the rest.
                let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
                let (one, half, six) = (k(self, 1.0), k(self, 0.5), k(self, 6.0));
                let layer = self.unary(26, cs[2]);
                let up = self.s.m.bin(c, Bin::Add, layer, half);
                let sixths = self.s.m.bin(c, Bin::SDiv, up, six);
                let cube = self.unary(27, sixths);
                let whole = self.s.m.bin(c, Bin::Mul, cube, six);
                let face = self.s.m.bin(c, Bin::Sub, layer, whole);
                // Face coordinates as a cube sample has them (1..2).
                let s_ = self.s.m.bin(c, Bin::Add, cs[0], one);
                let t_ = self.s.m.bin(c, Bin::Add, cs[1], one);
                let dir = self.cube_direction(s_, t_, face);
                cs[..3].copy_from_slice(&dir);
                cs[3] = if kind == 9 { cube } else { fu };
            } else if kind == 5 {
                let dir = self.cube_direction(cs[0], cs[1], cs[2]);
                cs[..3].copy_from_slice(&dir);
            }
            if *unorm {
                // Texel coordinates: divided by the size of level 0.
                let i32t = self.s.t.i32;
                let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                let z = self.s.m.i32(0);
                let d = self
                    .s
                    .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                    let n = self.s.m.extract(c, d, k as u32);
                    let n = self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32);
                    *slot = self.s.m.bin(c, Bin::SDiv, *slot, n);
                }
            }
            if op == 81 {
                // The clamped then the unclamped level of detail.
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                let f32t = self.s.t.f32;
                // The level comes from the coordinates the size divides: an array's layer
                // is none of them (DXIL wants it undefined).
                let mut at = [fu; 3];
                at[..spatial].copy_from_slice(&cs[..spatial]);
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, at[0], at[1], at[2], clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u16), x, guard);
                }
                return Ok(());
            }
            let offsets = if kind == 5 || kind == 9 {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            if offset_word && offsets > 0 {
                let w = addr_val(self, 0)?;
                for (k, at) in [(0, 26), (1, 18)].into_iter().take(offsets.min(2)) {
                    // Bits at..at+5 sign-extended: shift up, then down.
                    let left = self.s.m.i32(at);
                    let t = self.s.m.bin(c, Bin::Shl, w, left);
                    let k26 = self.s.m.i32(26);
                    os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                }
            }
            let mut args = vec![h, sh];
            args.extend(&cs);
            let clamp = if has_cl {
                let x = addr_packed(self, coord_base, coords)?;
                to_float(self, x)
            } else {
                fu
            };
            match op {
                // Outside a pixel shader there are no screen derivatives:
                // the validator refuses `sample` there ("features
                // incompatible with the shader stage": 730 compute programs,
                // among them the G-buffer resolves and the sky), and what a
                // driver does with it is its own affair.
                // shortcut: such a sample reads level 0 (a bias: that
                // level). The console takes derivatives from neighbouring
                // lanes there; compute them from the lanes if a resolve
                // shows the wrong mip.
                60 if !self.s.pixel => {
                    args.extend(&os);
                    args.push(self.s.m.f32(0));
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                60 => {
                    if offset_word {
                        // DXIL wants immediate offsets in -8..=7 here; the
                        // console's are 6-bit and may be computed. A
                        // constant word in range becomes immediates
                        // (upstream PR #634); anything else keeps the
                        // offsets computed above (upstream refuses those).
                        let w = addr_val(self, 0)?;
                        if let Some(w) = self.s.m.int_value(w) {
                            let w = w as u32;
                            let field = |k: usize| {
                                let x = (w >> (8 * k) & 0x3F) as i32;
                                if x >= 32 { x - 64 } else { x }
                            };
                            let n = offsets.min(2);
                            if (0..n).all(|k| (-8..=7).contains(&field(k))) {
                                for (k, o) in os.iter_mut().enumerate().take(n) {
                                    *o = self.s.m.i32(field(k) as u32);
                                }
                            }
                        }
                    }
                    args.extend(&os);
                    args.push(clamp);
                    self.s
                        .op(c, "sample.f32", Attr::ReadOnly, self.s.t.res_ret, 60, &args)
                }
                61 => {
                    // With a16 the bias is an f16 in the low half of its
                    // word (the word is whole, the value is not).
                    let bias = addr_u32(self, usize::from(offset_word))?;
                    let bias = if *a16 {
                        let low = self.s.m.i32(0xFFFF);
                        let bias = self.s.m.bin(c, Bin::And, bias, low);
                        to_float(self, bias)
                    } else {
                        self.as_float(bias)
                    };
                    args.extend(&os);
                    if self.s.pixel {
                        args.extend([bias, clamp]);
                        self.s.op(
                            c,
                            "sampleBias.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            61,
                            &args,
                        )
                    } else {
                        // As above: the bias is the level.
                        args.push(bias);
                        self.s.op(
                            c,
                            "sampleLevel.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            62,
                            &args,
                        )
                    }
                }
                63 if kind == 5 => {
                    // A cube with explicit gradients: the host wants them
                    // as changes of the direction, the console gives the
                    // changes of the face coordinates (the face is one
                    // unit wide). The level they select is taken from the
                    // longer of the two, in texels, and sampled directly.
                    // shortcut: no anisotropic filtering for these samples
                    // (the longer axis alone decides the level).
                    let mut len = [fu; 2];
                    for (axis, slot) in len.iter_mut().enumerate() {
                        let mut sum = self.s.m.f32(0);
                        for k in 0..2 {
                            let x = addr_packed(self, first + axis * deriv_regs, k)?;
                            let x = to_float(self, x);
                            let sq = self.s.m.bin(c, Bin::Mul, x, x);
                            sum = self.s.m.bin(c, Bin::Add, sum, sq);
                        }
                        *slot = self.unary(24, sum); // square root
                    }
                    let longer = self.binary(35, len[0], len[1]); // maximum
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let width = self.s.m.extract(c, d, 0);
                    let width = self.s.m.cast(c, Cast::UiToFp, width, self.s.t.f32);
                    let texels = self.s.m.bin(c, Bin::Mul, longer, width);
                    // log2 = natural logarithm / ln 2; a length of 0 gives
                    // minus infinity, which the sampler clamps to level 0.
                    let ln = self.unary(23, texels);
                    let per_ln2 = self.s.m.f32(std::f32::consts::LOG2_E.to_bits());
                    let lod = self.s.m.bin(c, Bin::Mul, ln, per_ln2);
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                63 => {
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_packed(self, first, k)?;
                        g[k] = to_float(self, x);
                        let y = addr_packed(self, first + deriv_regs, k)?;
                        g[3 + k] = to_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    args.push(clamp);
                    self.s.op(
                        c,
                        "sampleGrad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        63,
                        &args,
                    )
                }
                64 | 65 => {
                    let reference = addr_u32(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let name = if op == 64 {
                        args.push(clamp);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    self.s
                        .op(c, name, Attr::ReadOnly, self.s.t.res_ret, op, &args)
                }
                62 => {
                    let lod = if name == "image_sample_l" {
                        let x = addr_packed(self, coord_base, coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if matches!(name, "image_gather4_l" | "image_gather4_l_o")
                        && coords == 2
                        && spatial == 2
                    {
                        // The host's gather has no level: it read level 0
                        // where the title names one (the depth pyramid its
                        // occlusion tests read: most of the world was
                        // culled against the wrong depths). The four texels
                        // are read at the level instead, in the gather's
                        // order: (u0,v1) (u1,v1) (u1,v0) (u0,v0).
                        // With an offset too (`image_gather4_l_o`): the
                        // offset is in texels of that level.
                        // The title's meshlet culling takes a 4x4 block of
                        // the pyramid as one gather and three offset ones
                        // ((2,0), (0,2), (2,2)); the three read level 0,
                        // two texels beside the first one's place, so a
                        // meshlet three or four texels wide was tested
                        // against a quarter of what it covers.
                        // shortcut: the level is rounded to a whole one and
                        // coordinates past the edge are clamped, whatever
                        // the sampler says.
                        let lod = addr_packed(self, coord_base, coords)?;
                        let lod = to_float(self, lod);
                        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
                        let zero = self.s.m.f32(0);
                        let lod = self.binary(35, lod, zero); // maximum
                        let lod = self.unary(26, lod); // round to nearest
                        let mip = self.s.m.cast(c, Cast::FpToUi, lod, i32t);
                        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                        let d = self
                            .s
                            .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
                        let half = self.s.m.f32(0.5f32.to_bits());
                        let one = self.s.m.f32(1.0f32.to_bits());
                        let (mut lo, mut hi) = ([iu; 2], [iu; 2]);
                        for k in 0..2 {
                            let n = self.s.m.extract(c, d, k as u32);
                            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
                            let last = self.s.m.bin(c, Bin::Sub, n, one);
                            let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
                            let t = self.s.m.bin(c, Bin::Sub, t, half);
                            let first = self.unary(27, t); // round down
                            // The offset word's field (0 without one).
                            let by = self.s.m.cast(c, Cast::SiToFp, os[k], f32t);
                            let first = self.s.m.bin(c, Bin::Add, first, by);
                            let next = self.s.m.bin(c, Bin::Add, first, one);
                            for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                                let x = self.binary(35, x, zero); // maximum
                                let x = self.binary(36, x, last); // minimum
                                *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
                            }
                        }
                        let ch = dmask.trailing_zeros();
                        let mut g = [fu; 4];
                        let mut read = None;
                        let texels = [(lo[0], hi[1]), (hi[0], hi[1]), (hi[0], lo[1]), (lo[0], lo[1])];
                        for (slot, (x, y)) in g.iter_mut().zip(texels) {
                            let r = self.s.op(
                                c,
                                "textureLoad.f32",
                                Attr::ReadOnly,
                                self.s.t.res_ret,
                                66,
                                &[h, mip, x, y, iu, iu, iu, iu],
                            );
                            *slot = self.s.m.extract(c, r, ch);
                            read = Some(r);
                        }
                        gathered = Some(g);
                        read.expect("four reads")
                    } else {
                        args.extend(&os[..2]);
                        args.push(self.s.m.i32(dmask.trailing_zeros()));
                        self.s.op(
                            c,
                            "textureGather.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            73,
                            &args,
                        )
                    }
                }
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &args,
            )
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let img_d16_native = *d16
            && self.native_16bit
            && !f16_nearest_on()
            && (0..channels.len().div_ceil(2)).any(|k| {
                inst.write(Reg::V(reg + k as u16))
                    .is_some_and(|w| self.uses_16bit.contains(&w))
            });
        if img_d16_native {
            let half = self.s.m.half();
            let i32t = self.s.t.i32;
            let k16 = self.s.m.i32(16);
            for (k, pair) in channels.chunks(2).enumerate() {
                let want = inst
                    .write(Reg::V(reg + k as u16))
                    .is_some_and(|w| self.uses_16bit.contains(&w));
                let ch_val = |l: &mut Self, ch: u32| match gathered {
                    Some(g) => g[ch as usize],
                    None => l.s.m.extract(c, r, ch),
                };
                if want {
                    let f0 = ch_val(self, pair[0]);
                    let lo = self.s.m.cast(c, Cast::FpTrunc, f0, half);
                    let hi = match pair.get(1) {
                        Some(&ch1) => {
                            let f1 = ch_val(self, ch1);
                            self.s.m.cast(c, Cast::FpTrunc, f1, half)
                        }
                        None => self.s.m.f16(0),
                    };
                    self.write_packed_16(inst, reg + k as u16, lo, hi, true, guard);
                } else {
                    let f0 = ch_val(self, pair[0]);
                    let lo = self
                        .s
                        .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f0]);
                    let x = match pair.get(1) {
                        Some(&ch1) => {
                            let f1 = ch_val(self, ch1);
                            let hi = self
                                .s
                                .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f1]);
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, lo, hi)
                        }
                        None => lo,
                    };
                    self.write(inst, Reg::V(reg + k as u16), x, guard);
                }
            }
            return Ok(());
        }
        let mut xs = Vec::new();
        for ch in channels {
            let x = match gathered {
                Some(g) => g[ch as usize],
                None => self.s.m.extract(c, r, ch),
            };
            xs.push(if *d16 {
                // shortcut: d16 results are taken as floats (rounded to
                // nearest even); integer formats would keep 16 bits.
                let i32t = self.s.t.i32;
                self.s
                    .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[x])
            } else {
                self.as_int(x)
            });
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u16), x, guard);
        }
        Ok(())
    }

    /// The direction a cube sample's face coordinates stand for: the
    /// console takes s and t in [1, 2] (`v_cubesc`/`v_cubetc` over
    /// `|v_cubema|`, plus 1.5) and the face id (`v_cubeid`), which the
    /// host's cube sampling turns back into the same texel.
    // shortcut: the view is taken as a cube, not a cube array (whose face
    // operand adds 8 × the slice).
    fn cube_direction(&mut self, s: V, t: V, face: V) -> [V; 3] {
        let c = self.cur;
        let k = |l: &mut Self, v: f32| l.s.m.f32(v.to_bits());
        let (two, three) = (k(self, 2.0), k(self, 3.0));
        let u = self.s.m.bin(c, Bin::Mul, s, two);
        let u = self.s.m.bin(c, Bin::Sub, u, three);
        let v = self.s.m.bin(c, Bin::Mul, t, two);
        let v = self.s.m.bin(c, Bin::Sub, v, three);
        let z = self.s.m.f32(0x8000_0000);
        let (nu, nv) = (
            self.s.m.bin(c, Bin::Sub, z, u),
            self.s.m.bin(c, Bin::Sub, z, v),
        );
        let (one, mone) = (k(self, 1.0), k(self, -1.0));
        let f = self.s.m.cast(c, Cast::FpToUi, face, self.s.t.i32);
        // Per face +x, -x, +y, -y, +z, -z.
        let table = [
            [one, mone, u, u, u, nu],
            [nv, nv, one, mone, nv, nv],
            [nu, u, v, nv, one, mone],
        ];
        table.map(|row| {
            let mut r = row[0];
            for (n, &x) in row.iter().enumerate().skip(1) {
                let kn = self.s.m.i32(n as u32);
                let is = self.s.m.cmp(c, pred::EQ, f, kn);
                r = self.s.m.select(c, is, x, r);
            }
            r
        })
    }

    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.root_copy = None;
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // The host has no console buffer cache to invalidate.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !name.starts_with("tbuffer_load_format_") {
            return Err(name);
        }
        let site = (b, i);
        let guard = self.effect_guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first.
        let d16 = name.starts_with("buffer_") && name.contains("_format_d16_");
        let plain = name.replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + u16::from(k))).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = self.s.m.bin(c, Bin::Add, off, o);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = self.s.m.bin(c, Bin::Add, off, so);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        // Sixteen bits a channel through a view of a table (`VICTORY_HALF_VIEWS=1`):
        // the bits go as unsigned integers, and the host is told so it shows
        // 16-bit float or signed buffer views there as their unsigned twins.
        let place = typed.then(|| self.table_place(src)).flatten().filter(|p| {
            self.halves_only.contains(p) && (d16 || self.format_load_read_as_halves(inst))
        });
        // A typed access at a place shown as a 32-bit integer view (see
        // `uint_places`) moves integers too: i32 loads and stores, unconverted.
        let uint_place = typed
            && !d16
            && self
                .table_place(src)
                .is_some_and(|p| self.uint_places.contains(&p));
        let halves = place.is_some() || uint_place;
        if let Some(place) = place {
            self.half_views.insert(place);
        }
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = self.s.m.bin(c, Bin::Add, off, b);
        }
        if let Some(x) = extra {
            off = self.s.m.bin(c, Bin::Add, off, x);
        }
        // An atomic on a typed buffer UAV (`RWBuffer<uint>`) by the compiler's
        // table (`VICTORY_DESC_TABLE=1`): the host keeps the title's typed
        // view in that slot, so a raw or structured access would read a
        // descriptor of another type. Its element: the index plus the byte
        // offset in dwords (typed atomics are on 32-bit single-channel
        // formats, whose elements are 4 bytes).
        let typed_atomic = (atomic.is_some()
            && !typed
            && self.table_entry(src).is_some_and(|d| {
                d.class == crate::native::CLASS_UAV && d.kind == crate::native::KIND_TYPED_BUFFER
            }))
        .then(|| {
            let two = self.s.m.i32(2);
            let dwords = self.s.m.bin(c, Bin::LShr, off, two);
            match index {
                Some(i) => self.s.m.bin(c, Bin::Add, i, dwords),
                None => dwords,
            }
        });
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        if let Some(stride) = self.slot_stride(src)?
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = self.s.m.bin(c, Bin::Mul, element, stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.s.m.bin(c, Bin::Mul, element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let h = self.handle(site, src, false, (13, 0x1_0000))?;
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.s.m.bin(c, Bin::Mul, i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            for k in 0..count {
                let four = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, byte, four);
                let x = self.cbuffer_dword(h, a);
                self.write(inst, Reg::V(reg + k as u16), x, guard);
            }
            return Ok(());
        }
        if self.root_address(src).is_some() {
            // Title memory by address: the byte in the host copy from here on.
            if let Some(element) = index {
                if used.is_none_or(|u| u.stride != 1) {
                    return Err("an indexed access through a root view by address");
                }
                off = self.s.m.bin(c, Bin::Add, element, off);
                index = None;
            }
            if let Some((_, byte)) = self.root_memory(src, off, guard, store || atomic.is_some()) {
                off = byte;
            }
        }
        let c = self.cur;
        let uav = store || atomic.is_some() || used.is_some_and(|u| u.kind == ResourceType::Uav);
        let u = if uav { 0x1000 } else { 0 };
        let iu = self.s.m.undef(self.s.t.i32);
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with two atomic operations that touch
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    self.s.m.bin(c, Bin::Add, index, off)
                }
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            if !store {
                let mask = self.s.m.i8(1);
                let align = self.s.m.i32(4);
                let dword = |l: &mut Self, at: V| {
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, at, iu, mask, align],
                    );
                    let f = l.s.m.extract(c, r, 0);
                    l.as_int(f)
                };
                let low = dword(self, aligned);
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                if bits == 16 {
                    let high = dword(self, next);
                    let high = self.s.m.bin(c, Bin::Shl, high, k8);
                    let high = self.s.m.select(c, straddles, high, zero);
                    x = self.s.m.bin(c, Bin::Or, x, high);
                }
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let v = self.vgprs(inst, d, 1)?[0];
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let (and, or) = (self.s.m.i32(1), self.s.m.i32(2));
            let i32t = self.s.t.i32;
            let at = self.begin_guarded(guard);
            for (op, x) in [(and, keep), (or, set)] {
                let args = [h, op, aligned, iu, iu, x];
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
            }
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                for (op, x) in [(and, keep_next), (or, set_next)] {
                    let args = [h, op, next, iu, iu, x];
                    self.s
                        .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args);
                }
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            let vals = self.vgprs(inst, d, if op == u32::MAX { 2 } else { 1 })?;
            // One uint32 per element of a typed view (see `typed_atomic`).
            let (h, coords) = if let Some(element) = typed_atomic {
                (self.handle(site, src, false, (10 | 0x1000, 0x105))?, [element, iu, iu])
            } else {
                match index {
                    // A raw buffer (stride 1) read by index: the index is the byte.
                    Some(index) if used.is_some_and(|u| u.stride == 1) => {
                        let byte = self.s.m.bin(c, Bin::Add, index, off);
                        (self.handle(site, src, false, (11 | u, 0))?, [byte, iu, iu])
                    }
                    Some(index) => {
                        let stride = used.map_or(0, |u| u.stride);
                        if stride < 4 || !stride.is_multiple_of(4) {
                            return Err("a structured buffer of unknown stride");
                        }
                        let h = self.handle(site, src, false, (12 | u, stride))?;
                        (h, [index, off, iu])
                    }
                    None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
                }
            };
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            let at = self.begin_guarded(guard);
            let i32t = self.s.t.i32;
            let r = if op == u32::MAX {
                // cmpswap: data is (new, compare).
                let mut args = vec![h];
                args.extend(coords);
                args.extend([vals[1], vals[0]]);
                self.s.op(
                    self.cur,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &args,
                )
            } else {
                let mut args = vec![h, self.s.m.i32(op)];
                args.extend(coords);
                args.push(vals[0]);
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args)
            };
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if d16 {
                // Through a view of a table each half is stored as it is
                // (`halves`). Reached another way:
                // shortcut: d16 data is taken as f16 (integer formats would
                // keep 16 bits), widened for the 32-bit float store.
                let mut wide = Vec::new();
                for k in 0..count {
                    let mut x = vals[(k / 2) as usize];
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    if halves {
                        let low = self.s.m.i32(0xffff);
                        wide.push(self.s.m.bin(c, Bin::And, x, low));
                        continue;
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    wide.push(self.as_int(f));
                }
                vals = wide;
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores are taken to write all four channels
                // of a float format (or four unsigned integers when `halves`).
                if count != 4 || *offen || *offset != 0 {
                    return Err("a typed buffer store of some channels or at an offset");
                }
                let component = if halves { 0x405 } else { 0x409 };
                args.push(self.handle(site, src, false, (10 | u, component))?);
                args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                for x in vals {
                    args.push(if halves { x } else { self.as_float(x) });
                }
                (
                    69,
                    if halves {
                        "bufferStore.i32"
                    } else {
                        "bufferStore.f32"
                    },
                )
            } else {
                match index {
                    // A raw buffer (stride 1) written by index: the index is the byte.
                    Some(index) if used.is_some_and(|u| u.stride == 1) => {
                        let byte = self.s.m.bin(c, Bin::Add, index, off);
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([byte, iu]);
                    }
                    Some(index) => {
                        let stride = used.map_or(0, |u| u.stride);
                        if stride < 4 || !stride.is_multiple_of(4) {
                            return Err("a structured buffer of unknown stride");
                        }
                        args.push(self.handle(site, src, false, (12 | u, stride))?);
                        args.extend([index, off]);
                    }
                    None => {
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([off, iu]);
                    }
                }
                args.extend(&vals);
                args.resize(3 + 4, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            if index.is_some() {
                return Err("a typed-format load by index");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            for (k, x) in self.format_load(h, off, f, count)?.into_iter().enumerate() {
                self.write(inst, Reg::V(reg + k as u16), x, guard);
            }
            return Ok(());
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let index = index.unwrap_or(self.s.m.i32(0));
            if halves {
                let h = self.handle(site, src, false, (10 | u, 0x405))?;
                let i32t = self.s.t.i32;
                let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                self.s.op(
                    c,
                    "bufferLoad.i32",
                    Attr::ReadOnly,
                    ret,
                    68,
                    &[h, index, iu],
                )
            } else {
                let h = self.handle(site, src, false, (10 | u, 0x409))?;
                self.s.op(
                    c,
                    "bufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    68,
                    &[h, index, iu],
                )
            }
        } else {
            let mask = self.s.m.i8((1u8 << count) - 1);
            let align = self.s.m.i32(4);
            match index {
                // A raw buffer (stride 1) read by index: the index is the byte.
                Some(index) if used.is_some_and(|u| u.stride == 1) => {
                    let byte = self.s.m.bin(c, Bin::Add, index, off);
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, byte, iu, mask, align],
                    )
                }
                Some(index) => {
                    let stride = used.map_or(0, |u| u.stride);
                    if stride < 4 || !stride.is_multiple_of(4) {
                        return Err("a structured buffer of unknown stride");
                    }
                    let h = self.handle(site, src, false, (12 | u, stride))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, index, off, mask, align],
                    )
                }
                None => {
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, off, iu, mask, align],
                    )
                }
            }
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        if d16 {
            if self.native_16bit && !f16_nearest_on() && !halves {
                let half = self.s.m.half();
                let i32t = self.s.t.i32;
                let k16 = self.s.m.i32(16);
                for k in 0..count.div_ceil(2) {
                    let want = inst
                        .write(Reg::V(reg + k as u16))
                        .is_some_and(|w| self.uses_16bit.contains(&w));
                    if want {
                        let f0 = self.s.m.extract(c, r, 2 * k);
                        let lo = self.s.m.cast(c, Cast::FpTrunc, f0, half);
                        let hi = if 2 * k + 1 < count {
                            let f1 = self.s.m.extract(c, r, 2 * k + 1);
                            self.s.m.cast(c, Cast::FpTrunc, f1, half)
                        } else {
                            self.s.m.f16(0)
                        };
                        self.write_packed_16(inst, reg + k as u16, lo, hi, true, guard);
                    } else {
                        let f0 = self.s.m.extract(c, r, 2 * k);
                        let lo = self
                            .s
                            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f0]);
                        let x = if 2 * k + 1 < count {
                            let f1 = self.s.m.extract(c, r, 2 * k + 1);
                            let hi = self
                                .s
                                .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f1]);
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, lo, hi)
                        } else {
                            lo
                        };
                        self.write(inst, Reg::V(reg + k as u16), x, guard);
                    }
                }
                return Ok(());
            }
            // Two f16 channels per VGPR (an odd last high half 0); through
            // a view of a table (`halves`), the 16 bits of each as they are.
            let k16 = self.s.m.i32(16);
            let i32t = self.s.t.i32;
            for k in 0..count.div_ceil(2) {
                let mut x = None;
                for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                    let f = self.s.m.extract(c, r, ch);
                    let h = if halves {
                        let low = self.s.m.i32(0xffff);
                        self.s.m.bin(c, Bin::And, f, low)
                    } else {
                        self.s
                            .op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[f])
                    };
                    x = Some(match x {
                        Some(hi) => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, h, hi)
                        }
                        None => h,
                    });
                }
                self.write(inst, Reg::V(reg + k as u16), x.expect("a channel"), guard);
            }
            return Ok(());
        }
        for k in 0..count {
            let x = self.s.m.extract(c, r, k);
            // (Integers already where the load moved halves.)
            let x = if halves { x } else { self.as_int(x) };
            self.write(inst, Reg::V(reg + k as u16), x, guard);
        }
        Ok(())
    }

    fn export(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let e = *self
            .exports
            .get(&(b, i))
            .ok_or("an export I/O raising did not see")?;
        if e.compressed {
            return Err("a compressed export");
        }
        let guard = self.guard(b, i)?;
        let mesh = self.s.mesh.is_some();
        let c = self.cur;
        if let Some(g) = guard
            && !mesh
        {
            if !(e.done && self.s.pixel) {
                return Err("a conditional export");
            }
            let t = self.s.m.bool(true);
            let kill = self.s.m.bin(c, Bin::Xor, g, t);
            self.s
                .op(c, "discard", Attr::NoUnwind, self.s.t.void, 82, &[kill]);
        }
        if mesh && e.target == Target::Primitive {
            return self.emit_indices(e, guard);
        }
        let param_row = |usage: Usage, row: u8| match usage {
            // The 2020 compiler leaves a mesh program's first entry zeroed
            // (usage "position"): its row is the one no other entry names.
            Usage::Other(0) if mesh => self.unnamed_row(),
            _ => Some(row),
        };
        // (output element, channel) per exported channel; per-primitive
        // outputs are elements of `prims`.
        let mut stores = Vec::new();
        let primitive = matches!(e.target, Target::PrimitiveParam { .. });
        let outputs = if primitive {
            &self.s.prims
        } else {
            &self.s.outputs
        };
        let by_kind = |kind: u8| outputs.iter().position(|o| o.kind == kind);
        // 16-bit vertex outputs: the halves each dword carries, as (output
        // element, channel, high half) per channel.
        let halves = match e.target {
            Target::Param { usage, row } => {
                param_row(usage, row).and_then(|r| self.half_outputs.get(&r).map(|&h| (r, h)))
            }
            _ => None,
        };
        if let Some((row, (pack2, _))) = halves {
            let packs: Vec<(u8, Option<u8>)> = self
                .half_outputs
                .iter()
                .filter(|(_, h)| h.0)
                .map(|(&r, h)| (r, h.1))
                .collect();
            for ch in 0..4u8 {
                let Some(value) = e.values[usize::from(ch)] else {
                    continue;
                };
                for high in [false, true] {
                    let h = 2 * ch + u8::from(high);
                    let src = if pack2 {
                        packed_half(outputs, &packs, row, h)
                    } else {
                        (!high).then_some((row, ch))
                    };
                    let found = src.and_then(|(r, c)| {
                        outputs.iter().position(|o| {
                            o.row == Some(u32::from(r)) && c >= o.col && c < o.col + o.cols
                        })
                    });
                    if let Some(id) = found {
                        let col = src.expect("found").1 - outputs[id].col;
                        stores.push((id, col, value, Some(high)));
                    }
                }
            }
        }
        for ch in 0..4u8 {
            let Some(value) = e.values[usize::from(ch)] else {
                continue;
            };
            if halves.is_some() {
                break;
            }
            let found = match e.target {
                Target::Color(n) => outputs
                    .iter()
                    .position(|o| o.kind == 16 && o.row == Some(u32::from(n)))
                    .map(|id| (id, ch)),
                Target::Position(0) => by_kind(3).map(|id| (id, ch)),
                Target::Depth => match ch {
                    0 => by_kind(17)
                        .or(by_kind(18))
                        .or(by_kind(19))
                        .map(|id| (id, 0)),
                    1 => by_kind(20).map(|id| (id, 0)),
                    2 => by_kind(14).map(|id| (id, 0)),
                    _ => None,
                },
                Target::Param { usage, row } | Target::PrimitiveParam { usage, row } => {
                    let row = param_row(usage, row);
                    outputs
                        .iter()
                        .position(|o| {
                            row.is_some_and(|r| o.row == Some(u32::from(r)))
                                && ch >= o.col
                                && ch < o.col + o.cols
                        })
                        .map(|id| (id, ch - outputs[id].col))
                }
                Target::Null | Target::Unread => None,
                Target::Position(n @ 1..=2) => {
                    // shortcut: without the misc vector (point size, render
                    // target or viewport index) pos1 and pos2 carry the clip
                    // then cull distances, in semantic order.
                    if outputs.iter().any(|o| matches!(o.kind, 4 | 5)) {
                        return Err("render-target or viewport index exports");
                    }
                    let mut dists: Vec<usize> = (0..outputs.len())
                        .filter(|&i| matches!(outputs[i].kind, 6 | 7))
                        .collect();
                    dists.sort_by_key(|&i| (outputs[i].kind, outputs[i].index));
                    let flat: Vec<(usize, u8)> = dists
                        .iter()
                        .flat_map(|&i| (0..outputs[i].cols).map(move |c| (i, c)))
                        .collect();
                    // Channels past the distances the signature declares are
                    // ones the clipper does not enable (`PA_CL_VS_OUT_CNTL`).
                    let k = usize::from(n - 1) * 4 + usize::from(ch);
                    flat.get(k).copied()
                }
                Target::Position(_) => return Err("clip, cull or point-size exports"),
                Target::Primitive => return Err("a primitive export"),
            };
            if let Some((id, col)) = found {
                stores.push((id, col, value, None));
            }
        }
        fn elements<'l>(l: &'l mut Lower, primitive: bool) -> &'l mut Vec<SigElement> {
            if primitive {
                &mut l.s.prims
            } else {
                &mut l.s.outputs
            }
        }
        if stores
            .iter()
            .any(|s| s.3.is_none() && elements(self, primitive)[s.0].half)
        {
            return Err("a 16-bit output the stage data does not mark");
        }
        // A mesh lane writes its own vertex or primitive, where it exports.
        let at = if mesh {
            let flat = self.mesh_thread();
            let limit = if let Some(m) = self.s.mesh {
                if primitive {
                    m.max_primitives
                } else {
                    m.max_vertices
                }
            } else {
                0
            };
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            let mesh_guard = if limit > 0 && threads > limit {
                let lim = self.s.m.i32(limit);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, lim);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            };
            self.begin_guarded(mesh_guard)
        } else {
            None
        };
        let (name, opcode) = match (mesh, primitive) {
            (false, _) => ("storeOutput", 5),
            (true, false) => ("storeVertexOutput", 171),
            (true, true) => ("storePrimitiveOutput", 172),
        };
        for (id, col, value, half) in stores {
            // (an output a linked pixel program does not read: neither stored nor declared)
            if !primitive && self.drop_out.get(id).copied().unwrap_or(false) {
                continue;
            }
            let mut x = self.i32_of(value)?;
            if let Some(high) = half {
                // An f16 half, declared a 32-bit float on the host.
                let c = self.cur;
                if high {
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let f32t = self.s.t.f32;
                let f = self
                    .s
                    .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                x = self.as_int(f);
            }
            let pixel = self.s.pixel;
            let el = &mut elements(self, primitive)[id];
            el.usage |= 1 << col;
            // A pixel program's float colour target (`VICTORY_NAN_GUARD`).
            let target = !mesh && pixel && el.kind == 16 && el.comp == 9;
            let (suffix, x) = match el.comp {
                9 if half.is_some() => (".f32", self.as_float(x)),
                9 => {
                    let f = match self.floats.get(&value) {
                        Some(&f) => f,
                        None => self.as_float(x),
                    };
                    (".f32", f)
                }
                _ => (".i32", x),
            };
            let x = if target { self.nan_guard(x) } else { x };
            let sig = if primitive { id as u32 } else { self.sig_id(false, id) };
            let mut args = vec![
                self.s.m.i32(sig),
                self.s.m.i32(0),
                self.s.m.i8(col),
                x,
            ];
            if mesh {
                args.push(self.mesh_thread());
            }
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                &format!("{name}{suffix}"),
                Attr::NoUnwind,
                void,
                opcode,
                &args,
            );
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// Mesh: `exp prim` as the lane's primitive. Bit 31 culls it (all
    /// indices 0: no area).
    fn emit_indices(&mut self, e: &Export, guard: Option<V>) -> Result<(), Why> {
        let v = e.values[0].ok_or("a primitive export without its indices")?;
        let x = self.i32_of(v)?;
        let flat = self.mesh_thread();
        let guard = if let Some(mesh) = self.s.mesh {
            let threads = self.s.threads.map(|t| t[0]).unwrap_or(u32::MAX);
            if threads > mesh.max_primitives {
                let p = self.s.m.i32(mesh.max_primitives);
                let in_bounds = self.s.m.cmp(self.cur, pred::IULT, flat, p);
                match guard {
                    Some(g) => Some(self.s.m.bin(self.cur, Bin::And, g, in_bounds)),
                    None => Some(in_bounds),
                }
            } else {
                guard
            }
        } else {
            guard
        };
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let z = self.s.m.i32(0);
        let mut culled = self.s.m.cmp(c, pred::SLT, x, z);
        // A primitive that names a vertex past the declared count, or one
        // no lane writes (lane n writes vertex n alone), is culled too: the
        // host would read a vertex nothing set, at any position.
        let written = self.s.mesh.map(|m| {
            m.max_vertices
                .min(self.s.threads.map_or(u32::MAX, |t| t[0]))
        });
        let mut indices = [z; 3];
        for (k, slot) in indices.iter_mut().enumerate() {
            // GFX10 `exp prim` packs three 9-bit vertex indices at bits 0..9, 10..19, 20..29;
            // bits 9, 19 and 29 are edge flags and must not be treated as vertex index bits.
            let (shift, mask) = (self.s.m.i32(10 * k as u32), self.s.m.i32(0x1FF));
            let i = self.s.m.bin(c, Bin::LShr, x, shift);
            let i = self.s.m.bin(c, Bin::And, i, mask);
            if let Some(n) = written {
                let n = self.s.m.i32(n);
                let past = self.s.m.cmp(c, pred::IUGE, i, n);
                culled = self.s.m.bin(c, Bin::Or, culled, past);
            }
            *slot = i;
        }
        let mut args = vec![flat];
        for i in indices {
            args.push(self.s.m.select(c, culled, z, i));
        }
        let void = self.s.t.void;
        self.s
            .op(c, "emitIndices", Attr::NoUnwind, void, 169, &args);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The per-vertex arbitrary row no mesh output entry names but one
    /// (the 2020 compiler's zeroed entry).
    fn unnamed_row(&self) -> Option<u8> {
        let StageIo::Ms(ms) = &self.x.native.io else {
            return None;
        };
        let named = |r: u32| {
            ms.outputs
                .iter()
                .any(|o| o.param & 0x80 == 0 && o.usage != Usage::Other(0) && u32::from(o.row) == r)
        };
        let free: std::collections::BTreeSet<u32> = self
            .s
            .outputs
            .iter()
            .filter(|o| o.kind == 0)
            .filter_map(|o| o.row)
            .filter(|&r| !named(r))
            .collect();
        match free.into_iter().collect::<Vec<_>>()[..] {
            [r] => u8::try_from(r).ok(),
            _ => None,
        }
    }

    fn exit(&mut self, b: usize) -> Result<(), Stop> {
        let offset = self.x.p.blocks[b]
            .insts
            .last()
            .map_or(self.x.p.blocks[b].offset, |i| i.machine.offset);
        let term = match self.x.st.exits[b] {
            // The loop's limit is kept at one of its exits (`VICTORY_LIMIT_EXITS`).
            LaneExit::Jump(t) if self.counted_only.contains(&t) && self.rpo[t] <= self.rpo[b] => {
                self.count_up(t);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Jump(t) if self.counters.contains_key(&t) && self.rpo[t] <= self.rpo[b] => {
                let ok = self.count_iteration(t, pred::IULT);
                let abort = self.abort_block();
                Term::CondBr(ok, self.block[t].expect("reachable"), abort)
            }
            LaneExit::Jump(t) => {
                self.enter_loop(b, t, self.cur);
                Term::Br(self.block[t].expect("reachable"))
            }
            LaneExit::Branch {
                when,
                taken,
                not_taken,
            } => {
                // A negated condition branches the other way round.
                let (cond, taken, not_taken) = match self.x.st.bools.node(when) {
                    _ if self.x.st.wide.contains(&b) => {
                        let c = self.wave_wide(b, when).map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                    // (the paired form: a branch the wave does not take together must be one
                    // that both lanes of every thread take the same way)
                    _ if self.twin.is_some()
                        && !self.x.st.bools.support(when).iter().all(
                            |a| matches!(a, Atom::Uniform(v) if !self.lane_scalars.contains(v)),
                        ) =>
                    {
                        const APART: Why = "a branch the two lanes of a thread may not take together";
                        return Err(unsupported(offset, APART));
                    }
                    Some((atom, Bool::TRUE, Bool::FALSE)) => {
                        let a = self
                            .atom(atom, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (a, not_taken, taken)
                    }
                    _ => {
                        let c = self
                            .boolean(when, self.cur)
                            .map_err(|w| unsupported(offset, w))?;
                        (c, taken, not_taken)
                    }
                };
                // A back edge is taken only below the iteration limit.
                let back =
                    |l: &Self, to: usize| l.counters.contains_key(&to) && l.rpo[to] <= l.rpo[b];
                // (No `xor` of a compare: a loop exit testing one hung the
                // AMD driver.)
                let cond = if back(self, taken) {
                    let ok = self.count_iteration(taken, pred::IULT);
                    self.s.m.bin(self.cur, Bin::And, cond, ok)
                } else if back(self, not_taken) {
                    let stop = self.count_iteration(not_taken, pred::IUGE);
                    self.s.m.bin(self.cur, Bin::Or, cond, stop)
                } else if let Some(c) = self.forced_exit(b, cond, taken) {
                    // A loop's limit at its exit: past it the lane leaves here.
                    c
                } else {
                    cond
                };
                // Critical edges get a block of their own, so loops have
                // dedicated exits and preheaders as DXC emits them.
                let (t, f) = (self.edge(b, taken), self.edge(b, not_taken));
                for (to, via) in [(taken, t), (not_taken, f)] {
                    if !back(self, to) {
                        // From an edge block, or from here.
                        let from = if Some(via) == self.block[to] {
                            self.cur
                        } else {
                            via
                        };
                        self.enter_loop(b, to, from);
                    }
                }
                Term::CondBr(cond, t, f)
            }
            LaneExit::End => {
                if self.s.pixel && !self.exported[b] && !self.has_done_export(b) {
                    // A lane leaving without its final export was killed.
                    let t = self.s.m.bool(true);
                    self.s
                        .op(self.cur, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
                }
                Term::Ret
            }
            LaneExit::Indirect => return Err(unsupported(offset, "an indirect jump")),
        };
        let _ = Exit::End;
        self.s.m.terminate(self.cur, term);
        Ok(())
    }

    /// A forward edge into loop header `to` (from DXIL block `via`) starts
    /// its count at 0.
    fn enter_loop(&mut self, _from: usize, to: usize, via: usize) {
        if let Some((_, incoming)) = self.counters.get_mut(&to) {
            let z = self.s.m.i32(0);
            incoming.push((z, via));
        }
    }

    fn stage_loop_limit(&self) -> u32 {
        match super::loop_limit() {
            LOOP_LIMIT if self.s.pixel => 1 << 7,
            LOOP_LIMIT if self.s.mesh.is_some() || self.s.threads.is_none() => 1 << 8,
            LOOP_LIMIT if self.traces => TRACE_LOOP_LIMIT,
            LOOP_LIMIT => 1 << 12,
            named => named,
        }
    }

    /// A back edge to header `to` (a back edge keeps its block, no
    /// critical-edge block): the count goes up; the result compares it with
    /// [`LOOP_LIMIT`] by `p` (below: go on; at or above: stop).
    fn count_iteration(&mut self, to: usize, p: u8) -> V {
        let c = self.cur;
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        self.s.m.tag(phi, Tag::Counter);
        self.s.m.tag(next, Tag::Counter);
        // Per stage unless the switch names one: a loop that never meets its
        // exit (a count read from a buffer the host has not got yet, say)
        // runs to the limit in every lane. A million iterations a pixel
        // hung the GPU for seconds a draw until Windows reset it
        // (PS_Textured_Eight, 2026-11-24, run 12).
        // shortcut: a pixel loop past 128 iterations, a vertex or mesh loop
        // past 256 or a compute loop past 4,096 is cut short. (They were
        // 1,024, 4,096 and 65,536: the opening cutscene then lost the card
        // 14-25 frames in, in a minimap or shadow mesh draw; with every
        // loop cut at 64 it ran 90 frames. Raise them again once shaders
        // stop reading data that is not there yet.)
        let limit = self.s.m.i32(self.stage_loop_limit());
        self.counters
            .get_mut(&to)
            .expect("header")
            .1
            .push((next, c));
        let over = self.s.m.cmp(c, p, next, limit);
        self.s.m.tag(over, Tag::Counter);
        over
    }

    /// The block a lane stopped by [`LOOP_LIMIT`] leaves through.
    fn abort_block(&mut self) -> usize {
        if let Some(a) = self.abort {
            return a;
        }
        let a = self.s.m.new_block();
        if self.s.pixel {
            let t = self.s.m.bool(true);
            self.s
                .op(a, "discard", Attr::NoUnwind, self.s.t.void, 82, &[t]);
        }
        self.s.m.terminate(a, Term::Ret);
        self.abort = Some(a);
        a
    }

    /// The DXIL block a branch from IR block `from` to `to` goes to.
    fn edge(&mut self, from: usize, to: usize) -> usize {
        let target = self.block[to].expect("reachable");
        let preds = self.x.p.blocks[to]
            .preds
            .iter()
            .filter(|&&q| self.block[q].is_some())
            .count();
        // Back edges stay as they are: the exiting block is the latch.
        if preds < 2 || self.rpo[to] <= self.rpo[from] {
            return target;
        }
        let e = self.s.m.new_block();
        self.s.m.terminate(e, Term::Br(target));
        self.edges.insert((from, to), e);
        e
    }

    fn fill_phis(&mut self) -> Result<(), Stop> {
        let p = self.x.p;
        // Lane-mask joins first (what an edge brings may ask for more joins,
        // of masks and of numbers): each edge's mask as the structure
        // tracked it, a constant or a scalar-built one included.
        let st = self.x.st;
        while let Some((v, b, i)) = self.pending_masks.pop() {
            let phi = &p.blocks[b].phis[i];
            let offset = p.blocks[b].offset;
            let args = st
                .phi_masks
                .get(&phi.value)
                .ok_or_else(|| unsupported(offset, "a lane-mask join of an untracked mask"))?;
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let x = self.boolean(args[n], qb).map_err(|w| unsupported(offset, w))?;
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        // A join that only another join reads is read wherever that one is. Left
        // unmarked, a value without a DXIL form coming into it became zero without a
        // word (the looked-up tint of the material resolve programs, whose size
        // computation had no value, was zero in every lane that way).
        // shortcut: only with `VICTORY_STRICT_JOINS` set (the offline pack
        // listing sets it to count them): 40 programs that translate today
        // stop by name with it (vehicle paint pixel shaders at "the first
        // half of an interpolation", foliage mesh shaders); until those are
        // lowered they keep drawing with that zero.
        static STRICT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let strict = *STRICT.get_or_init(|| std::env::var_os("VICTORY_STRICT_JOINS").is_some());
        let mut work: Vec<Value> = if strict {
            self.read_phis.iter().copied().collect()
        } else {
            Vec::new()
        };
        while let Some(v) = work.pop() {
            let Some(&(b, i)) = self.phi_at.get(&v) else {
                continue;
            };
            for &a in &p.blocks[b].phis[i].args {
                if self.phi_at.contains_key(&a) && self.read_phis.insert(a) {
                    work.push(a);
                }
            }
        }
        for (v, b, i) in std::mem::take(&mut self.data_phis) {
            let phi = &p.blocks[b].phis[i];
            let bit = phi.reg == Reg::Scc;
            // A join of numbers with dead registers (`dead`): the paths that bring those
            // never read the result, so they bring zero. Not for a join that is itself a
            // lane mask (a ballot gives that one as data).
            let st = self.x.st;
            let numbers = !bit
                && !st.masks.contains_key(&phi.value)
                && !st.highs.contains_key(&phi.value)
                && phi
                    .args
                    .iter()
                    .any(|a| matches!(self.vals.get(a), Some(Val::I32(_))));
            let mut incoming = Vec::new();
            for (n, &q) in p.blocks[b].preds.iter().enumerate() {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let arg = phi.args[n];
                if self.read_phis.contains(&phi.value) && !self.vals.contains_key(&arg) {
                    let _ = self.lazy_barycentric(arg);
                    // A root parameter nothing read before the join (user
                    // data is loaded on first use, in the entry block).
                    if !self.vals.contains_key(&arg)
                        && let Some(&(param, dword)) = self.params.get(&arg)
                    {
                        let val = self.user(param, dword);
                        self.vals.insert(arg, val);
                    }
                }
                let x = match (self.vals.get(&arg).copied(), bit) {
                    (Some(Val::I32(x)), false) | (Some(Val::Bit(x)), true) => x,
                    (Some(Val::Missing(_)) | None, false)
                        if numbers && self.dead(arg, &mut Vec::new()) =>
                    {
                        self.s.m.i32(0)
                    }
                    // A lane mask joined with numbers (a traversal that keeps its lanes' masks on
                    // a stack with its node numbers): the mask comes as the number it is, the
                    // ballot of its lanes where it is written.
                    (Some(Val::Missing(_)) | None, false)
                        if self.read_phis.contains(&phi.value)
                            && self.mask_data == MaskData::Console
                            && (st.masks.contains_key(&arg) || st.highs.contains_key(&arg)) =>
                    {
                        match self.mask_dword(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    // SCC of a mask operation ("some lane is left") joined with a scalar test:
                    // the compiler branches around code that sets SCC and tests SCC after it,
                    // the skip bringing "no lane" along. As data it is "some lane of the wave
                    // has the bit" - right only if the wave took that skip together, as the
                    // console does: a lane that skipped alone would bring "some lane" where the
                    // console has the skipped code's SCC. So the branch must be one the wave
                    // takes together; else its region is named for `emit`'s retry to widen it.
                    (Some(Val::Missing(_)) | None, true)
                        if self.read_phis.contains(&phi.value)
                            && self.mask_data == MaskData::Console
                            && st.scc_some.contains_key(&arg) =>
                    {
                        let per_lane = !st.wide.contains(&q)
                            && matches!(st.exits[q], LaneExit::Branch { when, .. }
                                if !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_))));
                        if per_lane {
                            for &other in p.blocks[b].preds.iter().filter(|&&o| o != q) {
                                need(other);
                            }
                            return Err(Stop::Retry(phi.value, LANE_MASK));
                        }
                        match self.scc_some(arg) {
                            Ok(x) => x,
                            Err(why) => return Err(Stop::Retry(phi.value, why)),
                        }
                    }
                    (Some(Val::Bit(_)), false) if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, "an SCC joined with SGPR values"));
                    }
                    (Some(Val::Missing(why)), _) if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, why));
                    }
                    _ if self.read_phis.contains(&phi.value) => {
                        return Err(Stop::Retry(phi.value, "a join of mismatched values"));
                    }
                    _ if bit => self.s.m.bool(false),
                    _ => self.s.m.i32(0),
                };
                incoming.push((x, qb));
            }
            self.s.m.set_phi(v, incoming);
        }
        for (b, phi) in std::mem::take(&mut self.exchange_parity_phi)
            .into_iter()
            .enumerate()
        {
            let Some(phi) = phi else { continue };
            let mut incoming = Vec::new();
            for &q in &p.blocks[b].preds {
                let Some(qb) = self.tail[q] else { continue };
                let qb = self.edges.get(&(q, b)).copied().unwrap_or(qb);
                let val = self.exchange_parity_out[q].expect("exchange parity");
                incoming.push((val, qb));
            }
            self.s.m.set_phi(phi, incoming);
        }
        for (phi, incoming) in std::mem::take(&mut self.counters).into_values() {
            self.s.m.set_phi(phi, incoming);
        }
        Ok(())
    }
}

/// The DXIL interpolation mode of a kind of barycentrics (none for the
/// pull model).
fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;

    #[test]
    fn packed_pixel_inputs_find_their_second_row() {
        use super::super::container::SigElement;
        use super::half_input_partners;
        use crate::native::{PsInput, Usage};
        let entry = |row, row2, pack2| PsInput {
            usage: Usage::Generic,
            row,
            mask: 0xF,
            attr: row,
            flat: false,
            fp16: true,
            pack2,
            row2,
        };
        let element = |row| SigElement {
            name: "TEXCOORD".into(),
            index: row,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0,
            half: true,
        };
        // Rows 0 and 3 pack and leave their second row out; 5 names its
        // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
        let io = StageIo::Ps {
            inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        };
        let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
        let p = half_input_partners(&io, &sig);
        assert_eq!(p.get(&0), Some(&1));
        assert_eq!(p.get(&3), Some(&4));
        assert_eq!(p.get(&5), None);
    }

    /// The packed pedestrian layouts of the title: an element
    /// behind another one in its register follows in the first parameter
    /// with a dword left, and is not a half of its register's row.
    #[test]
    fn packed_elements_behind_another_take_the_first_free_dword() {
        use super::super::container::SigElement;
        use super::packed_half;
        let element = |index, row, col, cols| SigElement {
            name: "TEXCOORD".into(),
            index,
            kind: 0,
            comp: 9,
            interp: 2,
            row: Some(row),
            col,
            cols,
            usage: 0,
            half: true,
        };
        // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
        // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
        // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
        let sig = vec![
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
            element(6, 4, 3, 1),
            element(3, 5, 0, 4),
            element(5, 6, 0, 4),
            element(7, 7, 0, 2),
            element(9, 9, 0, 3),
            element(11, 10, 0, 3),
            element(15, 12, 0, 4),
        ];
        let packs = [
            (2, Some(3)),
            (4, Some(5)),
            (6, Some(7)),
            (9, Some(10)),
            (12, None),
        ];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
        assert_eq!(at(4, 2), Some((4, 2)));
        assert_eq!(at(4, 3), None);
        assert_eq!(at(4, 4), Some((5, 0)));
        assert_eq!(at(4, 7), Some((5, 3)));
        // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
        assert_eq!(at(6, 3), Some((6, 3)));
        assert_eq!(at(6, 5), Some((7, 1)));
        assert_eq!(at(6, 6), Some((4, 3)));
        assert_eq!(at(6, 7), None);
        // Parameters without such an element are as before.
        assert_eq!(at(9, 3), None);
        assert_eq!(at(9, 4), Some((10, 0)));
        assert_eq!(at(12, 3), Some((12, 3)));
        assert_eq!(at(12, 4), None);
        // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
        // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
        // TEXCOORD7.
        let sig = vec![
            element(0, 1, 0, 2),
            element(7, 1, 2, 2),
            element(1, 2, 0, 4),
            element(2, 3, 0, 4),
            element(4, 4, 0, 3),
        ];
        let packs = [(3, Some(4)), (1, Some(2))];
        let at = |a, h| packed_half(&sig, &packs, a, h);
        assert_eq!(at(1, 1), Some((1, 1)));
        assert_eq!(at(1, 2), Some((2, 0)));
        assert_eq!(at(1, 5), Some((2, 3)));
        assert_eq!(at(1, 6), Some((1, 2)));
        assert_eq!(at(1, 7), Some((1, 3)));
        assert_eq!(at(3, 6), Some((4, 2)));
        assert_eq!(at(3, 7), None);
        // A row no element holds gives nothing, as before.
        assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
    }

    /// Whether a synthetic compute program translates with these input registers.
    fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        })
        .map(|_| ())
    }

    /// Lowers a compute program with the root parameters `layout` (in user
    /// SGPRs from s0 on) and the used resources `used`.
    fn lower_with(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
    ) -> Result<Lowered, crate::ShaderError> {
        lower_wave(words, layout, used, false)
    }

    /// [`lower_with`] in wave64 if `wave64`.
    fn lower_wave(
        words: &[u32],
        layout: Vec<RootParam>,
        used: Vec<UsedResource>,
        wave64: bool,
    ) -> Result<Lowered, crate::ShaderError> {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo {
                // The layout's user SGPRs (at least two), 512 bytes of LDS.
                rsrc2: 1 << 15 | sgprs.max(2) << 1,
                threads: [1, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, wave64, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        })
    }

    /// Root parameter `slot` in user SGPRs from `user_data` on.
    fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
        RootParam {
            root,
            table_offset_dwords: 0,
            sgprs: if root == RootType::Descriptor { 2 } else { 1 },
            base_register: 0,
            user_data,
            slot,
        }
    }

    #[test]
    fn buffer_cache_invalidations_lower_as_no_ops() {
        // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
        // host to invalidate its cached view of a buffer.
        assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
        assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
    }

    #[test]
    fn a_scalar_carry_chain_reaches_the_select() {
        // The high dword of a 64-bit add or subtract, then a select on the
        // carry (borrow) the high half leaves in SCC, and a branch on it
        // (only code with an effect needs its operands).
        let add = [
            0xBE80_03C1, // s_mov_b32 s0, -1
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8000_8100, // s_add_u32 s0, s0, 1
            0x8201_8001, // s_addc_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];
        let sub = [
            0xBE80_0380, // s_mov_b32 s0, 0
            0xBE81_0380, // s_mov_b32 s1, 0
            0x8080_8100, // s_sub_u32 s0, s0, 1
            0x8281_8001, // s_subb_u32 s1, s1, 0
            0x8502_0001, // s_cselect_b32 s2, s1, s0
            0xBF07_8002, // s_cmp_lg_u32 s2, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];

        for words in [add, sub] {
            lowers(&words, 0).unwrap();
        }
    }

    fn perm_features(selector: u32) -> u64 {
        // Synthetic compute shader:
        // v0 is the thread ID and can supply a dynamic selector.
        // Store the result in LDS to keep the permutation live.
        let words = [
            0x7E02_02FFu32,
            0x817F_34AB,
            0x7E04_02FF,
            0xFE01_56CD,
            0xD744_0003,
            257 | (258 << 9) | (selector << 18),
            0x3408_0082,
            0xD834_0000,
            0x0000_0304,
            S_ENDPGM,
        ];

        let code: Vec<u8> = words.iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };

        let p = ir::build(&native.code, false, 256).unwrap();

        assert!(p.blocks.iter()
            .flat_map(|b| &b.insts)
            .any(|i| i.name() == "v_perm_b32"));

        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

        let io = io::raise(&p, &native).unwrap();

        let emitted = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        }).unwrap();

        let container =
            crate::Container::parse(&emitted.dxil).unwrap();

        let features =
            container.part(crate::FourCC::SFI0).unwrap();

        u64::from_le_bytes(features.data.try_into().unwrap())
    }

    #[test]
    fn perm_constant_selector_needs_no_int64() {
        assert_eq!(perm_features(128) & 0x8000, 0);
    }

    #[test]
    fn perm_dynamic_selector_needs_no_int64() {
        assert_eq!(
            perm_features(256) & 0x8000,
            0,
            "dynamic v_perm_b32 must not require INT64"
        );
    }

    #[test]
    fn a_descriptor_selected_by_scc_picks_its_heap_index() {
        // Two buffer descriptors loaded from the table at s0, one picked by
        // a root constant (s1) with s_cselect_b64 per half, and loaded
        // through by index and stored to LDS so the load is needed.
        let words = [
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
            0xF408_0302,
            0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
            0xBF06_8001, // s_cmp_eq_u32 s1, 0
            0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
            0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
            0xE030_2000,
            0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
            0xD834_0000,
            0x0000_0100, // ds_write_b32 v0, v1
            S_ENDPGM,
        ];
        let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
        // Both are structured buffers of dwords in the table's range.
        let used = || {
            vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }]
        };
        lower_with(&words, layout(), used()).unwrap();
    }

    /// Tables of 2D textures at s0 and samplers at s1.
    fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let range = |kind, user_data, slot| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
            user_data,
            slot,
        };
        (
            vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
            vec![
                range(ResourceType::Srv, 0, 0),
                range(ResourceType::Sampler, 1, 1),
            ],
        )
    }

    #[test]
    fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
        use crate::resource::tests::{
            WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
        };
        for (words, wave64) in [
            (WATERFALL_FETCHED_WAVE32, false),
            (WATERFALL_FETCHED_WAVE64, true),
            (WATERFALL_PICKED_WAVE32, false),
        ] {
            let (layout, used) = texture_tables();
            let l = lower_wave(words, layout, used, wave64).unwrap();
            // The loop's reads of the first lane became each lane's own
            // dwords: no wave operation is left.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    /// The console's waterfall over a first-lane table offset run once
    /// (`VICTORY_SPLIT_WATERFALL=1`): without its back edge (`ir::without_retries`), with the
    /// proof of the program as built carried over (`resource::carry_waterfall`), the access
    /// still takes each lane's own heap index and no wave operation is left; without the
    /// proof the read is the first lane's, one entry for every lane.
    #[test]
    fn the_console_waterfall_run_once_keeps_each_lanes_own_entry() {
        use crate::resource::tests::{WATERFALL_INDEXED_WAVE32, waterfall_loop};
        let (layout, used) = texture_and_uav_tables();
        let looped = lower_wave(WATERFALL_INDEXED_WAVE32, layout.clone(), used.clone(), false).unwrap();
        let code: Vec<u8> = WATERFALL_INDEXED_WAVE32.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout,
            used,
            io: StageIo::Cs(ComputeIo { rsrc2: 1 << 15 | 2 << 1, threads: [1, 1, 1] }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let proof = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap().waterfall;
        let q = ir::without_retries(&p, &[waterfall_loop(&p)]).unwrap();
        let st = structure::structure(&q).unwrap();
        let io = io::raise(&q, &native).unwrap();
        for carried in [true, false] {
            let mut res = resource::track(&q, &native.layout, native.stage, Some(&st)).unwrap();
            if carried {
                resource::carry_waterfall(&p, &proof, &q, &mut res.waterfall);
            }
            let l = lower(&Parts {
                native: &native,
                p: &q,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap();
            if carried {
                assert_eq!(l.nonuniform_handles, 1);
                assert!(!l.wave_ops);
                // (no loop, no iteration counter)
                assert!(l.dxil.len() < looped.dxil.len());
            } else {
                assert_eq!(l.nonuniform_handles, 0);
                assert!(l.wave_ops);
            }
        }
    }

    /// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
    pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
        let (layout, mut used) = texture_tables();
        used.push(UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 16,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        });
        (layout, used)
    }

    #[test]
    fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
        use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
        for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
            let (layout, used) = texture_and_uav_tables();
            let l = lower_wave(words, layout, used, false).unwrap();
            // One image handle, from the join's per-lane heap index.
            assert_eq!(l.nonuniform_handles, 1);
            assert!(!l.wave_ops);
        }
    }

    #[test]
    fn scalar_bit_tests_lower() {
        // Each tests one bit of a constant into SCC and branches on it (only
        // code with an effect needs its operands).
        let tail = [
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE84_0380, // s_mov_b32 s4, 0
            S_ENDPGM,
        ];
        let bit_tests: [&[u32]; 4] = [
            &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
            &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
            ],
            &[
                0xBE80_0387, // s_mov_b32 s0, 7
                0xBE81_0380, // s_mov_b32 s1, 0
                0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
            ],
        ];
        for head in bit_tests {
            let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
            lowers(&words, 0).unwrap();
        }
    }

    #[test]
    #[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
    fn a_missing_value_stays_missing_through_two_live_joins() {
        let mut words = [
            0xF490_0180,
            0,           // s_memtime s[6:7]
            0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
            0xBF85_0001, // skip the first overwrite
            0xBE86_0380, // s_mov_b32 s6, 0
            0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
            0xBF85_0001, // skip the second overwrite
            0xBE86_0381, // s_mov_b32 s6, 1
            0xBF07_8006, // s_cmp_lg_u32 s6, 0
            0xBF85_0001, // use the result to branch
            0xBE83_0380,
            S_ENDPGM,
        ];
        let group_ids_xy = 3 << 7;
        // Compare to a direct read so future timestamp support works in both cases.
        let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
            Ok(()) => None,
            Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
            Err(error) => panic!("{error}"),
        };
        let direct = [&words[..2], &words[8..]].concat();
        assert_eq!(refusal(&words), refusal(&direct));
        words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
        lowers(&words, group_ids_xy).expect("dead timestamp");
    }

    #[test]
    fn buffer_formats_by_number() {
        // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
        // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
        assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
        assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
        assert_eq!(
            buffer_format(50),
            Some((&[10, 10, 10, 2][..], Numeric::Unorm))
        );
        assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
        assert_eq!(
            buffer_format(77),
            Some((&[32, 32, 32, 32][..], Numeric::Float))
        );
        // Invalid, past the table.
        assert_eq!(buffer_format(0), None);
        assert_eq!(buffer_format(78), None);
    }

    #[test]
    fn packed_buffer_formats_by_number() {
        // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
        // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
        // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
        assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
        assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
        assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
        assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
        assert_eq!(
            buffer_format(44),
            Some((&[2, 10, 10, 10][..], Numeric::Unorm))
        );
        assert_eq!(
            buffer_format(45),
            Some((&[2, 10, 10, 10][..], Numeric::Snorm))
        );
        assert_eq!(
            buffer_format(46),
            Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
        );
        assert_eq!(
            buffer_format(47),
            Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
        );
        assert_eq!(
            buffer_format(48),
            Some((&[2, 10, 10, 10][..], Numeric::Uint))
        );
        assert_eq!(
            buffer_format(49),
            Some((&[2, 10, 10, 10][..], Numeric::Sint))
        );
    }

    /// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
    /// `legacyF16ToF32` widens it.
    fn half(h: u32) -> f32 {
        let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
        let v = match e {
            0 => m as f32 * 2f32.powi(-24),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
        };
        if s == 1 { -v } else { v }
    }

    #[test]
    fn small_floats_widen_as_halves() {
        // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
        // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
        let f11 = |x: u32| half(x << half_shift(11));
        let f10 = |x: u32| half(x << half_shift(10));
        assert_eq!(f11(0), 0.0);
        assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
        assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
        assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
        assert_eq!(f11(0x3C0), 1.0);
        assert_eq!(f11(0x3E0), 1.5);
        assert_eq!(f11(0x7BF), 65024.0); // largest
        assert_eq!(f11(0x7C0), f32::INFINITY);
        assert!(f11(0x7C1).is_nan());
        assert_eq!(f10(0x001), 2f32.powi(-19));
        assert_eq!(f10(0x020), 2f32.powi(-14));
        assert_eq!(f10(0x1E0), 1.0);
        assert_eq!(f10(0x3DF), 64512.0);
        assert_eq!(f10(0x3E0), f32::INFINITY);
        assert!(f10(0x3FF).is_nan());
        // A 16-bit float is a half already, sign included.
        assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
    }

    fn lower_with_mode(words: &[u32], ieee_mode: bool) -> Lowered {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15,
                threads: [64, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode,
        })
        .unwrap()
    }

    #[test]
    fn idiom_recovery_minmax_respects_ieee_mode() {
        // v0 = thread id; v1 = v_cvt_f32_u32 v0; v2 = v_max_f32 v1, 1.0; ds_write_b32 lds[0], v2
        let words = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            0x2004_03F2,    // v_max_f32 v2, 1.0 (242), v1
            0x7E06_0280,    // v_mov_b32 v3, 0
            0xD834_0000,
            0x0000_0203,    // ds_write_b32 v3, v2
            S_ENDPGM,
        ];
        let base = crate::emit::with_shader_idiom(false, || lower_with_mode(&words, false));
        let fast = crate::emit::with_shader_idiom(true, || lower_with_mode(&words, false));
        let ieee = crate::emit::with_shader_idiom(true, || lower_with_mode(&words, true));
        assert!(
            fast.dxil.len() < base.dxil.len(),
            "idiom mode should drop signed-zero min/max fixup when MODE.IEEE=0"
        );
        assert_eq!(
            ieee.dxil, base.dxil,
            "MODE.IEEE=1 must keep strict min/max lowering"
        );
    }

    #[test]
    fn idiom_recovery_med3_and_trig_shrink_dxil() {
        // v1 = v_cvt_f32_u32 v0
        // v2 = v_med3_f32 v1, 0.0 (128), 1.0 (242)   [VOP3 0x157]
        // v3 = v_mul_f32 v2, INV_2PI (248)
        // v4 = v_sin_f32 v3
        // ds_write_b32 lds[0], v4
        let vop3 = |op: u32, dst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
            [0xD400_0000 | (op << 16) | dst, s0 | (s1 << 9) | (s2 << 18)]
        };
        let med = vop3(0x157, 2, 257, 128, 242);
        let words = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            med[0],
            med[1],
            0x1006_05F8,    // v_mul_f32 v3, 1/(2pi) (248), v2
            0x7E08_6B03,    // v_sin_f32 v4, v3
            0x7E0A_0280,    // v_mov_b32 v5, 0
            0xD834_0000,
            0x0000_0405,    // ds_write_b32 v5, v4
            S_ENDPGM,
        ];
        let base = crate::emit::with_shader_idiom(false, || lower_with_mode(&words, false));
        let opt = crate::emit::with_shader_idiom(true, || lower_with_mode(&words, false));
        assert!(
            opt.dxil.len() + 64 < base.dxil.len(),
            "med3([0,1]) -> Saturate and sin(x * INV_2PI) -> Sin should shrink DXIL ({} -> {})",
            base.dxil.len(),
            opt.dxil.len()
        );
    }

    #[test]
    fn idiom_recovery_div_sequence_to_fdiv() {
        // Standard RDNA2 IEEE f32 divide of v1 (num) by v2 (den):
        //   v_div_scale_f32 v3, vcc_lo, v2, v2, v1   (d_s = scale(den))
        //   v_div_scale_f32 v4, s12, v1, v2, v1      (n_s = scale(num))
        //   v_rcp_f32       v5, v3                   (r = rcp(d_s))
        //   v_fma_f32       v6, -v3, v5, 1.0         (e = fma(-d_s, r, 1.0))
        //   v_fma_f32       v5, v6, v5, v5           (r = fma(e, r, r))
        //   v_mul_f32       v7, v4, v5               (q0 = n_s * r)
        //   v_fma_f32       v8, -v3, v7, v4          (rem = fma(-d_s, q0, n_s))
        //   v_div_fmas_f32  v9, v5, v8, v7           (q1 = fmas(r, rem, q0), vcc)
        //   v_div_fixup_f32 v10, v9, v2, v1          (res = fixup(q1, den, num))
        let vop3 = |op: u32, dst: u32, s0: u32, s1: u32, s2: u32, neg: u32| -> [u32; 2] {
            [
                0xD400_0000 | (op << 16) | dst,
                s0 | (s1 << 9) | (s2 << 18) | (neg << 29),
            ]
        };
        let vop3b = |op: u32, dst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
            [
                0xD400_0000 | (op << 16) | (sdst << 8) | dst,
                s0 | (s1 << 9) | (s2 << 18),
            ]
        };
        let ds = vop3b(0x16D, 3, 106, 258, 258, 257); // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
        let ns = vop3b(0x16D, 4, 12, 257, 258, 257);  // v_div_scale_f32 v4, s12, v1, v2, v1
        let e1 = vop3(0x14B, 6, 259, 261, 242, 1);    // v_fma_f32 v6, -v3, v5, 1.0
        let nr = vop3(0x14B, 5, 262, 261, 261, 0);    // v_fma_f32 v5, v6, v5, v5
        let rem = vop3(0x14B, 8, 259, 263, 260, 1);   // v_fma_f32 v8, -v3, v7, v4
        let fmas = vop3(0x16F, 9, 261, 264, 263, 0);  // v_div_fmas_f32 v9, v5, v8, v7
        let fix = vop3(0x15F, 10, 265, 258, 257, 0);  // v_div_fixup_f32 v10, v9, v2, v1
        let words = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            0x0604_03F4,    // v_add_f32 v2, 2.0 (244), v1
            ds[0], ds[1],
            ns[0], ns[1],
            0x7E0A_5503,    // v_rcp_f32 v5, v3
            e1[0], e1[1],
            nr[0], nr[1],
            0x100E_0B04,    // v_mul_f32 v7, v4, v5
            rem[0], rem[1],
            fmas[0], fmas[1],
            fix[0], fix[1],
            0x7E16_0280,    // v_mov_b32 v11, 0
            0xD834_0000,
            0x0000_0A0B,    // ds_write_b32 v11, v10
            S_ENDPGM,
        ];
        let base = crate::emit::with_shader_idiom(false, || lower_with_mode(&words, false));
        let opt = crate::emit::with_shader_idiom(true, || lower_with_mode(&words, false));
        assert!(
            opt.dxil.len() + 500 < base.dxil.len(),
            "div_scale..div_fixup should collapse to fdiv ({} -> {} bytes)",
            base.dxil.len(),
            opt.dxil.len()
        );
    }

    #[test]
    fn idiom_switch_is_hashed_into_fingerprint() {
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_IDIOM")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_FAST_BITS")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_BOUNDED_LOOPS")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_NATIVE_16BIT")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_WIDE_SBUF")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_COND_FAULTS")
        );
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SHADER_SCOPED_BARRIER")
        );
    }

    #[test]
    fn scoped_barrier_drops_uav_fence_when_no_prior_write_and_keeps_when_needed() {
        const S_BARRIER: u32 = 0xBF8A_0000;
        // Case 1: LDS-only s_barrier BEFORE a trailing UAV store (no UAV write precedes s_barrier).
        // s[0:1] is a root UAV descriptor; s[2:3] completes the 4-dword buffer descriptor.
        let lds_then_store = [
            0xBE82_03FFu32,
            0x0000_1000, // s_mov_b32 s2, 0x1000
            0xBE83_03FF,
            0x0002_0000, // s_mov_b32 s3, 0x00020000
            0x7E02_0280, // v_mov_b32 v1, 0
            0xD834_0000,
            0x0000_0001, // ds_write_b32 v1, v0
            S_BARRIER,   // s_barrier: no UAV write before it -> drop bit 2
            0xD8D8_0000,
            0x0200_0001, // ds_read_b32 v2, v1
            0xE070_0000,
            0x8000_0200, // buffer_store_dword v2, off, s[0:3], 0
            S_ENDPGM,
        ];
        let code1: Vec<u8> = lds_then_store.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p1 = ir::build(&code1, false, 256).unwrap();
        let st1 = structure::structure(&p1).unwrap();
        let sites1 = super::barriers_needing_uav_fence(&p1, &st1);
        assert!(
            sites1.is_empty(),
            "LDS barrier before trailing UAV store needs no UAV fence: {sites1:?}"
        );

        // Case 2: UAV store -> s_barrier -> UAV load -> s_endpgm (must KEEP UAV fence).
        let store_barrier_load = [
            0xE070_0000u32,
            0x8000_0000, // buffer_store_dword v0, off, s[0:3], 0
            S_BARRIER,   // s_barrier: UAV write before AND UAV read after -> keep bit 2
            0xE030_0000,
            0x8000_0100, // buffer_load_dword v1, off, s[0:3], 0
            0x7E04_0280, // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102, // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let code2: Vec<u8> = store_barrier_load.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p2 = ir::build(&code2, false, 256).unwrap();
        let st2 = structure::structure(&p2).unwrap();
        let sites2 = super::barriers_needing_uav_fence(&p2, &st2);
        assert_eq!(
            sites2.len(),
            1,
            "barrier between UAV store and UAV load must keep UAV fence: {sites2:?}"
        );

        // Case 3: Loop with s_barrier BEFORE UAV store inside loop body -> back-edge makes
        // UAV store reach s_barrier on next iteration AND follow it -> must KEEP UAV fence.
        let loop_store = [
            0xBE84_0384u32, // s_mov_b32 s4, 4
            S_BARRIER,      // offset 1 (loop header)
            0xE070_0000,
            0x8000_0000, // buffer_store_dword v0, off, s[0:3], 0 (2 dwords)
            0x8084_8104, // s_sub_u32 s4, s4, 1
            0xBF0A_8004, // s_cmp_gt_u32 s4, 0
            0xBF85_FFFAu32, // s_cbranch_scc1 -6 (back to S_BARRIER)
            S_ENDPGM,
        ];
        let code3: Vec<u8> = loop_store.iter().flat_map(|w| w.to_le_bytes()).collect();
        let p3 = ir::build(&code3, false, 256).unwrap();
        let st3 = structure::structure(&p3).unwrap();
        let sites3 = super::barriers_needing_uav_fence(&p3, &st3);
        assert_eq!(
            sites3.len(),
            1,
            "s_barrier inside a UAV-writing loop must keep UAV fence across back-edge: {sites3:?}"
        );

        // End-to-end check: Case 1 emits different bitcode (mode 9 vs 11) under VICTORY_SHADER_SCOPED_BARRIER=1.
        let native1 = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![crate::native::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (2 << 1),
                threads: [64, 1, 1],
            }),
            code: code1,
        };
        let p1 = ir::build(&native1.code, false, 256).unwrap();
        let st1 = structure::structure(&p1).unwrap();
        let res1 = resource::track(&p1, &native1.layout, native1.stage, Some(&st1)).unwrap();
        let io1 = io::raise(&p1, &native1).unwrap();
        let parts1 = Parts {
            native: &native1,
            p: &p1,
            st: &st1,
            io: &io1,
            res: &res1,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        };
        let legacy = crate::emit::with_shader_scoped_barrier(false, || lower(&parts1).unwrap());
        let scoped = crate::emit::with_shader_scoped_barrier(true, || lower(&parts1).unwrap());
        assert_ne!(
            scoped.dxil, legacy.dxil,
            "VICTORY_SHADER_SCOPED_BARRIER=1 should downgrade LDS-only s_barrier from mode 11 to 9"
        );
    }

    #[test]
    fn cond_faults_guards_memory_fault_store() {
        // global_load_dword v2, v[0:1], off  (FLAT op 0x0c, seg=2 global: 0xDC30_8000, saddr=NULL=0x7d: 0x027D_0000)
        // ds_write_b32 lds[0], v2
        let words = [
            0x7E02_0280u32, // v_mov_b32 v1, 0
            0xDC30_8000,
            0x027D_0000, // global_load_dword v2, v[0:1], off
            0x7E06_0280, // v_mov_b32 v3, 0
            0xD834_0000,
            0x0000_0203, // ds_write_b32 v3, v2
            S_ENDPGM,
        ];
        let base = crate::emit::with_shader_cond_faults(false, || lower_with_mode(&words, false));
        let cond = crate::emit::with_shader_cond_faults(true, || lower_with_mode(&words, false));
        assert_ne!(
            cond.dxil, base.dxil,
            "VICTORY_SHADER_COND_FAULTS=1 should emit guarded fault branch"
        );
    }

    #[test]
    fn wide_sbuf_vectorizes_aligned_dynamic_cbv_and_guards_raw_srvs() {
        // 1) Root SRV (Source::Built, param 0): `victory-gpu` binds root SRVs as
        // bounded raw views (`bounded_root_srvs() = true`), so mode 1 must leave
        // multi-dword raw loads untouched (no unguarded wide load) and mode 2
        // must guard them with `getDimensions`.
        let srv_words = [
            0xBE82_03FFu32,
            0x0000_1000, // s_mov_b32 s2, 0x1000
            0xBE83_03FF,
            0x0002_0000, // s_mov_b32 s3, 0x00020000
            0xF428_0100,
            0xFA00_0000, // s_buffer_load_dwordx4 s[4:7], s[0:3], 0x0 (soffset=NULL)
            0x8004_0504, // s_add_u32 s4, s4, s5
            0x8004_0604, // s_add_u32 s4, s4, s6
            0x8004_0704, // s_add_u32 s4, s4, s7
            0x7E02_0204, // v_mov_b32 v1, s4
            0x7E04_0280, // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102, // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let code: Vec<u8> = srv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![crate::native::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (2 << 1),
                threads: [64, 1, 1],
            }),
            code,
        };
        let p = ir::build(&native.code, false, 256).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let parts = Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        };
        let base = crate::emit::with_shader_wide_sbuf(0, || lower(&parts).unwrap());
        let mode1 = crate::emit::with_shader_wide_sbuf(1, || lower(&parts).unwrap());
        let mode2 = crate::emit::with_shader_wide_sbuf(2, || lower(&parts).unwrap());
        assert_eq!(
            mode1.dxil, base.dxil,
            "mode 1 must never emit unguarded wide rawBufferLoad on bounded root SRV"
        );
        assert!(
            mode2.dxil.len() > base.dxil.len(),
            "mode 2 must guard wide root-SRV load with getDimensions diamond ({} -> {} bytes)",
            base.dxil.len(),
            mode2.dxil.len()
        );

        // 2) Structured heap SRV (stride = 68): mode 1 must NOT emit an
        // unguarded wide rawBufferLoad (runtime D3D12 view length is not
        // guaranteed to be a multiple of FSSM's UsedResource::stride).
        let heap_srv_words = [
            0xBE81_0380u32, // s_mov_b32 s1, 0 (high half of table address)
            0xF408_0100,
            0xFA00_0000, // s_load_dwordx4 s[4:7], s[0:1], 0x0 (descriptor from table at s0)
            0xF428_0202,
            0xFA00_0000, // s_buffer_load_dwordx4 s[8:11], s[4:7], 0x0
            0x8008_0908, // s_add_u32 s8, s8, s9
            0x8008_0A08, // s_add_u32 s8, s8, s10
            0x8008_0B08, // s_add_u32 s8, s8, s11
            0x7E02_0208, // v_mov_b32 v1, s8
            0x7E04_0280, // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102, // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let heap_code: Vec<u8> = heap_srv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let heap_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![crate::native::RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 68,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (1 << 1),
                threads: [64, 1, 1],
            }),
            code: heap_code,
        };
        let hp = ir::build(&heap_native.code, false, 256).unwrap();
        let hst = structure::structure(&hp).unwrap();
        let hres = resource::track(&hp, &heap_native.layout, heap_native.stage, Some(&hst)).unwrap();
        let hio = io::raise(&hp, &heap_native).unwrap();
        let hparts = Parts {
            native: &heap_native,
            p: &hp,
            st: &hst,
            io: &hio,
            res: &hres,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        };
        let hbase = crate::emit::with_shader_wide_sbuf(0, || lower(&hparts).unwrap());
        let hmode1 = crate::emit::with_shader_wide_sbuf(1, || lower(&hparts).unwrap());
        let hmode2 = crate::emit::with_shader_wide_sbuf(2, || lower(&hparts).unwrap());
        assert_eq!(
            hmode1.dxil, hbase.dxil,
            "mode 1 must never emit unguarded wide rawBufferLoad on heap SRV"
        );
        assert!(
            hmode2.dxil.len() > hbase.dxil.len(),
            "mode 2 must guard wide heap-SRV load with getDimensions diamond ({} -> {} bytes)",
            hbase.dxil.len(),
            hmode2.dxil.len()
        );

        // 3) 16-byte-aligned dynamic CBV load (`soffset = group_id_x << 4`):
        // mode 1 must vectorize 4 per-dword cbuffer loads into 1 aligned row load
        // with zero extra blocks.
        let cbv_words = [
            0xBE82_03FFu32,
            0x0000_1000, // s_mov_b32 s2, 0x1000
            0xBE83_03FF,
            0x0002_0000, // s_mov_b32 s3, 0x00020000
            0x8F0C_8404, // s_lshl_b32 s12, s4, 4  (s4 = group_id_x, 4-sgpr user data)
            0xF428_0200,
            0x1800_0000, // s_buffer_load_dwordx4 s[8:11], s[0:3], s12 (soffset=12 -> 12<<25 = 0x1800_0000)
            0x8008_0908, // s_add_u32 s8, s8, s9
            0x8008_0A08, // s_add_u32 s8, s8, s10
            0x8008_0B08, // s_add_u32 s8, s8, s11
            0x7E02_0208, // v_mov_b32 v1, s8
            0x7E04_0280, // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102, // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let cbv_code: Vec<u8> = cbv_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let cbv_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 256,
            layout: vec![crate::native::RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (4 << 1) | (1 << 7),
                threads: [64, 1, 1],
            }),
            code: cbv_code,
        };
        let cp = ir::build(&cbv_native.code, false, 256).unwrap();
        let cst = structure::structure(&cp).unwrap();
        let cres = resource::track(&cp, &cbv_native.layout, cbv_native.stage, Some(&cst)).unwrap();
        let cio = io::raise(&cp, &cbv_native).unwrap();
        let cparts = Parts {
            native: &cbv_native,
            p: &cp,
            st: &cst,
            io: &cio,
            res: &cres,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
            ieee_mode: false,
        };
        let cbase = crate::emit::with_shader_wide_sbuf(0, || lower(&cparts).unwrap());
        let cmode1 = crate::emit::with_shader_wide_sbuf(1, || lower(&cparts).unwrap());
        assert!(
            cmode1.dxil.len() < cbase.dxil.len(),
            "mode 1 must vectorize 16-byte-aligned dynamic CBV load ({} -> {} bytes)",
            cbase.dxil.len(),
            cmode1.dxil.len()
        );
    }

    #[test]
    fn native_16bit_requires_capability_and_shrinks_f16_chains() {
        // v1 = v_cvt_f32_u32 v0
        // v2 = v_cvt_f16_f32 v1       (VOP1 op 0x0a: 0x7E04_1501)
        // v3 = v_add_f16 v2, 1.0      (VOP2 op 0x32: (0x32<<25)|(3<<17)|(2<<9)|0xF2 = 0x6406_04F2)
        // v4 = v_mul_f16 v3, 2.0      (VOP2 op 0x35: (0x35<<25)|(4<<17)|(3<<9)|0xF4 = 0x6A08_06F4)
        // v5 = v_cvt_f32_f16 v4       (VOP1 op 0x0b: 0x7E0A_1704)
        // ds_write_b32 lds[0], v5
        let f16_chain = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            0x7E04_1501,    // v_cvt_f16_f32 v2, v1
            0x6406_04F2,    // v_add_f16 v3, 1.0, v2
            0x6A08_06F4,    // v_mul_f16 v4, 2.0, v3
            0x7E0A_1704,    // v_cvt_f32_f16 v5, v4
            0x7E0C_0280,    // v_mov_b32 v6, 0
            0xD834_0000,
            0x0000_0506,    // ds_write_b32 v6, v5
            S_ENDPGM,
        ];
        let base = crate::emit::with_native_16bit(false, false, || lower_with_mode(&f16_chain, false));
        let no_host = crate::emit::with_native_16bit(false, true, || lower_with_mode(&f16_chain, false));
        let no_sw = crate::emit::with_native_16bit(true, false, || lower_with_mode(&f16_chain, false));
        let native = crate::emit::with_native_16bit(true, true, || lower_with_mode(&f16_chain, false));
        assert_eq!(no_host.dxil, base.dxil, "must stay legacy without host capability");
        assert_eq!(no_sw.dxil, base.dxil, "must stay legacy without switch");
        assert!(
            native.dxil.len() < base.dxil.len(),
            "native 16-bit f16 chain should shrink ({} -> {} bytes)",
            base.dxil.len(),
            native.dxil.len()
        );
        // Verify SFI0 feature bit 0x4_0000 (SHADER_FEATURE_NATIVE_16BIT_OPS) is set iff native 16-bit is used.
        let sfi0_flags = |dxil: &[u8]| -> u64 {
            let c = crate::dxbc::Container::parse(dxil).unwrap();
            let part = c.part(crate::dxbc::FourCC::SFI0).unwrap();
            u64::from_le_bytes(part.data[..8].try_into().unwrap())
        };
        assert_eq!(sfi0_flags(&base.dxil) & 0x4_0000, 0);
        assert_ne!(sfi0_flags(&native.dxil) & 0x4_0000, 0);

        // Verify a pure f32 shader does NOT set SFI0 0x4_0000 even when native 16-bit is on.
        let pure_f32 = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            0x0604_03F2,    // v_add_f32 v2, 1.0, v1
            0x7E06_0280,    // v_mov_b32 v3, 0
            0xD834_0000,
            0x0000_0203,    // ds_write_b32 v3, v2
            S_ENDPGM,
        ];
        let f32_on = crate::emit::with_native_16bit(true, true, || lower_with_mode(&pure_f32, false));
        let f32_off = crate::emit::with_native_16bit(false, false, || lower_with_mode(&pure_f32, false));
        assert_eq!(sfi0_flags(&f32_on.dxil) & 0x4_0000, 0);
        assert_eq!(f32_on.dxil, f32_off.dxil, "non-16bit shader must be byte-identical");

        // Verify cache fingerprint changes with host_native_16bit capability.
        let fp_off = crate::emit::with_native_16bit(false, false, crate::emit::translation_fingerprint);
        let fp_on = crate::emit::with_native_16bit(true, false, crate::emit::translation_fingerprint);
        assert_ne!(fp_off, fp_on, "fingerprint must reflect host_native_16bit");
    }

    #[test]
    fn bounded_loops_drop_counters_only_when_provably_bounded() {
        // 1) Provably bounded counting loop: s0 = 0; do { v1 += 1; s0 += 1; } while (s0 < 16);
        //    ds_write_b32 lds[0], v1
        let counted = [
            0xBE80_0380u32, // s_mov_b32 s0, 0
            0x7E02_0280,    // v_mov_b32 v1, 0
            // loop header (offset 8):
            0x4A02_0281,    // v_add_nc_u32 v1, 1, v1
            0x8000_8100,    // s_add_u32 s0, s0, 1
            0xBF0A_9000,    // s_cmp_lt_u32 s0, 16 (inline 128+16 = 144 = 0x90)
            0xBF85_FFFC,    // s_cbranch_scc1 -4 (back to v_add_nc_u32)
            0x7E04_0280,    // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102,    // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let base_c = crate::emit::with_shader_bounded_loops(false, || lower_with_mode(&counted, false));
        let opt_c = crate::emit::with_shader_bounded_loops(true, || lower_with_mode(&counted, false));
        assert!(
            opt_c.dxil.len() < base_c.dxil.len(),
            "constant-bound loop should drop counter ({} -> {} bytes)",
            base_c.dxil.len(),
            opt_c.dxil.len()
        );

        // 2) Provably bounded bitmask-shrinking loop on dynamic s0 (group id x):
        //    do { v1 += 1; s0 >>= 1; } while (s0 != 0);
        let bitmask = [
            0x7E02_0280u32, // v_mov_b32 v1, 0
            // header:
            0x4A02_0281,    // v_add_nc_u32 v1, 1, v1
            0x9000_8100,    // s_lshr_b32 s0, s0, 1  (sets SCC = result != 0)
            0xBF85_FFFD,    // s_cbranch_scc1 -3
            0x7E04_0280,    // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102,    // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let lower_gid = |words: &[u32]| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 256,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: (1 << 15) | (1 << 7),
                    threads: [64, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, false, 256).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            lower(&Parts {
                native: &native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap()
        };
        let base_m = crate::emit::with_shader_bounded_loops(false, || lower_gid(&bitmask));
        let opt_m = crate::emit::with_shader_bounded_loops(true, || lower_gid(&bitmask));
        assert!(
            opt_m.dxil.len() < base_m.dxil.len(),
            "bitmask-shrinking loop should drop counter ({} -> {} bytes)",
            base_m.dxil.len(),
            opt_m.dxil.len()
        );

        // 3) Unbounded runtime limit (s1 = group id x): must KEEP counter!
        let unbounded = [
            0xBE81_0380u32, // s_mov_b32 s1, 0
            0x7E02_0280,    // v_mov_b32 v1, 0
            // header:
            0x4A02_0281,    // v_add_nc_u32 v1, 1, v1
            0x8001_8101,    // s_add_u32 s1, s1, 1
            0xBF0A_0001,    // s_cmp_lt_u32 s1, s0 (s0 = dynamic group id x)
            0xBF85_FFFC,    // s_cbranch_scc1 -4
            0x7E04_0280,    // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102,    // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let base_u = crate::emit::with_shader_bounded_loops(false, || lower_gid(&unbounded));
        let opt_u = crate::emit::with_shader_bounded_loops(true, || lower_gid(&unbounded));
        assert_eq!(
            opt_u.dxil, base_u.dxil,
            "runtime-bounded loop without provable cap must keep its counter"
        );

        // 4) Non-divisible != step (s0 = 0; s0 += 2; while s0 != 7): must KEEP counter!
        let bad_step = [
            0xBE80_0380u32, // s_mov_b32 s0, 0
            0x7E02_0280,    // v_mov_b32 v1, 0
            0x4A02_0281,    // v_add_nc_u32 v1, 1, v1
            0x8000_8200,    // s_add_u32 s0, s0, 2
            0xBF07_8700,    // s_cmp_lg_u32 s0, 7
            0xBF85_FFFC,    // s_cbranch_scc1 -4
            0x7E04_0280,    // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102,    // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let base_b = crate::emit::with_shader_bounded_loops(false, || lower_with_mode(&bad_step, false));
        let opt_b = crate::emit::with_shader_bounded_loops(true, || lower_with_mode(&bad_step, false));
        assert_eq!(
            opt_b.dxil, base_b.dxil,
            "non-divisible != loop that could wrap must keep its counter"
        );

        // 5) Post-checked unsigned loop with two pre-loop initializers [0, 0xFFFF_FFFF]:
        //    `0xFFFF_FFFF + 1` wraps to 0 before the first test, so `init_u_max + step`
        //    overflows u32::MAX and the loop MUST keep its counter.
        let wrap_init = [
            0x7E02_0280u32, // v_mov_b32 v1, 0
            0xBF06_8000,    // s_cmp_eq_u32 s0, 0 (s0 = group id x)
            0xBF84_0002,    // s_cbranch_scc0 +2 (to s_mov_b32 s1, -1)
            0xBE81_0380,    // s_mov_b32 s1, 0
            0xBF82_0001,    // s_branch +1 (to loop header)
            0xBE81_03C1,    // s_mov_b32 s1, -1 (0xFFFF_FFFF)
            // loop header (two pre-loop edges: s1=0 and s1=0xFFFF_FFFF):
            0x4A02_0281,    // v_add_nc_u32 v1, 1, v1
            0x8001_8101,    // s_add_u32 s1, s1, 1
            0xBF0A_9001,    // s_cmp_lt_u32 s1, 16
            0xBF85_FFFC,    // s_cbranch_scc1 -4
            0x7E04_0280,    // v_mov_b32 v2, 0
            0xD834_0000,
            0x0000_0102,    // ds_write_b32 v2, v1
            S_ENDPGM,
        ];
        let base_w = crate::emit::with_shader_bounded_loops(false, || lower_gid(&wrap_init));
        let opt_w = crate::emit::with_shader_bounded_loops(true, || lower_gid(&wrap_init));
        assert_eq!(
            opt_w.dxil, base_w.dxil,
            "post-checked unsigned loop with wrapping upper initializer must keep its counter"
        );
    }

    #[test]
    fn fast_math_bits_flag_and_fold_respect_ieee_mode() {
        // v1 = v_cvt_f32_u32 v0
        // v2 = v_add_f32 v1, 0.0 (128)   -> folds away under nsz (24)
        // v3 = v_mul_f32 v2, 1.0 (242)   -> folds away under nsz (24)
        // v4 = v_add_f32 v3, 2.0 (244)   -> emitted with nsz arcp (24)
        // ds_write_b32 lds[0], v4
        let words = [
            0x7E02_0D00u32, // v_cvt_f32_u32 v1, v0
            0x0604_0380,    // v_add_f32 v2, 0.0, v1
            0x1006_05F2,    // v_mul_f32 v3, 1.0, v2
            0x0608_07F4,    // v_add_f32 v4, 2.0, v3
            0x7E0A_0280,    // v_mov_b32 v5, 0
            0xD834_0000,
            0x0000_0405,    // ds_write_b32 v5, v4
            S_ENDPGM,
        ];
        let base = crate::emit::with_shader_fast_bits(0, || lower_with_mode(&words, false));
        let fast = crate::emit::with_shader_fast_bits(24, || lower_with_mode(&words, false));
        let ieee = crate::emit::with_shader_fast_bits(24, || lower_with_mode(&words, true));
        assert_ne!(fast.dxil, base.dxil, "fast-math bits must alter bitcode");
        assert!(
            fast.dxil.len() < base.dxil.len(),
            "nsz folds x+0 and x*1 ({} -> {})",
            base.dxil.len(),
            fast.dxil.len()
        );
        assert_eq!(
            ieee.dxil, base.dxil,
            "MODE.IEEE=1 must suppress fast-math flags and folds"
        );
    }

    #[test]
    fn wave64_barrier_coalesces_pingpongs_and_elides_safe_split_lds_barriers() {
        use std::collections::HashSet;
        let lower_w64 = |words: &[u32], lds_blocks: u32, mode: u8| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 256,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: (lds_blocks << 15) | (1 << 7),
                    threads: [64, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, true, 256).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let prev_wave = super::TEST_HOST_WAVE.replace(Some(32));
            let out = crate::emit::with_shader_wave64(mode, || {
                lower(&Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: vec![],
                    outputs: vec![],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
                .unwrap()
            });
            super::TEST_HOST_WAVE.set(prev_wave);
            out
        };

        // 1) split_lds: two cross-thread-disjoint writes (`tid*4 + 0`, `tid*4 + 256`),
        //    then two reads (`RAW` keeps barrier, `RAR` drops barrier),
        //    then a colliding write (`WAR` keeps barrier).
        //    v0 = tid_x (0..63), v1 = v0 << 2
        let split_prog = [
            0x3402_0082u32, // v_lshlrev_b32 v1, 2, v0 (VOP2 op 0x1A = 0x34, dst=1, vsrc1=0, src0=2=0x82)
            0xD834_0000,
            0x0000_0001, // ds_write_b32 v1, v0 offset:0
            0xD834_0100,
            0x0000_0001, // ds_write_b32 v1, v0 offset:256
            0xD8D8_0000,
            0x0200_0001, // ds_read_b32 v2, v1 offset:0
            0xD8D8_0100,
            0x0300_0001, // ds_read_b32 v3, v1 offset:256
            0x4A04_0602, // v_add_nc_u32 v2, v2, v3
            0xD834_0000,
            0x0000_0201, // ds_write_b32 v1, v2 offset:0
            S_ENDPGM,
        ];
        let split_code: Vec<u8> = split_prog.iter().flat_map(|w| w.to_le_bytes()).collect();
        let split_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (1 << 7),
                threads: [64, 1, 1],
            }),
            code: split_code,
        };
        let sp = ir::build(&split_native.code, true, 256).unwrap();
        let sst = structure::structure(&sp).unwrap();
        let sio = io::raise(&sp, &split_native).unwrap();
        let kept = super::find_split_lds_barriers(
            &sp,
            &sst,
            &sio,
            [64, 1, 1],
            None,
            &HashSet::new(),
            &HashSet::new(),
        );
        assert_eq!(kept.len(), 2, "expected only RAW and WAR barriers, got {kept:?}");
        assert!(kept.contains(&(0, 3)), "must keep RAW barrier before ds_read #1");
        assert!(kept.contains(&(0, 6)), "must keep WAR barrier before ds_write #3");

        let base_s = lower_w64(&split_prog, 1, 0);
        let opt_s = lower_w64(&split_prog, 1, 1);
        assert!(
            opt_s.dxil.len() < base_s.dxil.len(),
            "split_lds barrier elision should shrink DXIL ({} -> {} bytes)",
            base_s.dxil.len(),
            opt_s.dxil.len()
        );

        // 2) Cross-half colliding WAW writes (`tid*4` then `(tid^32)*4`) MUST keep the
        //    WAW barrier before the second write!
        let collide_prog = [
            0x3402_0082u32, // v_lshlrev_b32 v1, 2, v0
            0x3A04_00A0,    // v_xor_b32 v2, 32, v0
            0x3406_0482,    // v_lshlrev_b32 v3, 2, v2
            0xD834_0000,
            0x0000_0001, // inst 3: ds_write_b32 v1, v0
            0xD834_0000,
            0x0000_0003, // inst 4: ds_write_b32 v3, v0 (collides across halves!)
            S_ENDPGM,
        ];
        let col_code: Vec<u8> = collide_prog.iter().flat_map(|w| w.to_le_bytes()).collect();
        let col_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 256,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: (1 << 15) | (1 << 7),
                threads: [64, 1, 1],
            }),
            code: col_code,
        };
        let cp = ir::build(&col_native.code, true, 256).unwrap();
        let cst = structure::structure(&cp).unwrap();
        let cio = io::raise(&cp, &col_native).unwrap();
        let col_kept = super::find_split_lds_barriers(
            &cp,
            &cst,
            &cio,
            [64, 1, 1],
            None,
            &HashSet::new(),
            &HashSet::new(),
        );
        assert!(
            col_kept.contains(&(0, 4)),
            "colliding cross-half WAW write MUST keep its barrier, got {col_kept:?}"
        );

        // 3) Near-full LDS (63 blocks * 128 dwords = 8064 dwords): verify TGSM
        //    budget fallback succeeds cleanly without overflowing 8192 dwords.
        let near_full = lower_w64(&split_prog, 63, 1);
        assert!(!near_full.dxil.is_empty());
    }

    #[test]
    fn sdwa_sext_sign_extends_word0_and_rejects_reserved_dst_unused() {
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_SDWA_SEXT"),
            "VICTORY_SDWA_SEXT must be in VICTORY_SHADER_SWITCHES"
        );
        // Pure decoder checks: off preserves legacy zero-pad and ignores reserved 3.
        assert_eq!(super::Lower::decode_half_sdwa(4, 1, false, false), Ok((false, false, false)));
        assert_eq!(super::Lower::decode_half_sdwa(4, 3, false, false), Ok((false, false, false)));
        // On: WORD_0 + UNUSED_SEXT sign-extends; reserved dst_unused=3 is rejected.
        assert_eq!(super::Lower::decode_half_sdwa(4, 1, false, true), Ok((false, false, true)));
        assert_eq!(super::Lower::decode_half_sdwa(4, 0, false, true), Ok((false, false, false)));
        assert_eq!(super::Lower::decode_half_sdwa(4, 2, false, true), Ok((false, true, false)));
        assert_eq!(super::Lower::decode_half_sdwa(5, 1, false, true), Ok((true, false, false)));
        assert_eq!(super::Lower::decode_half_sdwa(6, 2, false, true), Ok((false, false, false)));
        assert!(super::Lower::decode_half_sdwa(4, 3, false, true).is_err());
        assert!(super::Lower::decode_half_sdwa(5, 3, false, true).is_err());
        assert!(super::Lower::decode_half_sdwa(6, 3, false, true).is_err());

        // Fingerprint changes when VICTORY_SDWA_SEXT toggles.
        let fp_off = super::super::with_sdwa_sext(false, super::super::translation_fingerprint);
        let fp_on = super::super::with_sdwa_sext(true, super::super::translation_fingerprint);
        assert_ne!(fp_off, fp_on);

        // End-to-end lowering of VOP2 `v_add_f16 v1, v0, v0` with SDWA dst_sel=4.
        let lower_sdwa = |dst_unused: u32, sext_on: bool| {
            let word0 = (0x32u32 << 25) | (1 << 17) | 0xF9;
            let word1 = (4 << 8) | (dst_unused << 11) | (4 << 16) | (4 << 24);
            // Export v1 to LDS so optimization does not DCE it.
            let prog = [
                word0,
                word1,
                0xD834_0000,
                0x0000_0100, // ds_write_b32 v0, v1
                0xBF81_0000, // s_endpgm
            ];
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 4,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 15,
                    threads: [32, 1, 1],
                }),
                code: prog.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, 4).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            super::super::with_sdwa_sext(sext_on, || {
                lower(&Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: vec![],
                    outputs: vec![],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
            })
        };

        let off_sext = lower_sdwa(1, false).expect("legacy lowers dst_unused=1");
        let on_sext = lower_sdwa(1, true).expect("VICTORY_SDWA_SEXT lowers dst_unused=1");
        assert_ne!(
            off_sext.dxil, on_sext.dxil,
            "VICTORY_SDWA_SEXT=1 must change DXIL emitted for dst_sel=WORD_0 dst_unused=SEXT"
        );
        assert!(
            lower_sdwa(3, false).is_ok(),
            "legacy accepts reserved dst_unused=3"
        );
        assert!(
            lower_sdwa(3, true).is_err(),
            "VICTORY_SDWA_SEXT=1 must reject reserved dst_unused=3"
        );
    }

    #[test]
    fn half_views_opt_in_handles_d16_and_half_read_format_loads() {
        use crate::native::{ResourceType, RootParam, RootType, UsedResource};
        assert!(
            env!("VICTORY_SHADER_SWITCHES")
                .split(',')
                .any(|s| s == "VICTORY_HALF_VIEWS"),
            "VICTORY_HALF_VIEWS must be in VICTORY_SHADER_SWITCHES"
        );
        let fp_off = super::super::with_half_views(false, super::super::translation_fingerprint);
        let fp_on = super::super::with_half_views(true, super::super::translation_fingerprint);
        assert_ne!(fp_off, fp_on);

        const fn s_load_dwordx4(dst: u8, sbase: u8, off: u32) -> [u32; 2] {
            [
                (0x3Du32 << 26) | (0x02 << 18) | ((dst as u32) << 6) | ((sbase as u32) >> 1),
                (125 << 25) | off,
            ]
        }
        const fn mubuf_idxen(op: u32, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
            [
                (0x38u32 << 26) | (op << 18) | (1 << 13),
                (0x80 << 24)
                    | (((srsrc as u32) >> 2) & 0x1F) << 16
                    | ((vdata as u32) << 8)
                    | (vaddr as u32),
            ]
        }
        let lower_prog = |words: &[u32], on: bool| {
            let view = |kind: ResourceType, table_offset_dwords: u32| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords,
                lower_bound: table_offset_dwords / 8,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            };
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![
                    RootParam {
                        root: RootType::Constants,
                        table_offset_dwords: 0,
                        sgprs: 4,
                        base_register: 0,
                        user_data: 0,
                        slot: 0,
                    },
                    RootParam {
                        root: RootType::Table,
                        table_offset_dwords: 0,
                        sgprs: 1,
                        base_register: 0,
                        user_data: 4,
                        slot: 1,
                    },
                ],
                used: vec![view(ResourceType::Srv, 0), view(ResourceType::Uav, 8)],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: (5 << 1) | (1 << 15),
                    threads: [32, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, false, 8).expect("ir::build");
            let st = structure::structure(&p).expect("structure");
            let res = resource::track(&p, &native.layout, native.stage, Some(&st))
                .expect("resource::track");
            let io = io::raise(&p, &native).expect("io::raise");
            super::super::with_half_views(on, || {
                lower(&Parts {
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

        // 1) d16 load from (1, 0) + d16 store to (1, 8).
        let mut d16_words = vec![0xBE85_0380u32]; // s_mov_b32 s5, 0
        d16_words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        d16_words.extend_from_slice(&s_load_dwordx4(12, 4, 0x20));
        d16_words.extend_from_slice(&mubuf_idxen(0x83, 1, 0, 8)); // buffer_load_format_d16_xyzw
        d16_words.extend_from_slice(&mubuf_idxen(0x87, 1, 0, 12)); // buffer_store_format_d16_xyzw
        d16_words.push(0xBF81_0000); // s_endpgm
        let off = lower_prog(&d16_words, false);
        let on = lower_prog(&d16_words, true);
        assert!(off.half_views.is_empty(), "default-off must emit no half_views");
        assert_eq!(on.half_views, vec![(1, 0), (1, 8)]);
        assert_ne!(off.dxil, on.dxil);

        // 2) Whole-dword buffer_load_format_x consumed only by v_cvt_f32_f16 -> half view.
        let mut cvt_words = vec![0xBE85_0380u32];
        cvt_words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        cvt_words.extend_from_slice(&mubuf_idxen(0x00, 1, 0, 8)); // buffer_load_format_x v1, v0, s[8:11]
        cvt_words.push(0x7E04_1701); // v_cvt_f32_f16 v2, v1
        cvt_words.extend_from_slice(&[0xD834_0000, 0x0000_0200]); // ds_write_b32 v0, v2
        cvt_words.push(0xBF81_0000);
        let cvt_on = lower_prog(&cvt_words, true);
        assert_eq!(cvt_on.half_views, vec![(1, 0)]);

        // 3) Whole-dword buffer_load_format_x consumed as a plain float -> NOT a half view.
        let mut float_words = vec![0xBE85_0380u32];
        float_words.extend_from_slice(&s_load_dwordx4(8, 4, 0));
        float_words.extend_from_slice(&mubuf_idxen(0x00, 1, 0, 8));
        float_words.push(0x0604_0301); // v_add_f32 v2, v1, v1
        float_words.extend_from_slice(&[0xD834_0000, 0x0000_0200]);
        float_words.push(0xBF81_0000);
        let float_on = lower_prog(&float_words, true);
        assert!(float_on.half_views.is_empty());
    }

    #[test]
    fn b1d777a8_switches_are_hashed_into_fingerprint() {
        for sw in [
            "VICTORY_SHADER_BPERMUTE_HALF",
            "VICTORY_SHADER_QUAD_READ",
            "VICTORY_HELPER_OWN",
        ] {
            assert!(
                env!("VICTORY_SHADER_SWITCHES").split(',').any(|s| s == sw),
                "{sw} must be in VICTORY_SHADER_SWITCHES"
            );
        }
    }

    #[test]
    fn deriv_quads_switch_is_hashed_into_fingerprint() {
        assert!(
            env!("VICTORY_SHADER_SWITCHES").split(',').any(|s| s == "VICTORY_SHADER_DERIV_QUADS"),
            "VICTORY_SHADER_DERIV_QUADS must be in VICTORY_SHADER_SWITCHES"
        );
    }

    #[test]
    fn implicit_derivative_names() {
        for n in [
            "image_sample",
            "image_sample_o",
            "image_sample_cl",
            "image_sample_b",
            "image_sample_b_cl",
            "image_sample_c",
            "image_sample_c_o",
            "image_sample_c_b",
            "image_get_lod",
        ] {
            assert!(super::implicit_derivative(n), "{n} takes implicit derivatives");
        }
        for n in [
            "image_sample_l",
            "image_sample_lz",
            "image_sample_lz_o",
            "image_sample_c_lz",
            "image_sample_d",
            "image_sample_d_cl",
            "image_sample_cd",
            "image_sample_c_d_o",
            "image_gather4",
            "image_gather4_lz",
            "image_load",
            "buffer_load_dword",
        ] {
            assert!(!super::implicit_derivative(n), "{n} takes no implicit derivatives");
        }
    }

    #[test]
    fn derivative_blocks_need_rows_and_even_sides() {
        use super::derivative_blocks as b;
        assert_eq!(b([8, 4, 1], true), Some([8, 4, 1]));
        assert_eq!(b([4, 4, 2], true), Some([4, 4, 2]));
        assert_eq!(b([8, 8, 1], true), Some([8, 8, 1]));
        assert_eq!(b([8, 4, 1], false), None, "no implicit derivatives");
        assert_eq!(b([64, 1, 1], true), None, "one row keeps row order");
        assert_eq!(b([6, 3, 1], true), None, "odd height");
        assert_eq!(b([5, 4, 1], true), None, "odd width");
        assert_eq!(b([4, 1, 2], true), None, "one row per layer");
    }

    /// Two-by-two blocks: a bijection of the group, the inverse of TuxBox PR #325's
    /// lane formula, and quads whose lane partners (`quad_perm` [1,0,3,2] / [2,3,0,1])
    /// are the horizontal / vertical pixel neighbours.
    #[test]
    fn block_thread_is_the_two_by_two_layout() {
        for g in [[8u32, 4, 1], [4, 4, 2], [8, 8, 1], [16, 2, 1], [4, 8, 1], [32, 32, 1], [4, 4, 4]] {
            let n = g[0] * g[1] * g[2];
            let mut seen = std::collections::HashSet::new();
            for l in 0..n {
                let [x, y, z] = super::block_thread(l, g);
                assert!(x < g[0] && y < g[1] && z < g[2], "{g:?} lane {l} -> {x},{y},{z}");
                assert!(seen.insert((x, y, z)), "{g:?}: lane {l} repeats {x},{y},{z}");
                let tux = ((z * (g[1] / 2) + y / 2) * (g[0] / 2) + x / 2) * 4 + (y & 1) * 2 + (x & 1);
                assert_eq!(tux, l, "{g:?}: TuxBox numbers {x},{y},{z} as {tux}, not {l}");
                let [hx, hy, hz] = super::block_thread(l ^ 1, g);
                assert_eq!((hx ^ 1, hy, hz), (x, y, z), "horizontal partner");
                let [vx, vy, vz] = super::block_thread(l ^ 2, g);
                assert_eq!((vx, vy ^ 1, vz), (x, y, z), "vertical partner");
            }
        }
        assert_eq!(
            (0..4).map(|l| super::block_thread(l, [8, 4, 1])).collect::<Vec<_>>(),
            vec![[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]
        );
        assert_eq!(super::block_thread(4, [8, 4, 1]), [2, 0, 0]);
        assert_eq!(super::block_thread(16, [8, 4, 1]), [0, 2, 0]);
    }

    /// The switch leaves a compute program without implicit derivatives as it was,
    /// thread ids read with lane code included.
    #[test]
    fn deriv_quads_leaves_programs_without_derivatives_alone() {
        let words = [
            0xD765_0001u32,
            0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
            0x4A04_0300, // v_add_nc_u32 v2, v0, v1
            0x7E00_0502, // v_readfirstlane_b32 s0, v2
            S_ENDPGM,
        ];
        let lower_cs = |on: bool| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: false,
                vgprs: 8,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [8, 4, 1] }),
                code,
            };
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let prev = super::TEST_HOST_WAVE.replace(Some(32));
            let r = crate::emit::with_shader_deriv_quads(on, || {
                lower(&Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: vec![],
                    outputs: vec![],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
            });
            super::TEST_HOST_WAVE.set(prev);
            r
        };
        match (lower_cs(false), lower_cs(true)) {
            (Ok(off), Ok(on)) => assert_eq!(off.dxil, on.dxil),
            (off, on) => assert_eq!(off.is_ok(), on.is_ok(), "same outcome either way"),
        }
    }

    #[test]
    fn ds_bpermute_half_wave_across_host_modes() {
        let lower_cs = |words: &[u32], wave64: bool, host_wave: u32, paired: bool, on: bool| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64,
                vgprs: 8,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 0,
                    threads: [if wave64 { 64 } else { 32 }, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, wave64, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let prev = super::TEST_HOST_WAVE.replace(Some(host_wave));
            let r = crate::emit::with_shader_bpermute_half(on, || {
                let run = || {
                    lower(&Parts {
                        native: &native,
                        p: &p,
                        st: &st,
                        io: &io,
                        res: &res,
                        inputs: vec![],
                        outputs: vec![],
                        prims: vec![],
                        mesh_stride: 0,
                        ieee_mode: false,
                    })
                };
                if paired {
                    super::with_paired_lanes(run)
                } else {
                    run()
                }
            });
            super::TEST_HOST_WAVE.set(prev);
            r
        };

        // 1) Pure ds_bpermute_b32 in wave64 (no v0 read): on a 32-lane host,
        //    OFF keeps wave_size=64 (classified as half-crossing); ON lowers to
        //    two exact 32-lane waves without needing waveGetLaneIndex.
        //    On a 64-lane host, ON emits waveGetLaneIndex (for `lane & 32`) + ballot.
        let basic = [
            0x7E02_02FFu32,
            0x0000_0104, // v_mov_b32 v1, 0x104
            0x7E04_0285, // v_mov_b32 v2, 5
            0xDACC_000C,
            0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
            0x7E00_0503, // v_readfirstlane_b32 s0, v3
            0xBF07_8000, // s_cmp_lg_u32 s0, 0
            0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
            0xBE83_0380, // s_mov_b32 s3, 0
            S_ENDPGM,
        ];
        assert!(
            matches!(
                lower_cs(&basic, true, 32, false, false),
                Err(crate::ShaderError::Unsupported {
                    what: "a lane permute across two host waves",
                    ..
                })
            ),
            "legacy treats ds_bpermute as crossing halves and refuses two-wave exchange"
        );
        let on32 = lower_cs(&basic, true, 32, false, true).unwrap();
        assert_eq!(on32.wave_size, Some(32), "RDNA2 §10.4.4 ds_bpermute stays in 32-lane halves");
        assert_eq!(on32.inspect.wave_read_lane_at_calls, 1);
        assert_eq!(on32.inspect.wave_active_ballot_calls, 1);
        assert_eq!(on32.inspect.wave_get_lane_index_calls, 0);

        let off64 = lower_cs(&basic, true, 64, false, false).unwrap();
        let on64 = lower_cs(&basic, true, 64, false, true).unwrap();
        assert_eq!(off64.wave_size, Some(64));
        assert_eq!(on64.wave_size, Some(64));
        assert_eq!(off64.inspect.wave_get_lane_index_calls, 0);
        assert_eq!(on64.inspect.wave_get_lane_index_calls, 1, "wave64 host adds `lane & 32` half base");
        assert_eq!(on64.inspect.wave_active_ballot_calls, 1);
        assert_ne!(off64.dxil, on64.dxil);

        // 2) Paired wave64 on 32-lane host with distinct lo/hi source indices and data
        //    both kept live via ds_write_b32: OFF routes ds_bpermute through paired_cross
        //    (4 waveReadLaneAt crossing lo/hi halves); ON runs each 32-lane half
        //    independently (2 waveReadLaneAt + waveActiveBallot).
        let varying = [
            0x4A04_00FFu32,
            0x0000_4000, // v_add_nc_u32 v2, 0x4000, v0 (distinct lo vs hi data)
            0x2C08_0085, // v_lshrrev_b32 v4, 5, v0 (0 for lo, 1 for hi)
            0x4A02_0104, // v_add_nc_u32 v1, v4, v0 (distinct lo vs hi lane&31)
            0x3402_0282, // v_lshlrev_b32 v1, 2, v1
            0xDACC_000C,
            0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
            0x340A_0082, // v_lshlrev_b32 v5, 2, v0
            0xD834_0000,
            0x0000_0305, // ds_write_b32 v5, v3 (keeps both lo & hi live)
            S_ENDPGM,
        ];
        let lower_cs_lds = |words: &[u32], paired: bool, on: bool| {
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 8,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 15,
                    threads: [64, 1, 1],
                }),
                code,
            };
            let p = ir::build(&native.code, true, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let prev = super::TEST_HOST_WAVE.replace(Some(32));
            let r = crate::emit::with_shader_bpermute_half(on, || {
                let run = || {
                    lower(&Parts {
                        native: &native,
                        p: &p,
                        st: &st,
                        io: &io,
                        res: &res,
                        inputs: vec![],
                        outputs: vec![],
                        prims: vec![],
                        mesh_stride: 0,
                        ieee_mode: false,
                    })
                };
                if paired {
                    super::with_paired_lanes(run)
                } else {
                    run()
                }
            });
            super::TEST_HOST_WAVE.set(prev);
            r.unwrap()
        };
        let pair_off = lower_cs_lds(&varying, true, false);
        let pair_on = lower_cs_lds(&varying, true, true);
        assert_eq!(pair_off.inspect.wave_read_lane_at_calls, 4);
        assert_eq!(pair_on.inspect.wave_read_lane_at_calls, 2);
        assert!(pair_on.inspect.wave_active_ballot_calls >= 1);
        assert_ne!(pair_off.dxil, pair_on.dxil);

        // 3) Wave64 with another half-crossing op (`v_readlane_b32`) + `ds_bpermute_b32`
        //    in two-wave-32 `exchange` mode: OFF fails with "a lane permute across two
        //    host waves"; ON succeeds because ds_bpermute stays within each host wave.
        let with_exchange = [
            0x7E02_02FFu32,
            0x0000_0104, // v_mov_b32 v1, 0x104
            0x7E04_0285, // v_mov_b32 v2, 5
            0xD760_0001,
            0x0001_0102, // v_readlane_b32 s1, v2, 0 (forces two-wave exchange)
            0xDACC_000C,
            0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
            0x4A06_0601, // v_add_nc_u32 v3, s1, v3
            0x7E00_0503, // v_readfirstlane_b32 s0, v3
            0xBF07_8000, // s_cmp_lg_u32 s0, 0
            0xBF85_0001,
            0xBE83_0380,
            S_ENDPGM,
        ];
        assert!(
            matches!(
                lower_cs(&with_exchange, true, 32, false, false),
                Err(crate::ShaderError::Unsupported {
                    what: "a lane permute across two host waves",
                    ..
                })
            ),
            "legacy refuses ds_bpermute in two-wave exchange mode"
        );
        let ex_on = lower_cs(&with_exchange, true, 32, false, true).unwrap();
        assert_eq!(ex_on.wave_size, Some(32));
        assert_eq!(ex_on.inspect.wave_active_ballot_calls, 1);

        // 4) Wave32 divergent branch (`s_cbranch_execz`): ON checks source-lane
        //    EXEC via `waveActiveBallot` so reads from inactive lanes yield 0.
        let divergent = [
            0x4A04_00FFu32,
            0x0000_3000, // v_add_nc_u32 v2, 0x3000, v0
            0x4A02_0088, // v_add_nc_u32 v1, 8, v0
            0x3402_0282, // v_lshlrev_b32 v1, 2, v1
            0x7D88_0090, // v_cmp_gt_u32 vcc_lo, 16, v0
            0xBE94_3C6A, // s_and_saveexec_b32 s20, vcc_lo
            0xBF88_0002, // s_cbranch_execz +2
            0xDACC_0000,
            0x0300_0201, // ds_bpermute_b32 v3, v1, v2
            0xBEFE_0314, // s_mov_b32 exec_lo, s20
            0x7E00_0503, // v_readfirstlane_b32 s0, v3
            0xBF07_8000,
            0xBF85_0001,
            0xBE83_0380,
            S_ENDPGM,
        ];
        let div_off = lower_cs(&divergent, false, 32, false, false).unwrap();
        let div_on = lower_cs(&divergent, false, 32, false, true).unwrap();
        assert_eq!(div_off.inspect.wave_active_ballot_calls, 0);
        assert_eq!(div_on.inspect.wave_active_ballot_calls, 1);
    }

    #[test]
    fn pixel_quad_read_lowers_swaps_broadcast_identity_and_general() {
        let lower_ps = |words: &[u32], on: bool| {
            let native = NativeProgram {
                stage: HwStage::Ps,
                wave64: false,
                vgprs: 8,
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
            let target = super::SigElement {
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
            let p = ir::build(&native.code, false, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            crate::emit::with_shader_quad_read(on, || {
                lower(&Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: vec![],
                    outputs: vec![target],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
                .unwrap()
            })
        };

        // Six chained quad-local reads in a pixel shader (distinct source VGPR each
        // so opt::REUSE cannot CSE across sites):
        //   v1: DPP quad_perm:[1,0,3,2] on v0 (X swap -> quadOp 0)
        //   v2: ds_swizzle QUAD_PERM [2,3,0,1] on v1 (Y swap -> quadOp 1)
        //   v3: ds_swizzle BITMASK_PERM xor=3 and=0x1f on v2 (diagonal -> quadOp 2)
        //   v4: DPP quad_perm:[0,0,0,0] on v3 (broadcast -> 1 quadReadLaneAt)
        //   v5: DPP quad_perm:[0,1,2,3] on v4 (identity -> 0 quad ops)
        //   v6: DPP quad_perm:[0,0,3,1] on v5 (general -> 4 quadReadLaneAt via quad_pick)
        let all_patterns = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_02FA,
            0xFF00_B100, // v1 = quad_perm:[1,0,3,2] of v0
            0xD8D4_804E,
            0x0200_0001, // v2 = ds_swizzle QUAD_PERM [2,3,0,1] of v1
            0xD8D4_0C1F,
            0x0300_0002, // v3 = ds_swizzle BITMASK xor=3 and=0x1f ([3,2,1,0]) of v2
            0x7E08_02FA,
            0xFF00_0003, // v4 = quad_perm:[0,0,0,0] of v3
            0x7E0A_02FA,
            0xFF00_E404, // v5 = quad_perm:[0,1,2,3] of v4
            0x7E0C_02FA,
            0xFF00_7005, // v6 = quad_perm:[0,0,3,1] of v5
            0x0602_0501, // v_add_f32 v1, v1, v2
            0x0604_0903, // v_add_f32 v2, v3, v4
            0x0606_0D05, // v_add_f32 v3, v5, v6
            0xF800_180F,
            0x0003_0201, // exp mrt0 v1, v2, v3, v0 done vm
            S_ENDPGM,
        ];
        let off = lower_ps(&all_patterns, false);
        let on = lower_ps(&all_patterns, true);
        assert_eq!(off.inspect.quad_reads, 0);
        assert_eq!(off.inspect.quad_op_calls, 0);
        assert_eq!(off.inspect.quad_read_lane_at_calls, 24);
        assert_eq!(on.inspect.quad_reads, 6);
        assert_eq!(on.inspect.quad_op_calls, 3, "X, Y, diagonal swaps each take one quadOp");
        assert_eq!(
            on.inspect.quad_read_lane_at_calls, 5,
            "1 broadcast + 4 general fallback; 0 for identity"
        );
        assert!(on.wave_ops);
        assert!(
            on.dxil.len() < off.dxil.len(),
            "quad_read should shrink DXIL ({} -> {} bytes)",
            off.dxil.len(),
            on.dxil.len()
        );

        // Pure X/Y swap + broadcast PS must not even emit waveGetLaneIndex.
        let pure_swaps = [
            0x7E00_02F2u32, // v_mov_b32 v0, 1.0
            0x7E02_02FA,
            0xFF00_B100, // v1 = quad_perm:[1,0,3,2]
            0xD8D4_804E,
            0x0200_0000, // v2 = ds_swizzle [2,3,0,1]
            0x7E06_02FA,
            0xFF00_0000, // v3 = quad_perm:[0,0,0,0]
            0xF800_180F,
            0x0003_0201, // exp mrt0 v1, v2, v3, v0 done vm
            S_ENDPGM,
        ];
        let pure_on = lower_ps(&pure_swaps, true);
        assert_eq!(pure_on.inspect.quad_reads, 3);
        assert_eq!(pure_on.inspect.quad_op_calls, 2);
        assert_eq!(pure_on.inspect.quad_read_lane_at_calls, 1);
        assert_eq!(
            pure_on.inspect.wave_get_lane_index_calls, 0,
            "pure quad swaps/broadcasts need no waveGetLaneIndex"
        );

        // Compute shaders keep waveReadLaneAt even with VICTORY_SHADER_QUAD_READ=1.
        let cs_quad = [
            0x7E02_02FAu32,
            0xFF00_B100, // v_mov_b32_dpp v1, v0 quad_perm:[1,0,3,2]
            0x7E00_0501, // v_readfirstlane_b32 s0, v1
            0xBF07_8000,
            0xBF85_0001,
            0xBE83_0380,
            S_ENDPGM,
        ];
        let cs_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code: cs_quad.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let cp = ir::build(&cs_native.code, false, 4).unwrap();
        let cst = structure::structure(&cp).unwrap();
        let cres = resource::track(&cp, &cs_native.layout, cs_native.stage, Some(&cst)).unwrap();
        let cio = io::raise(&cp, &cs_native).unwrap();
        let cs_on = crate::emit::with_shader_quad_read(true, || {
            lower(&Parts {
                native: &cs_native,
                p: &cp,
                st: &cst,
                io: &cio,
                res: &cres,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap()
        });
        assert_eq!(cs_on.inspect.quad_reads, 0);
        assert_eq!(cs_on.inspect.quad_op_calls, 0);
        assert_eq!(cs_on.inspect.wave_read_lane_at_calls, 1);
    }

    #[test]
    fn first_lane_with_helper_lanes_respects_pixel_stage_and_switch() {
        // Pixel shader with genuinely varying SV_Position.xy (v0, v1 via input_addr = 3 << 8)
        // exercising both unguarded and guarded non-waterfall v_readfirstlane_b32.
        let ps_words = [
            0x7E00_0500u32, // v_readfirstlane_b32 s0, v0 (unguarded)
            0x7D84_0085,    // v_cmp_eq_u32 vcc_lo, 5, v0
            0xBE94_3C6A,    // s_and_saveexec_b32 s20, vcc_lo (guarded, no branch)
            0x7E02_0501,    // v_readfirstlane_b32 s1, v1 (guarded)
            0xBEFE_0314,    // s_mov_b32 exec_lo, s20
            0x4A04_0200,    // v_add_nc_u32 v2, s0, v1
            0x4A06_0401,    // v_add_nc_u32 v3, s1, v2
            0xF800_180F,
            0x0302_0100,    // exp mrt0 v0, v1, v2, v3 done vm
            S_ENDPGM,
        ];
        let ps_native = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Ps {
                inputs: vec![],
                input_addr: 3 << 8,
                db_shader_control: 0,
                patches: vec![],
            },
            code: ps_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let pos_in = super::SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 3,
            half: false,
        };
        let target = super::SigElement {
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
        let pp = ir::build(&ps_native.code, false, 8).unwrap();
        let pst = structure::structure(&pp).unwrap();
        let pres = resource::track(&pp, &ps_native.layout, ps_native.stage, Some(&pst)).unwrap();
        let pio = io::raise(&pp, &ps_native).unwrap();
        let run_ps = |helper_own: bool| {
            crate::emit::with_shader_helper_own(helper_own, || {
                lower(&Parts {
                    native: &ps_native,
                    p: &pp,
                    st: &pst,
                    io: &pio,
                    res: &pres,
                    inputs: vec![pos_in.clone()],
                    outputs: vec![target.clone()],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
                .unwrap()
            })
        };
        let ps_on = run_ps(true);
        let ps_off = run_ps(false);
        // opt::REUSE deduplicates identical isHelperLane calls in the same block.
        assert_eq!(
            ps_on.inspect.is_helper_lane_calls, 1,
            "VICTORY_HELPER_OWN=1 emits isHelperLane in PS (CSE'd within block)"
        );
        assert_eq!(
            ps_off.inspect.is_helper_lane_calls, 0,
            "VICTORY_HELPER_OWN=0 omits isHelperLane in PS"
        );
        assert_eq!(ps_on.inspect.wave_read_lane_first_calls, 2);
        assert_eq!(ps_on.inspect.wave_active_ballot_calls, 1);
        assert_eq!(ps_off.inspect.wave_read_lane_first_calls, 2);
        assert_eq!(ps_off.inspect.wave_active_ballot_calls, 1);
        assert_ne!(ps_on.dxil, ps_off.dxil);

        // Guarded-only PS v_readfirstlane_b32 also emits isHelperLane when enabled.
        let ps_guarded = [
            0x7D84_0085u32, // v_cmp_eq_u32 vcc_lo, 5, v0
            0xBE94_3C6A,    // s_and_saveexec_b32 s20, vcc_lo
            0x7E02_0501,    // v_readfirstlane_b32 s1, v1 (guarded)
            0xBEFE_0314,    // s_mov_b32 exec_lo, s20
            0x4A04_0201,    // v_add_nc_u32 v2, s1, v1
            0xF800_180F,
            0x0202_0100,    // exp mrt0 v0, v1, v2, v2 done vm
            S_ENDPGM,
        ];
        let g_native = NativeProgram {
            code: ps_guarded.iter().flat_map(|w| w.to_le_bytes()).collect(),
            ..ps_native.clone()
        };
        let gp = ir::build(&g_native.code, false, 8).unwrap();
        let gst = structure::structure(&gp).unwrap();
        let gres = resource::track(&gp, &g_native.layout, g_native.stage, Some(&gst)).unwrap();
        let gio = io::raise(&gp, &g_native).unwrap();
        let g_on = crate::emit::with_shader_helper_own(true, || {
            lower(&Parts {
                native: &g_native,
                p: &gp,
                st: &gst,
                io: &gio,
                res: &gres,
                inputs: vec![pos_in.clone()],
                outputs: vec![target.clone()],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap()
        });
        assert_eq!(g_on.inspect.is_helper_lane_calls, 1);
        assert_eq!(g_on.inspect.wave_active_ballot_calls, 1);

        // Compute shader must never emit isHelperLane even when VICTORY_HELPER_OWN=1.
        let cs_words = [
            0x7E00_0500u32, // v_readfirstlane_b32 s0, v0
            0xBF07_8000,
            0xBF85_0001,
            0xBE83_0380,
            S_ENDPGM,
        ];
        let cs_native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [32, 1, 1],
            }),
            code: cs_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let cp = ir::build(&cs_native.code, false, 4).unwrap();
        let cst = structure::structure(&cp).unwrap();
        let cres = resource::track(&cp, &cs_native.layout, cs_native.stage, Some(&cst)).unwrap();
        let cio = io::raise(&cp, &cs_native).unwrap();
        let cs_on = crate::emit::with_shader_helper_own(true, || {
            lower(&Parts {
                native: &cs_native,
                p: &cp,
                st: &cst,
                io: &cio,
                res: &cres,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
            .unwrap()
        });
        assert_eq!(
            cs_on.inspect.is_helper_lane_calls, 0,
            "isHelperLane is pixel-stage only"
        );
    }

    #[test]
    fn lds_flags_switch_and_flag_region_lowering() {
        let switches = env!("VICTORY_SHADER_SWITCHES");
        assert!(
            switches.contains("VICTORY_LDS_FLAGS"),
            "missing VICTORY_LDS_FLAGS in {switches}"
        );
        assert!(
            !crate::emit::shader_lds_flags(),
            "VICTORY_LDS_FLAGS must default off"
        );

        let build_flag_cs = |extra_write: Option<u32>, leak: bool, read_offset: u16| -> Vec<u32> {
            let mut w = Vec::new();
            w.push(0x7E02_0280); // v_mov_b32 v1, 0 (flag address)
            w.push(0x7E04_0281); // v_mov_b32 v2, 1 (flag constant)
            if let Some(k) = extra_write {
                assert!(k <= 64);
                w.push(0x7E08_0280 | k); // v_mov_b32 v4, k
            }
            w.push(0x7D88_0090); // v_cmp_gt_u32 vcc, 16, v0 (lanes 0..15 enter)
            w.push(0xBE8C_246A); // s_and_saveexec_b64 s[12:13], vcc
            let outer_br = w.len();
            w.push(0xBF88_0000); // s_cbranch_execz -> outer_join

            // Lane-branch region: read flag, branch if 0, raise flag to constant 1.
            w.push(0xD8D8_0000 | u32::from(read_offset));
            w.push(0x0300_0001); // ds_read_b32 v3, v1 offset:read_offset
            w.push(0x7D84_0680); // v_cmp_eq_u32 vcc, 0, v3
            w.push(0xBE8E_246A); // s_and_saveexec_b64 s[14:15], vcc
            let inner_br = w.len();
            w.push(0xBF88_0000); // s_cbranch_execz -> inner_join
            w.push(0xD834_0000);
            w.push(0x0000_0201); // ds_write_b32 v1, v2
            if extra_write.is_some() {
                w.push(0xD834_0000);
                w.push(0x0000_0401); // ds_write_b32 v1, v4
            }
            let inner_join = w.len();
            w[inner_br] = 0xBF88_0000 | ((inner_join - inner_br - 1) as u32 & 0xFFFF);
            w.push(0xBEFE_040E); // s_mov_b64 exec, s[14:15]

            let outer_join = w.len();
            w[outer_br] = 0xBF88_0000 | ((outer_join - outer_br - 1) as u32 & 0xFFFF);
            w.push(0xBEFE_040C); // s_mov_b64 exec, s[12:13]
            w.push(0xBF8A_0000); // s_barrier
            w.push(0xD8D8_0000);
            w.push(0x0500_0001); // ds_read_b32 v5, v1
            if leak {
                // Use v3 (written inside the lane-branch region) after leaving it.
                w.push(0x4A0A_0B03); // v_add_nc_u32 v5, v3, v5
            }
            w.push(0x7E00_0505); // v_readfirstlane_b32 s0, v5
            w.push(0xBF07_8000); // s_cmp_lg_u32 s0, 0
            w.push(0xBF85_0001);
            w.push(0xBE83_0380);
            w.push(S_ENDPGM);
            w
        };

        let run = |words: &[u32], flags_on: bool| {
            let native = NativeProgram {
                stage: HwStage::Cs,
                wave64: true,
                vgprs: 8,
                layout: vec![],
                used: vec![],
                io: StageIo::Cs(ComputeIo {
                    rsrc2: 1 << 15,
                    threads: [64, 1, 1],
                }),
                code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let p = ir::build(&native.code, true, native.vgprs).unwrap();
            let st = structure::structure(&p).unwrap();
            let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
            let io = io::raise(&p, &native).unwrap();
            let prev = super::TEST_HOST_WAVE.replace(Some(32));
            let r = crate::emit::with_shader_lds_flags(flags_on, || {
                lower(&Parts {
                    native: &native,
                    p: &p,
                    st: &st,
                    io: &io,
                    res: &res,
                    inputs: vec![],
                    outputs: vec![],
                    prims: vec![],
                    mesh_stride: 0,
                    ieee_mode: false,
                })
                .unwrap()
            });
            super::TEST_HOST_WAVE.set(prev);
            r
        };

        // 1) Pure flag-raise region: OFF keeps 64-lane wave; ON splits into exact 32-lane waves.
        let valid = build_flag_cs(None, false, 0);
        assert_eq!(run(&valid, false).wave_size, Some(64));
        assert_eq!(run(&valid, true).wave_size, Some(32));

        // 2) Same constant written twice (1 and 1) is still a flag region.
        let same_k = build_flag_cs(Some(1), false, 0);
        assert_eq!(run(&same_k, true).wave_size, Some(32));

        // 3) Two distinct written constants (1 and 2): rejected even when ON.
        let two_k = build_flag_cs(Some(2), false, 0);
        assert_eq!(run(&two_k, true).wave_size, Some(64));

        // 4) Live-out VGPR written inside the region: rejected even when ON.
        let leaked = build_flag_cs(None, true, 0);
        assert_eq!(run(&leaked, true).wave_size, Some(64));

        // 5) Unaligned LDS byte offset overlapping dword 0: rejected even when ON.
        let unaligned = build_flag_cs(None, false, 2);
        assert_eq!(run(&unaligned, true).wave_size, Some(64));
    }
}
