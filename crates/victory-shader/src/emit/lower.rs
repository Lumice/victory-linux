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

/// More of the emitter's methods, in child modules only to keep each file
/// under the repository's file size limit.
mod operands;
mod scalar;
mod vector;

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
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program in host waves of 32: the LDS dword counting the console threads
    /// handed to host waves (`wave_base`), and the base made in the entry block.
    halves: Option<u32>,
    wave_base: Option<V>,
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
    /// The paired form ([`with_paired_lanes`]): what the lowering keeps per lane for the other
    /// console lane of this thread, and whether the lane being lowered is the upper one (its
    /// console lane the host lane plus 32).
    twin: Option<Box<LaneState>>,
    upper: bool,
    /// The paired form: whether the last LDS access of the IR block being lowered wrote (none
    /// at its start), for the fences between accesses ([`Self::paired_inst`]).
    lds_last: Option<bool>,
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
                if (u16::from(reg)..u16::from(reg) + u16::from(dwords.max(1))).contains(&u16::from(x)))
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
            console_lanes = insts().any(|i| {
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
                                    if s.lds_dwords + 10 * waves + 1 <= 8192 {
                                        exchange_mode = ExchangeMode::PingPongPair;
                                        s.lds_dwords += 10 * waves;
                                    } else if s.lds_dwords + 4 * waves + 1 <= 8192 {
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
        Lower {
            s,
            x,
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
            clane: None,
            pair: None,
            halves,
            wave_base: None,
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
            twin: paired.then(Box::default),
            upper: false,
            lds_last: None,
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
        if self.halves.is_some() || self.twin.is_some() {
            let f = self.console_thread();
            self.s.flags |= flags::WAVE_OPS;
            let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
            return Val::I32(match c {
                0 => self.s.m.bin(e, Bin::URem, f, xk),
                1 => {
                    let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                    self.s.m.bin(e, Bin::URem, t, yk)
                }
                _ => self.s.m.bin(e, Bin::UDiv, f, xy),
            });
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
        let (xk, yk, xy) = (self.s.m.i32(x), self.s.m.i32(y), self.s.m.i32(x * y));
        Val::I32(match c {
            0 => self.s.m.bin(e, Bin::URem, f, xk),
            1 => {
                let t = self.s.m.bin(e, Bin::UDiv, f, xk);
                self.s.m.bin(e, Bin::URem, t, yk)
            }
            _ => self.s.m.bin(e, Bin::UDiv, f, xy),
        })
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
                let v = inst.read(Reg::V(reg + k)).ok_or("an unread operand")?;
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
        let guard = self.guard(b, i)?;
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
                let (mode, void) = (self.s.m.i32(8), self.s.t.void);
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
                    for k in 0..=255u8.saturating_sub(sreg) {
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
                for k in 0..=255u8.saturating_sub(dreg) {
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
                // shortcut: a source lane with EXEC clear is read as the host
                // gives it (the console keeps vdst unless op_sel's fetch
                // inactive bit is set).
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
                int(self, r)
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
                let (mine, any) = self.first_lane(a, guard);
                // two host waves that exchange: the console's first lane may be in the other
                // one, unless every lane holds the same value
                let alike = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => {
                        inst.read(Reg::V(reg)).is_some_and(|x| self.uniform.contains(&x))
                    }
                    _ => true,
                };
                let halves = self.exchange.as_ref().is_some_and(|e| !e.1) && !self.local;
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
