//! Indirect execution's arguments, bounded before the GPU reads them. The
//! title's own compute passes write most of them; a pass we drop or
//! translate wrongly leaves whatever the memory held, and a draw of four
//! billion vertices or a dispatch past the host's limits runs until the
//! host resets the display driver. So active records are copied and clamped
//! on the GPU into a device-local scratch buffer, just before execution, by a
//! compute shader of ours (HLSL compiled by the system's compiler; a 5.1
//! shader with its root signature inside), leaving the title's argument and
//! count buffers untouched.
//!
//! The scratch buffer is left readable as indirect arguments after a clamp
//! and stays so until the next clamp into it, which moves it straight back
//! to unordered access; it goes back to the common state once, when the
//! list closes. The executions that read it record no barrier of their
//! own, so draws that read records clamped together (`crate::draw`'s
//! windows) follow each other with nothing between them. Before, each
//! execution was followed by a move of the scratch buffer back to the
//! common state, which drivers may treat as a full wait.
//!
//! When a count buffer is given, threads at or past `min(max, count)` return
//! immediately without charging the list's budget or reading uninitialized
//! tail slots. Each list has a budget (2^27 vertex instances or threads,
//! groups counted as 64 threads, mesh groups as 128): active records past it
//! run empty, saturating without 32-bit wraparound so a list of thousands of
//! garbage records cannot run for seconds either.
//!
//! shortcut: the bounds (2^24 vertices, 2^26 vertex instances, 65,535
//! groups per dimension and 2^20 per dispatch, one-dimensional mesh
//! dispatches, the budget) cut legitimate work beyond them; raise them if
//! the title needs more.

use windows::Win32::Graphics::Direct3D::Dxc::*;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;

use crate::host::{HostList, host, transition};

const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=7, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) {
    uint kind;
    uint stride;
    uint records;
    uint args_offset;
    // Bit 0: a count buffer bounds the records. Bit 1: the records are a
    // window clamped ahead of their draws: one that asks for more than can
    // run is left empty and costs nothing. Bit 2: the records are gathered
    // (`gather`): record i lies in the source where word i of the table
    // behind `count_buf` says (from `count_offset` on), and goes to slot i.
    // Bit 3: dispatch records spread across z past 65,535 groups in x
    // (`crate::draw`'s spread command signature): record i goes to byte
    // 20 * i as [row, asked x, x, y, z], row 0 when not spread.
    // Bit 4 (16), with bit 2: the table's first word is the number of
    // records (`record_segment`: the CPU adds records while the list is
    // recorded), and the offsets follow it.
    uint has_count;
    uint count_offset;
    // The first record this dispatch clamps: the caller dispatches one group
    // per 64 records (see `record_clamp_as`), so a chunk's charges land in
    // lane order rather than in whatever order the groups ran in.
    uint base;
};
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
// The list's work so far (vertex instances, threads): past the budget,
// records run empty.
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
// The vertices or indices an instance from which a draw record runs empty.
static const uint MOST_DRAW = 1u << 23;
// Groups of one dispatch; more run empty.
static const uint GROUPS = 1u << 20;
// Each active record charges the budget once, saturating without 32-bit
// wraparound. A compare and swap per record, 64 threads racing for one
// word, costs a round for each record of a window, and in memory the CPU
// maps (where the budget was, and is with
// VICTORY_INDIRECT_CARD_BUDGET=0) every atomic crosses the bus on a card of
// its own. Charging a group's whole chunk from one thread instead looked
// cheaper but made the fit depend on the order groups happened to run in,
// which no barrier orders: see the note where the records charge.
groupshared uint largest_asked;
groupshared uint all_asked;
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint eff_count = records;
    bool ahead = (has_count & 2u) != 0;
    if ((has_count & 1u) != 0) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    bool counted_table = (has_count & 16u) != 0;
    if (counted_table) {
        eff_count = min(eff_count, count_buf.Load(count_offset));
    }
    // The record this thread clamps: the caller runs one group per 64
    // records, and `base` says which 64.
    uint index = base + gi;
    // Threads past the records take part in the group's charge (cost 0)
    // and store nothing.
    bool active = index < eff_count;
    uint src_at = args_offset + index * stride;
    // (A branch, not a select: without the bit the view behind `count_buf`
    // is a count of four bytes, or the source itself, and is not read here.)
    [branch]
    if (active && (has_count & 4u) != 0) {
        src_at = count_buf.Load(count_offset + (counted_table ? 4u : 0u) + index * 4u);
    }
    uint dst_at = index * stride;
    bool spread = (has_count & 8u) != 0;
    uint row = 0;
    uint asked_x = 0;
    if (spread) {
        dst_at = index * 20u;
    }
    uint cost = 0;
    uint asked = 0;
    uint2 draw_counts = uint2(0, 0);
    uint3 groups = uint3(0, 0, 0);
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    if (active && kind <= 1) {
        // Draws: vertex or index count, then instances.
        uint2 want = src_args.Load2(src_at);
        if (ahead && (want.x > (1u << 24) || want.y > (1u << 24))) {
            want = uint2(0, 0);
        }
        uint count = min(want.x, 1u << 24);
        uint instances = min(want.y, (1u << 26) / max(count, 1u));
        cost = count * instances;
        // A record that asks for MOST_DRAW vertices or indices an instance
        // or more is no draw of the title's (no mesh of a console title has
        // 2.8 million triangles): it runs empty and charges nothing. Run
        // 206's window check found one list with 90 draws of 2^24 vertices
        // and one instance each. Clamped one draw at a time, the list's
        // budget lets eight of them run (2^27 in all) and empties the other
        // 82; served from a window, whose records are charged once however
        // often they are drawn, all 90 ran: 1.5 thousand million vertices
        // in one list, with windows on in the runs that lost the device
        // (201, 204).
        if (count >= MOST_DRAW) {
            count = 0;
            instances = 0;
            cost = 0;
        }
        draw_counts = uint2(count, instances);
    } else if (active && kind == 2) {
        uint3 raw = src_args.Load3(src_at);
        // Diagnostics: what the record asked for before the clamp (one
        // dispatch runs at most 65,535 groups a dimension; 4K full-screen
        // compute passes ask for 77,000 to 104,000+ in x). A record ahead of
        // its dispatch the title has not filled is not counted.
        asked = max(raw.x, max(raw.y, raw.z));
        if (ahead && asked > (1u << 24)) {
            asked = 0;
        }
        uint3 g;
        asked_x = raw.x;
        // Past 65,535 groups in x (one row): spread across z, the program
        // takes (x + z * row, y, 0) and leaves past `asked_x` (after
        // upstream VIctory pull request #2312).
        if (spread && raw.x > 65535u && raw.y >= 1u && raw.y <= 65535u && raw.z == 1u
            && !(ahead && raw.x > (1u << 24))) {
            uint rows = (raw.x - 1u) / 65535u + 1u;
            if (rows <= 65535u) {
                row = (raw.x - 1u) / rows + 1u;
                g = uint3(row, raw.y, rows);
            } else {
                g = min(raw, uint3(65535u, 65535u, 65535u));
            }
        } else {
            g = min(raw, uint3(65535u, 65535u, 65535u));
        }
        // x * y fits 32 bits; the whole count may not.
        if (g.z != 0 && g.x * g.y > GROUPS / g.z) {
            g = uint3(0, 0, 0);
        }
        cost = g.x * g.y * g.z * 64u;
        groups = g;
    } else if (active) {
        // Mesh dispatches: the console's are one-dimensional.
        uint3 g = src_args.Load3(src_at);
        // Ahead of its draw, a record over the most a dispatch runs is a
        // slot the title has not filled (the title leaves all
        // ones there): empty, and not counted below either.
        if (ahead && g.x > 65535u) {
            g = uint3(0, 0, 0);
        }
        asked = g.x;
        g = uint3(min(g.x, 65535u), min(g.y, 1u), min(g.z, 1u));
        cost = g.x * g.y * g.z * 128u;
        groups = g;
    }
    GroupMemoryBarrierWithGroupSync();
    if (active && kind >= 2) {
        // Diagnostics, in the budget buffer's next words (below): the
        // largest group count a mesh or compute record asked for, and the
        // groups asked in all.
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    // Every record charges the budget on its own, in lane order within the
    // group. The caller runs one group per 64 records with a barrier between
    // them, so the chunks also charge in lane order: without that, the
    // groups of one dispatch ran in no defined order and the scheduler
    // decided which records fitted (with 128 records WARP kept the second
    // chunk's first two and emptied the first chunk's, where lane order
    // keeps the first chunk's). None of a chunk's records touch the budget
    // for a chunk past a count buffer's count (an execution may ask for
    // thousands and count a few).
    bool over = false;
    if (active && cost > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = (BUDGET - before <= cost) ? BUDGET : (before + cost);
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        over = before >= BUDGET || BUDGET - before < cost;
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && kind >= 2) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (kind <= 1) {
        if (over) {
            draw_counts = uint2(0, 0);
        }
        dst_args.Store2(dst_at, draw_counts);
        for (uint off = 8; off < stride; off += 4) {
            dst_args.Store(dst_at + off, src_args.Load(src_at + off));
        }
    } else {
        if (over) {
            groups = uint3(0, 0, 0);
        }
        if (spread) {
            dst_args.Store2(dst_at, uint2(row, asked_x));
            dst_args.Store3(dst_at + 8u, groups);
        } else {
            dst_args.Store3(dst_at, groups);
            for (uint off = 12; off < stride; off += 4) {
                dst_args.Store(dst_at + off, src_args.Load(src_at + off));
            }
        }
    }
}
"#;

struct Clamp {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Clamp {}
// SAFETY: as above.
unsafe impl Sync for Clamp {}

fn clamp() -> Option<&'static Clamp> {
    static CLAMP: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    CLAMP
        .get_or_init(|| match make() {
            Ok(c) => Some(c),
            Err(e) => {
                tracing::warn!(error = %e, "no argument clamp: indirect execution dropped");
                None
            }
        })
        .as_ref()
}

fn make() -> windows::core::Result<Clamp> {
    let device = &host().ok_or_else(windows::core::Error::empty)?.device;
    make_for(device)
}

fn make_for(device: &ID3D12Device) -> windows::core::Result<Clamp> {
    make_from(device, SOURCE)
}

/// Compiles `source` as `cs_6_0` with DXC, loaded from `dxcompiler.dll`
/// beside the executable: Wine's d3dcompiler_47 rejects the clamp's
/// `InterlockedAdd` (E5005), and without a clamp every indirect draw is
/// dropped. From VIctory's tree.
pub(crate) fn dxc_compile(source: &str) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{Interface, w};
    type Create = unsafe extern "system" fn(
        *const windows::core::GUID,
        *const windows::core::GUID,
        *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT;
    // SAFETY: loading the compiler and calling its documented entry point
    // with out pointers of ours; the buffer and arguments outlive the calls.
    unsafe {
        let library = LoadLibraryW(w!("dxcompiler.dll"))?;
        let create: Create = std::mem::transmute(
            GetProcAddress(library, s!("DxcCreateInstance"))
                .ok_or_else(windows::core::Error::from_thread)?,
        );
        let mut raw = std::ptr::null_mut();
        create(&CLSID_DxcCompiler, &IDxcCompiler3::IID, &mut raw).ok()?;
        let compiler = IDxcCompiler3::from_raw(raw);
        let buffer = DxcBuffer {
            Ptr: source.as_ptr().cast(),
            Size: source.len(),
            Encoding: DXC_CP_UTF8.0,
        };
        let arguments: [windows::core::PCWSTR; 5] =
            [w!("-T"), w!("cs_6_0"), w!("-E"), w!("main"), w!("-O3")];
        let result: IDxcResult = compiler.Compile(&buffer, Some(&arguments), None)?;
        result.GetStatus()?.ok()?;
        let blob = result.GetResult()?;
        Ok(
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
                .to_vec(),
        )
    }
}

/// The clamp compiled from `source` (ours, or in the benchmark the one it
/// replaced).
fn make_from(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    let bytes: Vec<u8> = match compiled {
        Ok(()) => {
            let code = code.ok_or_else(windows::core::Error::empty)?;
            // SAFETY: the blob's own bytes, copied while `code` is alive.
            unsafe {
                std::slice::from_raw_parts(
                    code.GetBufferPointer().cast::<u8>(),
                    code.GetBufferSize(),
                )
                .to_vec()
            }
        }
        Err(e) => {
            if let Some(errors) = &errors {
                // SAFETY: the blob's own bytes, read while `errors` is alive.
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                tracing::warn!("argument clamp: {}", String::from_utf8_lossy(text).trim());
            }
            tracing::info!(error = %e, "the system compiler refused the clamp; trying DXC");
            dxc_compile(source)?
        }
    };
    // SAFETY: owned shader bytes; the root signature is inside the shader.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok(Clamp { root, pso })
    }
}

/// Minimum record byte stride for a supported PC indirect argument `kind`.
fn min_stride(kind: u32) -> Option<u32> {
    match kind {
        0 => Some(16),
        1 => Some(20),
        2 | 10 => Some(12),
        _ => None,
    }
}

/// Validates record alignment and returns the scratch byte size `stride * records`.
fn validate_layout(
    (kind, stride, records): (u32, u32, u32),
    src_offset: u64,
    count_offset: Option<u64>,
) -> Option<u64> {
    let min = min_stride(kind)?;
    if stride < min || !stride.is_multiple_of(4) || !src_offset.is_multiple_of(4) {
        return None;
    }
    if count_offset.is_some_and(|off| !off.is_multiple_of(4)) {
        return None;
    }
    let bytes = u64::from(stride).checked_mul(u64::from(records))?;
    (bytes <= u64::from(u32::MAX)).then_some(bytes)
}

/// Scratch byte size for `records`, accounting for the 20-byte `[row, asked_x, x, y, z]`
/// output layout when `spread` is active on dispatch records.
fn scratch_bytes(bytes: u64, records: u32, spread: bool) -> Option<u64> {
    if !spread {
        return Some(bytes);
    }
    let spread_bytes = 20u64.checked_mul(u64::from(records))?;
    let total = bytes.max(spread_bytes);
    (total <= u64::from(u32::MAX)).then_some(total)
}

/// Records, in `list`, the non-destructive clamp of up to `records` records of
/// `kind` (PC argument numbering) `stride` bytes apart from `src` (and bounded
/// by the 32-bit count in `count` when given) into a device-local scratch
/// buffer, at offset `0`. The scratch buffer is left in `INDIRECT_ARGUMENT`
/// until the next clamp into it: executions read it with no barrier of
/// their own. Replaces the list's compute root signature and pipeline
/// (callers bind theirs after). `None` if the clamp or alignment is not
/// available.
pub(crate) fn bound(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    spread: bool,
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, count.map(|(_, off)| off))?;
    let bytes = scratch_bytes(bytes, spec.2, spread)?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    count_clamp(0, spec.0);
    clamp_into(list, c, &dst, budget, src, count, spec, false, spread).then_some(dst)
}

/// [`bound`] for a window of records clamped ahead of the draws that will
/// read them (`crate::draw`'s windows; no count buffer). The records past
/// the ones the title filled are whatever the buffer holds, and each
/// record clamped charges the list's budget when it is clamped: a slot of
/// all ones, clamped to the most a mesh dispatch runs (65,535 groups),
/// charged a sixteenth of the budget, so sixteen of them emptied every
/// draw of the list after them (run 93: "the largest group count asked for
/// 4294967295", 43 to 153 such records a frame). Here a record that asks
/// for more than can run is left empty and charges nothing; a record
/// clamped alone is clamped and charged as before.
pub(crate) fn bound_ahead(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    spec: (u32, u32, u32),
) -> Option<ID3D12Resource> {
    let bytes = validate_layout(spec, src.1, None)?;
    let (c, budget, dst) = (clamp()?, list.budget()?, list.indirect_scratch(bytes)?);
    count_clamp(0, spec.0);
    clamp_into(list, c, &dst, budget, src, None, spec, true, false).then_some(dst)
}

/// [`record_clamp_as`] into `list`'s scratch buffer `dst`, from the state
/// the list left it in; afterwards the list knows it is readable as
/// indirect arguments.
#[allow(clippy::too_many_arguments)]
fn clamp_into(
    list: &HostList,
    c: &Clamp,
    dst: &ID3D12Resource,
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
    spread: bool,
) -> bool {
    let before = list.indirect_state(dst);
    let recorded = record_clamp_with(c, &list.list, Some(list), (dst, before), budget, src, count, spec, ahead, spread);
    if recorded {
        list.indirect_readable(dst);
    }
    recorded
}

/// Records the clamp into `dst`, which is in state `before` (common, or
/// indirect arguments after an earlier clamp into it), and leaves `dst` in
/// `INDIRECT_ARGUMENT`. `ahead`: the records are a window clamped ahead of
/// their draws ([`bound_ahead`]). False, with nothing recorded, if the
/// layout or the addresses do not fit the clamp.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(test), allow(dead_code))]
fn record_clamp_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
) -> bool {
    record_clamp_with(c, l, None, dst, budget, src, count, spec, ahead, false)
}

/// [`record_clamp_as`]; `spread`: dispatch records past 65,535 groups in x
/// are spread across z, every record written as [row, asked x, x, y, z]
/// (20 bytes) for `crate::draw`'s spread command signature.
#[allow(clippy::too_many_arguments)]
fn record_clamp_with(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    host: Option<&HostList>,
    dst: (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    src: (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    spec: (u32, u32, u32),
    ahead: bool,
    spread: bool,
) -> bool {
    record_clamp_inner(c, l, host, dst, budget, src, count, spec, ahead, spread, false)
}

/// Implementation of [`record_clamp_with`]; `force_waits` emits both global
/// UAV barriers even when `VICTORY_CLAMP_WAITS=0` (used by [`check_hit`] so
/// the verification clamp sees all prior shader writes and budget zeroes).
#[allow(clippy::too_many_arguments)]
fn record_clamp_inner(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    host: Option<&HostList>,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    (src, src_offset): (&ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    (kind, stride, records): (u32, u32, u32),
    ahead: bool,
    spread: bool,
    force_waits: bool,
) -> bool {
    let Some(bytes) = validate_layout(
        (kind, stride, records),
        src_offset,
        count.map(|(_, off)| off),
    ) else {
        return false;
    };
    if scratch_bytes(bytes, records, spread && kind == 2).is_none() {
        return false;
    }
    // SAFETY: live D3D12 buffer resources.
    let (src_base, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if !src_base.is_multiple_of(4) || !dst_gpu.is_multiple_of(4) || !budget.is_multiple_of(4) {
        return false;
    }
    let (src_gpu, args_offset) = match src_offset
        .checked_add(bytes)
        .filter(|&end| end <= u64::from(u32::MAX))
    {
        Some(_) => (src_base, src_offset as u32),
        None => {
            let Some(rebased) = src_base.checked_add(src_offset) else {
                return false;
            };
            (rebased, 0)
        }
    };
    let (count_gpu, has_count, count_offset) = match count {
        Some((buf, off)) => {
            // SAFETY: a live D3D12 buffer resource.
            let base = unsafe { buf.GetGPUVirtualAddress() };
            if !base.is_multiple_of(4) {
                return false;
            }
            match off.checked_add(4).filter(|&end| end <= u64::from(u32::MAX)) {
                Some(_) => (base, 1u32, off as u32),
                None => {
                    let Some(rebased) = base.checked_add(off) else {
                        return false;
                    };
                    (rebased, 1u32, 0u32)
                }
            }
        }
        None => (src_gpu, 0u32, 0u32),
    };
    let constants = [
        kind,
        stride,
        records,
        args_offset,
        has_count | (u32::from(ahead) << 1) | (u32::from(spread && kind == 2) << 3),
        count_offset,
        0,
    ];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // count, scratch destination, and budget buffers. `src` and `count` stay
    // in `COMMON` / `GENERIC_READ` via implicit buffer promotion while `dst`
    // transitions `before -> UNORDERED_ACCESS -> INDIRECT_ARGUMENT`. Moving
    // it out of `INDIRECT_ARGUMENT` orders this clamp's writes after every
    // earlier execution's reads of the scratch buffer; nothing else writes it.
    // Diagnostics: counted; `VICTORY_BARRIER_TEST=indirect` leaves the two
    // waits for every earlier shader write out (the state changes stay).
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    #[cfg(feature = "diagnostics")]
    let waits = force_waits || (crate::copystat::barrier_test() & 2 == 0 && clamp_waits());
    #[cfg(not(feature = "diagnostics"))]
    let waits = force_waits || clamp_waits();
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    let skip = usize::from(!waits);
    // The card meter's sample of clamps (`VICTORY_CARD_METER_CLAMPS`): a
    // timestamp before the first barrier and one after the second, nothing
    // else recorded differently.
    let timed = crate::cardmeter::clamp_begin(l);
    unsafe {
        // Earlier shader writes (the title's argument and count passes) first.
        l.ResourceBarrier(&first[skip..]);
        if records > 0 {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
            l.SetComputeRootShaderResourceView(1, src_gpu);
            l.SetComputeRootShaderResourceView(2, count_gpu);
            l.SetComputeRootUnorderedAccessView(3, dst_gpu);
            l.SetComputeRootUnorderedAccessView(4, budget);
            // One dispatch per 64 records, each after the last: a chunk's
            // records charge the budget in lane order, and the budget is one
            // word the chunks would otherwise race for. D3D12 runs the groups
            // of one dispatch in no defined order, so a single dispatch of
            // them charged in whatever order the scheduler picked: with 128
            // records WARP kept the second chunk's first two and emptied the
            // first chunk's, where lane order keeps the first chunk's. The
            // barrier between the dispatches is what makes it lane order.
            // `chunk[6]` is the chunk's first record.
            let mut offset: u32 = 0;
            while offset < records {
                let mut chunk = constants;
                chunk[6] = offset;
                l.SetComputeRoot32BitConstants(0, 7, chunk.as_ptr().cast(), 0);
                l.Dispatch(1, 1, 1);
                offset += 64;
                if offset < records {
                    l.ResourceBarrier(&[uav_barrier()]);
                }
            }
        }
        l.ResourceBarrier(&second[skip..]);
    }
    match host {
        Some(list) => {
            if waits {
                list.clear_uav_dirty();
            } else if records > 0 && segment_sync().uses_precise_writes() {
                // Under `VICTORY_CLAMP_WAITS=0`, our inline clamp wrote
                // `dst_args` and `budget` via UAV without a trailing global
                // UAV barrier.
                list.note_uav_write(crate::segment_hazard::WriteFlags::RUNTIME_PASS);
            }
            list.end_meter_deferred(timed);
        }
        None => crate::cardmeter::end(l, timed),
    }
    true
}

/// Whether each clamp waits for every earlier shader write before it and
/// after it (`VICTORY_CLAMP_WAITS=0` leaves those two global waits out; on
/// by default). The scratch buffer's own state changes stay.
fn clamp_waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CLAMP_WAITS").is_none_or(|v| v != "0"))
}

/// The most records of one argument buffer gathered for a list
/// ([`gather`]): a multiple of the clamp's 64 threads a group, so that the
/// threads past the last record read inside the table.
pub(crate) const GATHER_MOST: u32 = 4096;
/// The widest record gathered: its slot in the scratch buffer.
pub(crate) const GATHER_STRIDE: u32 = 32;

/// The records of one argument buffer that a list's draws read, to be
/// clamped in one pass before the list runs ([`gather`]): the buffer (a
/// host copy, and its number), the records' kind and stride, the scratch
/// buffer whose slot `i` holds record `i` clamped, and the table of the
/// records' offsets in the buffer (upload memory of the list).
pub(crate) struct GatherSet {
    pub(crate) src: ID3D12Resource,
    pub(crate) src_id: u64,
    pub(crate) kind: u32,
    pub(crate) stride: u32,
    pub(crate) scratch: ID3D12Resource,
    table_gpu: u64,
    table: usize,
    /// A record's offset in the buffer, and its slot.
    slots: std::collections::HashMap<u32, u32>,
}

// SAFETY: D3D12 objects are free-threaded; the table is the list's own
// upload memory, written under the list's lock before the list is submitted.
unsafe impl Send for GatherSet {}

impl GatherSet {
    pub(crate) fn new(src: ID3D12Resource, src_id: u64, (kind, stride): (u32, u32), scratch: ID3D12Resource, (table_gpu, table): (u64, *mut u8)) -> Self {
        Self { src, src_id, kind, stride, scratch, table_gpu, table: table as usize, slots: Default::default() }
    }

    /// The records gathered so far.
    pub(crate) fn records(&self) -> u32 {
        self.slots.len() as u32
    }

    /// The slot of the record at `offset`: the one it has, or the next
    /// free one. None when the set is full.
    pub(crate) fn slot(&mut self, offset: u32) -> Option<u32> {
        if let Some(&slot) = self.slots.get(&offset) {
            return Some(slot);
        }
        let slot = self.slots.len() as u32;
        if slot >= GATHER_MOST {
            return None;
        }
        // SAFETY: the table holds `GATHER_MOST` words.
        unsafe { (self.table as *mut u32).add(slot as usize).write_volatile(offset) };
        self.slots.insert(offset, slot);
        Some(slot)
    }

    /// The scratch buffer `src`'s set uses, to keep for the list's next recording.
    pub(crate) fn into_scratch(self) -> ID3D12Resource {
        self.scratch
    }
}

/// Whether [`gather`] can take a record of `kind` and `stride` at `offset`
/// of a buffer at `src_gpu`: what [`record_gather_as`] asks of its
/// arguments, checked when the record is taken, because a record once
/// given a slot is drawn from the slot.
pub(crate) fn gatherable(src_gpu: u64, offset: u64, (kind, stride): (u32, u32)) -> Option<u32> {
    let min = min_stride(kind)?;
    if stride < min || stride > GATHER_STRIDE || !stride.is_multiple_of(4) || !offset.is_multiple_of(4) || !src_gpu.is_multiple_of(4) {
        return None;
    }
    u32::try_from(offset).ok().filter(|o| o.checked_add(stride).is_some())
}

/// For a single record of `kind` and `stride` at `offset` of the host copy
/// `src` (its number `src_id`) that a draw of `list` is about to read: a
/// slot in the list's scratch buffer for that argument buffer, which the
/// list's prelude fills with the record clamped, in one pass with all the
/// other records the list's draws read (`HostList::prelude`,
/// [`record_gathers`]). Nothing is recorded in the list. The scratch
/// buffer and the record's place in it; None if the list no longer
/// gathers (something in it may write arguments), the set is full, or the
/// record does not fit the clamp: the caller clamps it as before.
///
/// Why: the title keeps its mesh records scattered through one argument
/// buffer of about 100 MB (from one draw to the next 16 to 33,056 bytes
/// on, or back), so a window of records at one step cannot serve them, and
/// about 1,450 draws a frame each had a compute pass of ours in front of
/// them: the card left drawing for compute and came back, about nine
/// microseconds each (run 243, and the windows' own measurement).
///
/// Where a gathered indirect record's clamp pass lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GatherSource {
    /// Clamped in the list's prelude before any commands on the list run.
    Prelude,
    /// Clamped in a mid-list segment pass; `recorded` is `true` if the pass
    /// was just recorded here (re-binding compute root signature and PSO).
    Segment { recorded: bool },
}

/// Which batched clamp path [`check_hit`] is verifying against a fresh clamp.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CheckSource {
    Window = 0,
    Prelude = 1,
    Segment = 2,
}

impl CheckSource {
    fn from_tag(tag: u32) -> &'static str {
        match tag & 0xff {
            0 => "window",
            1 => "prelude",
            2 => "segment",
            _ => "unknown",
        }
    }
}

fn kind_name(kind: u32) -> &'static str {
    match kind {
        0 => "draw",
        1 => "indexed",
        2 => "dispatch",
        10 => "mesh",
        _ => "other",
    }
}

/// The third value: whether the record went to the prelude or a mid-list
/// segment pass (and whether a new segment pass was recorded here).
pub(crate) fn gather(
    list: &HostList,
    (src, src_id): (&ID3D12Resource, u64),
    src_span: (u64, u64, u64),
    offset: u64,
    spec: (u32, u32),
) -> Option<(ID3D12Resource, u64, GatherSource)> {
    clamp()?;
    // SAFETY: a live D3D12 buffer resource.
    let Some(offset) = gatherable(unsafe { src.GetGPUVirtualAddress() }, offset, spec) else {
        GATHER_NONE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return None;
    };
    list.gather_slot(src, src_id, src_span, offset, spec)
}

/// The kind number of an indirect dispatch in gathered records.
pub(crate) const DISPATCH_KIND: u32 = 2;
/// The records a segment's pass clamps at most ([`record_segment`]): one group
/// of the clamp, one dispatch.
pub(crate) const SEGMENT_PASS: u32 = 64;
/// The passes a list records at most in one recording: its buffer of slots
/// holds `SEGMENT_PASSES * SEGMENT_PASS` records of [`GATHER_STRIDE`] bytes
/// (256 KiB, made the first time the list records a segment). 128, up from
/// 64, for `VICTORY_CLAMP_BATCH`: one list of a gameplay frame records about
/// 60 passes once its dispatches take slots (a record past the last pass is
/// clamped alone, as before).
pub(crate) const SEGMENT_PASSES: u32 = 128;

fn parse_opt_in_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("alt") => 2,
        _ => 0,
    }
}

fn parse_inherit_mode(value: Option<&str>) -> Option<u8> {
    match value.map(str::trim) {
        Some("0") => Some(0),
        Some("1") => Some(1),
        Some("alt") => Some(2),
        _ => None,
    }
}

/// Whether open gather segments outlive dispatches until a title barrier,
/// pipeline sync, enhanced barrier group, or the next indirect draw
/// (`VICTORY_SEGMENTS_ACROSS=1`, opt-in, off by default; `alt`: twenty seconds
/// each, logged). Ported from fxceless-fork `62a8d51e` (after
/// avatarmanz/victory-nvidia `VICTORY_INDIRECT_BATCH=2`), with mid-list gather
/// segments and indirect-dispatch gathering enabled automatically whenever
/// `VICTORY_SEGMENTS_ACROSS` is active unless explicitly turned off.
pub(crate) fn segments_across() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| {
        let mode = parse_opt_in_mode(std::env::var("VICTORY_SEGMENTS_ACROSS").ok().as_deref());
        if mode == 1 {
            tracing::info!(
                "open gather segments outlive dispatches until a barrier, sync, or indirect draw (VICTORY_SEGMENTS_ACROSS=1)"
            );
        }
        mode
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "open segments outlive dispatches until a barrier (VICTORY_SEGMENTS_ACROSS=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a list that stopped gathering for its prelude gathers in mid-list
/// segments (`VICTORY_GATHER_SEGMENTS=1|alt|0`, default off; inherits
/// [`segments_across`] when unset).
pub(crate) fn gather_segments() -> bool {
    static MODE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    match *MODE
        .get_or_init(|| parse_inherit_mode(std::env::var("VICTORY_GATHER_SEGMENTS").ok().as_deref()))
    {
        Some(0) => false,
        Some(1) => true,
        Some(_) => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "records after a list stops gathering are gathered in segments (VICTORY_GATHER_SEGMENTS=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
        None => segments_across() || clamp_batch() != ClampBatch::Off,
    }
}

/// Whether an indirect dispatch's own record (one record, no count buffer, not
/// spread) takes a gathered slot in the prelude or in an open segment
/// (`VICTORY_GATHER_DISPATCHES=1|alt|0`, default off; inherits
/// [`segments_across`] when unset).
pub(crate) fn gather_dispatches() -> bool {
    static MODE: std::sync::OnceLock<Option<u8>> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| {
        parse_inherit_mode(std::env::var("VICTORY_GATHER_DISPATCHES").ok().as_deref())
    }) {
        Some(0) => false,
        Some(1) => true,
        Some(_) => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "indirect dispatches take gathered slots for their own record (VICTORY_GATHER_DISPATCHES=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
        None => segments_across() || clamp_batch() != ClampBatch::Off,
    }
}

/// How indirect records are batched into passes of the clamp
/// (`VICTORY_CLAMP_BATCH`, off by default).
///
/// Every clamp of one record is a pass of ours the card runs alone between
/// the title's work and the execution that reads the record. On the RTX
/// 3060 (`tests::bench_dispatch_clamp_cost`) one costs 3.7 microseconds
/// over the dispatch reading its record where the title wrote it, the same
/// as a pass that only copies the record (so the clamp's own work is not
/// the cost: the pass is), while a record clamped in a pass with others
/// costs 0.17. The 1080p cell of `ge-meeyao-gpucost-stats-timeline-r1` had
/// 422 to 427 clamps a frame at 10.1 microseconds each, about 4.3 ms; most
/// are of indirect dispatches, which never gathered.
///
/// - `1`: indirect dispatches take gathered slots as draws do (the list's
///   prelude, or a mid-list segment pass: [`gather_dispatches`],
///   [`gather_segments`]), and a dispatch or indirect dispatch whose
///   program cannot store to buffer memory (`crate::pipeline`'s `stores`,
///   from the console's machine code: no buffer, flat, global or scalar
///   store or atomic, and all of its code known) no longer ends the
///   prelude's gathering or an open segment. Nothing such a program does
///   reaches a buffer's host copy, so a record clamped before it holds what
///   it would hold after. A program that can store still ends both, after
///   its own record took a slot. Segments still end at every title
///   barrier, copy, clear, wait, sync and draw that stores.
/// - `across`: as `1`, and an open segment also outlives the title's
///   enhanced barrier groups. A segment's pass waits for every earlier
///   shader write before it runs (`record_segment`), and nothing that can
///   store has run since, so a group between it and a later record orders
///   nothing the record could depend on. Legacy barriers (aliasing among
///   them), syncs, waits and cuts still end it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClampBatch {
    Off,
    On,
    Across,
}

pub(crate) fn parse_clamp_batch(value: Option<&str>) -> ClampBatch {
    match value.map(str::trim) {
        Some("1") => ClampBatch::On,
        Some("across") => ClampBatch::Across,
        _ => ClampBatch::Off,
    }
}

/// [`ClampBatch`] from `VICTORY_CLAMP_BATCH`, read once.
pub(crate) fn clamp_batch() -> ClampBatch {
    static MODE: std::sync::OnceLock<ClampBatch> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_clamp_batch(std::env::var("VICTORY_CLAMP_BATCH").ok().as_deref());
        if mode != ClampBatch::Off {
            tracing::info!(
                ?mode,
                "indirect records batched into clamp passes: dispatches gather, programs that cannot store to buffers keep gathering open (VICTORY_CLAMP_BATCH)"
            );
        }
        mode
    })
}

/// Since the last line ([`take_clamp_counts`]): clamps of one execution's
/// records recorded where it runs, by kind (draw or indexed draw, dispatch,
/// mesh); records taken by the list's prelude, by kind (draw, dispatch,
/// mesh); records taken by mid-list segment passes, by kind; and the segment
/// passes recorded.
pub(crate) static CLAMP_COUNTS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// The [`CLAMP_COUNTS`] slot of a kind: draws 0, dispatches 1, mesh 2.
pub(crate) fn kind_slot(kind: u32) -> usize {
    match kind {
        0 | 1 => 0,
        DISPATCH_KIND => 1,
        _ => 2,
    }
}

/// Counts one more of [`CLAMP_COUNTS`]'s `group` (0 inline, 1 prelude,
/// 2 segment) for `kind`.
pub(crate) fn count_clamp(group: usize, kind: u32) {
    CLAMP_COUNTS[group * 3 + kind_slot(kind)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The line of [`CLAMP_COUNTS`] per frame over `frames`, and zeroes them.
pub(crate) fn take_clamp_counts(frames: f64) -> String {
    let c: Vec<f64> = CLAMP_COUNTS
        .iter()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames)
        .collect();
    format!(
        "indirect records per frame by where they were clamped (VICTORY_CLAMP_BATCH={:?}): {:.1} clamps where they run (draws {:.1}, dispatches {:.1}, mesh {:.1}); \
         taken by preludes: draws {:.1}, dispatches {:.1}, mesh {:.1}; taken by {:.1} segment passes: draws {:.1}, dispatches {:.1}, mesh {:.1}",
        clamp_batch(),
        c[0] + c[1] + c[2],
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[9],
        c[6],
        c[7],
        c[8],
    )
}

/// Since the start, with [`gather_segments`]: records taken by segments'
/// passes, the passes recorded, and records that found no room (all
/// [`SEGMENT_PASSES`] used, or no clamp/buffer) and were clamped alone.
pub(crate) static SEGMENT_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Records, in `l`, a segment's pass ([`gather_segments`]): up to
/// [`SEGMENT_PASS`] records of `kind` and `stride` from `src`, record `i` at
/// the byte offset that word `i + 1` of the table at `table_gpu` names, as
/// many as its word 0 says when the list runs; stored clamped at
/// `at + i * stride` of `dst` (in state `before`), which is left in
/// `INDIRECT_ARGUMENT`; charged to the budget word at `budget`.
///
/// Always emits a UAV barrier before the pass (even when
/// `VICTORY_CLAMP_WAITS=0`) so earlier title compute writes to `src` and
/// earlier clamp atomics to `budget` are visible before clamping, and emits
/// both a UAV barrier (for `budget` visibility to any later clamp) and
/// `UNORDERED_ACCESS -> INDIRECT_ARGUMENT` on `dst` afterwards so every
/// subsequent indirect draw/dispatch reads the clamped records safely.
/// Replaces the list's compute root signature and pipeline.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_segment(
    l: &ID3D12GraphicsCommandList,
    host: Option<&HostList>,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    at: u64,
    budget: u64,
    src: &ID3D12Resource,
    table_gpu: u64,
    spec: (u32, u32),
) -> bool {
    let Some(c) = clamp() else {
        return false;
    };
    record_segment_with(c, l, host, (dst, before), at, budget, src, table_gpu, spec)
}

/// [`record_segment`] with the clamp `c`.
#[allow(clippy::too_many_arguments)]
fn record_segment_with(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    host: Option<&HostList>,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    at: u64,
    budget: u64,
    src: &ID3D12Resource,
    table_gpu: u64,
    (kind, stride): (u32, u32),
) -> bool {
    // SAFETY: live D3D12 buffer resources.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress() + at) };
    if gatherable(src_gpu, 0, (kind, stride)).is_none()
        || !dst_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
        || !table_gpu.is_multiple_of(4)
    {
        return false;
    }
    // Bit 2: gathered from the table; bit 4 (16): its first word is the count,
    // the offsets follow. Constant 6 (`base`) is 0 for a single 64-lane group.
    let constants = [kind, stride, SEGMENT_PASS, 0u32, 4u32 | 16u32, 0u32, 0u32];
    let first = [
        uav_barrier(),
        transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
    ];
    let second = [
        uav_barrier(),
        transition(
            dst,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::IndirectBounded, 1);
    let timed = crate::cardmeter::clamp_begin(l);
    // SAFETY: an open list; our root signature and pipeline; live source,
    // table (the list's upload memory), slot buffer and budget. Moving the
    // slot buffer out of `INDIRECT_ARGUMENT` orders this pass after the reads
    // of the slots earlier passes filled. Threads past the table's count
    // return at once and charge nothing.
    unsafe {
        l.ResourceBarrier(&first);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRoot32BitConstants(0, 7, constants.as_ptr().cast(), 0);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, table_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.SetComputeRootUnorderedAccessView(4, budget);
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&second);
    }
    match host {
        Some(list) => {
            list.clear_uav_dirty();
            list.end_meter_deferred(timed);
        }
        None => crate::cardmeter::end(l, timed),
    }
    true
}

/// Active `VICTORY_SEGMENT_SYNC` mode (`off` by default). Logged once at
/// host startup (`Host::create`) or first use.
pub(crate) fn segment_sync() -> crate::segment_hazard::SegmentSync {
    use crate::segment_hazard::{SegmentSync, parse_segment_sync};
    static MODE: std::sync::OnceLock<SegmentSync> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("VICTORY_SEGMENT_SYNC").ok();
        match parse_segment_sync(raw.as_deref()) {
            Ok(mode) => {
                tracing::info!(
                    mode = mode.as_str(),
                    "segment sync mode (VICTORY_SEGMENT_SYNC={})",
                    mode.as_str(),
                );
                mode
            }
            Err(bad) => {
                tracing::warn!(
                    value = bad,
                    "unknown VICTORY_SEGMENT_SYNC mode; defaulting to off"
                );
                SegmentSync::Off
            }
        }
    })
}

/// Emits a single global UAV barrier (`pResource = NULL`) on `l`.
pub(crate) fn emit_uav_barrier(l: &ID3D12GraphicsCommandList) {
    // SAFETY: an open list; global UAV barrier with null resource.
    unsafe { l.ResourceBarrier(&[uav_barrier()]) };
}

/// Emulates every GPU-visible command of an inline clamp except `Dispatch`:
/// pre-clamp `[uav_barrier, transition(scratch, INDIRECT_ARGUMENT -> UAV)]`,
/// compute root signature + clamp PSO bind, and post-clamp
/// `[uav_barrier, transition(scratch, UAV -> INDIRECT_ARGUMENT)]`.
/// Leaves `scratch` in `INDIRECT_ARGUMENT`; caller must reset `host_pipeline`
/// and `host_roots[1]`.
pub(crate) fn emit_segment_sync_full(l: &ID3D12GraphicsCommandList, scratch: &ID3D12Resource) {
    let first = [
        uav_barrier(),
        transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ),
    ];
    let second = [
        uav_barrier(),
        transition(
            scratch,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        ),
    ];
    // SAFETY: an open list; `scratch` is a live UAV-capable buffer currently in
    // `INDIRECT_ARGUMENT` (segment or prelude scratch), restored to
    // `INDIRECT_ARGUMENT`; `c.root` and `c.pso` are our live compute objects.
    unsafe {
        l.ResourceBarrier(&first);
        if let Some(c) = clamp() {
            l.SetComputeRootSignature(&c.root);
            l.SetPipelineState(&c.pso);
        }
        l.ResourceBarrier(&second);
    }
}

/// Since the last line: records that got no slot because they do not fit
/// the clamp, because their list had stopped gathering, because the list
/// gathers from too many buffers, because their set was full, because a
/// buffer could not be made.
pub(crate) static GATHER_NONE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Records the clamp of `records` gathered records into `dst`, which is in
/// state `before`, and leaves `dst` in `INDIRECT_ARGUMENT`: record `i` is
/// read at the offset word `i` of the table at `table_gpu` names, in the
/// buffer `src`, and stored clamped at `i * stride`. Charged to the budget
/// word at `budget` as records clamped one by one are. False, with nothing
/// recorded, if the layout or the addresses do not fit the clamp.
fn record_gather_as(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    src: &ID3D12Resource,
    table_gpu: u64,
    (kind, stride, records): (u32, u32, u32),
) -> bool {
    // SAFETY: live D3D12 buffer resources.
    let (src_gpu, dst_gpu) = unsafe { (src.GetGPUVirtualAddress(), dst.GetGPUVirtualAddress()) };
    if gatherable(src_gpu, 0, (kind, stride)).is_none()
        || records == 0
        || records > GATHER_MOST
        || !dst_gpu.is_multiple_of(4)
        || !budget.is_multiple_of(4)
        || !table_gpu.is_multiple_of(4)
    {
        return false;
    }
    let constants = [kind, stride, records, 0u32, 4u32, 0u32, 0u32];
    let first = [uav_barrier(), transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
    let second = [
        uav_barrier(),
        transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
    ];
    // SAFETY: an open list; our root signature and pipeline; live source,
    // table, scratch destination and budget buffers. The first wait puts
    // the pass behind every earlier shader write (the title's argument
    // passes of the lists before); the second puts the list's draws behind
    // the pass.
    unsafe {
        l.ResourceBarrier(&first);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        l.SetComputeRootShaderResourceView(1, src_gpu);
        l.SetComputeRootShaderResourceView(2, table_gpu);
        l.SetComputeRootUnorderedAccessView(3, dst_gpu);
        l.SetComputeRootUnorderedAccessView(4, budget);
        let mut offset: u32 = 0;
        while offset < records {
            let mut chunk = constants;
            chunk[6] = offset;
            l.SetComputeRoot32BitConstants(0, 7, chunk.as_ptr().cast(), 0);
            l.Dispatch(1, 1, 1);
            offset += 64;
            if offset < records {
                l.ResourceBarrier(&[uav_barrier()]);
            }
        }
        l.ResourceBarrier(&second);
    }
    true
}

/// Records, into a list's prelude `l`, the passes that fill the scratch
/// buffers of `sets` ([`gather`]), charged to the words of `budget`, which
/// is zeroed first (the gathered records have a budget of their own: the
/// list's own clamps zero and charge theirs inside the list, after this).
/// False if anything could not be recorded: the slots then hold no clamped
/// records and the list must not run.
pub(crate) fn record_gathers(l: &ID3D12GraphicsCommandList, sets: &[GatherSet], budget: &ID3D12Resource) -> bool {
    use windows::core::Interface;
    let (Some(c), Ok(l2)) = (clamp(), l.cast::<ID3D12GraphicsCommandList2>()) else {
        return false;
    };
    // SAFETY: a live buffer.
    let at = unsafe { budget.GetGPUVirtualAddress() };
    let zeros = [0u64, 4, 8].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + offset, Value: 0 });
    // SAFETY: an open list; the budget buffer is the list's own and common
    // between its runs.
    unsafe {
        l.ResourceBarrier(&[transition(budget, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        l2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
        l.ResourceBarrier(&[transition(budget, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
    }
    let mut all = true;
    for set in sets.iter().filter(|s| s.records() > 0) {
        all &= record_gather_as(c, l, (&set.scratch, D3D12_RESOURCE_STATE_COMMON), at, &set.src, set.table_gpu, (set.kind, set.stride, set.records()));
    }
    // SAFETY: as above.
    unsafe {
        l.ResourceBarrier(&[transition(budget, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
    }
    all
}

/// Sampling stride for verifying window, prelude, and segment clamps against a
/// fresh inline clamp (`VICTORY_INDIRECT_WINDOW_CHECK=1` checks every record;
/// `N > 1`, e.g. `64`, samples 1 in `N` records; `0` or unset disables).
pub(crate) fn window_check_stride() -> u64 {
    static STRIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| {
        let stride = crate::segment_hazard::parse_window_check_stride(
            std::env::var("VICTORY_INDIRECT_WINDOW_CHECK").ok().as_deref(),
        );
        if stride > 0 {
            tracing::info!(
                stride,
                "indirect clamp verification active (VICTORY_INDIRECT_WINDOW_CHECK={stride}: 1 in {stride} window/prelude/segment hits)"
            );
        }
        stride
    })
}

/// Whether this particular window/prelude/segment hit should run [`check_hit`].
pub(crate) fn window_check_sample() -> bool {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    crate::segment_hazard::should_sample_check(window_check_stride(), &COUNTER)
}

/// The compare of [`window_check`]: `words` dwords of the record a window or
/// gather/segment pass clamped (`t0`) against the same record clamped fresh
/// (`t1`). Counts the checks and the records that differ in `u0`, keeps the
/// first record that differs there (eight dwords of each plus `tag` at word
/// 18), and zeroes the fresh clamp's own budget (`u1`) for the next check.
const CHECK_SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Check : register(b0) {
    uint words;
    uint tag;
};
ByteAddressBuffer window_record : register(t0);
ByteAddressBuffer fresh_record : register(t1);
RWByteAddressBuffer results : register(u0);
RWByteAddressBuffer fresh_budget : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    bool same = true;
    for (uint i = 0; i < words; i++) {
        if (window_record.Load(4 * i) != fresh_record.Load(4 * i)) {
            same = false;
        }
    }
    uint was;
    results.InterlockedAdd(4, 1, was);
    if (!same) {
        uint before;
        results.InterlockedAdd(0, 1, before);
        if (before == 0) {
            for (uint k = 0; k < min(words, 8u); k++) {
                results.Store(8 + 4 * k, window_record.Load(4 * k));
                results.Store(40 + 4 * k, fresh_record.Load(4 * k));
            }
            results.Store(72, tag);
        }
    }
    fresh_budget.Store3(0, uint3(0, 0, 0));
}
"#;

fn compare() -> Option<&'static Clamp> {
    static COMPARE: std::sync::OnceLock<Option<Clamp>> = std::sync::OnceLock::new();
    COMPARE
        .get_or_init(|| {
            let device = &host()?.device;
            match make_from(device, CHECK_SOURCE) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "no window check");
                    None
                }
            }
        })
        .as_ref()
}

/// A list's buffers for [`window_check`]: the fresh clamps' records and
/// budget (the card's memory), and the results (memory the CPU maps:
/// records that differed, checks, then the first differing record as the
/// window/gather had it and as the fresh clamp made it, eight dwords each,
/// followed by the mismatch tag dword).
pub(crate) struct WindowCheck {
    args: ID3D12Resource,
    budget: ID3D12Resource,
    results: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 objects are free-threaded; the mapping is read only at
// submission, when the list's last run has finished.
unsafe impl Send for WindowCheck {}
// SAFETY: as above.
unsafe impl Sync for WindowCheck {}

impl WindowCheck {
    pub(crate) fn new() -> Option<WindowCheck> {
        let host = host()?;
        let (results, data) = host.shared_buffer(256)?;
        // SAFETY: the mapping holds 256 bytes; nothing runs yet.
        unsafe { std::ptr::write_bytes(data, 0, 256) };
        Some(WindowCheck {
            args: host.uav_buffer(64 << 10)?,
            budget: host.uav_buffer(256)?,
            results,
            data: data as usize,
        })
    }

    /// What the list's last run found, zeroed for the next: checks, records
    /// that differed, the first that did (as the window/gather had it, as the
    /// fresh clamp made it), and its `(kind << 8) | source` tag. Only between
    /// runs of the list.
    pub(crate) fn take(&self) -> (u32, u32, [u32; 8], [u32; 8], u32) {
        let words = self.data as *mut u32;
        // SAFETY: the list's own mapped words; its last run has finished.
        unsafe {
            let at = |k: usize| words.add(k).read_volatile();
            let window = std::array::from_fn(|k| at(2 + k));
            let fresh = std::array::from_fn(|k| at(10 + k));
            let tag = at(18);
            let found = (at(1), at(0), window, fresh, tag);
            std::ptr::write_bytes(words, 0, 19);
            found
        }
    }
}

/// Checks and differing records seen by [`window_check`] so far.
static CHECKED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`window_check`] for a draw or dispatch served from a window, prelude, or
/// segment pass: the record of `kind` at `src`, `step` bytes long, which the
/// batched clamp wrote into `scratch` at `at`, is clamped fresh (with forced
/// pre/post UAV barriers so `VICTORY_CLAMP_WAITS=0` cannot hide a write
/// hazard) into the list's check buffer and compared. Runs compute work of
/// ours, so the caller binds its pipeline again after it. False if nothing was
/// recorded.
pub(crate) fn check_hit(
    list: &HostList,
    src: (&ID3D12Resource, u64),
    (kind, step): (u32, u32),
    scratch: &ID3D12Resource,
    at: u64,
    ahead: bool,
    source: CheckSource,
) -> bool {
    const CHECK_USE: usize = usize::MAX - 0x78;
    let (Some(c), Some(cmp), Some(check)) = (clamp(), compare(), list.window_check()) else {
        return false;
    };
    if list.first_use(CHECK_USE) {
        // At this recording's submission: what the list's last run found.
        let data = check.data;
        let words = WindowCheck {
            args: check.args.clone(),
            budget: check.budget.clone(),
            results: check.results.clone(),
            data,
        };
        list.defer_host(move || {
            let (checked, differed, got, fresh, tag) = words.take();
            if checked == 0 {
                return;
            }
            use std::sync::atomic::Ordering::Relaxed;
            let prev = CHECKED[0].fetch_add(u64::from(checked), Relaxed);
            let total = prev + u64::from(checked);
            let bad = CHECKED[1].fetch_add(u64::from(differed), Relaxed) + u64::from(differed);
            if differed > 0 {
                tracing::warn!(
                    source = CheckSource::from_tag(tag),
                    kind = kind_name(tag >> 8),
                    differed,
                    checked,
                    total_checked = total,
                    total_differed = bad,
                    ?got,
                    ?fresh,
                    "window check: a batched indirect record differs from a fresh clamp of it"
                );
            }
            let report_every = if window_check_stride() > 1 { 1_000 } else { 10_000 };
            if prev == 0 || total / report_every != prev / report_every {
                tracing::info!(
                    checked = total,
                    differed = bad,
                    stride = window_check_stride(),
                    "window check"
                );
            }
        });
    }
    // SAFETY: live buffers.
    let (budget, results, fresh, window) = unsafe {
        (
            check.budget.GetGPUVirtualAddress(),
            check.results.GetGPUVirtualAddress(),
            check.args.GetGPUVirtualAddress(),
            scratch.GetGPUVirtualAddress() + at,
        )
    };
    // The record clamped fresh with forced UAV barriers, into the check's
    // buffer (common before and after every check).
    let common = D3D12_RESOURCE_STATE_COMMON;
    let spec = (kind, step, 1);
    if !record_clamp_inner(
        c,
        &list.list,
        None,
        (&check.args, common),
        budget,
        src,
        None,
        spec,
        ahead,
        false,
        true,
    ) {
        return false;
    }
    let args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    let constants = [step / 4, (kind << 8) | (source as u32)];
    // SAFETY: an open list; the compare's own root signature and pipeline;
    // the scratch buffer is readable as arguments (and stays so), the
    // check's buffer was left so by the clamp above.
    unsafe {
        list.list.ResourceBarrier(&[
            transition(scratch, args, D3D12_RESOURCE_STATES(args.0 | read.0)),
            transition(&check.args, args, read),
        ]);
        list.list.SetComputeRootSignature(&cmp.root);
        list.list.SetPipelineState(&cmp.pso);
        list.list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
        list.list.SetComputeRootShaderResourceView(1, window);
        list.list.SetComputeRootShaderResourceView(2, fresh);
        list.list.SetComputeRootUnorderedAccessView(3, results);
        list.list.SetComputeRootUnorderedAccessView(4, budget);
        list.list.Dispatch(1, 1, 1);
        list.list.ResourceBarrier(&[
            transition(scratch, D3D12_RESOURCE_STATES(args.0 | read.0), args),
            transition(&check.args, read, common),
        ]);
    }
    true
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::Interface;

    const WORKER_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer hits : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint prev;
    hits.InterlockedAdd(0, 1, prev);
}
"#;

    struct WarpHarness {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        clamp: Clamp,
        worker: Clamp,
    }

    impl WarpHarness {
        fn new() -> Option<Self> {
            // SAFETY: plain DXGI WARP query and D3D12 test harness setup.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                // `VICTORY_TEST_ADAPTER=first`: the first adapter instead
                // of WARP, which Wine has none of (and its own d3d12 none
                // on lavapipe either): with vkd3d-proton's d3d12 and
                // d3d12core beside the test exe and `VKD3D_FILTER_DEVICE_NAME`
                // naming a card, these tests run on that card. Off by
                // default: the tests skip without WARP.
                let adapter: IDXGIAdapter = if std::env::var_os("VICTORY_TEST_ADAPTER").is_some_and(|v| v == "first") {
                    factory.EnumAdapters(0).ok()?
                } else {
                    let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
                    let desc = adapter.cast::<IDXGIAdapter1>().ok()?.GetDesc1().ok()?;
                    if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
                        return None;
                    }
                    adapter
                };
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                let clamp = make_for(&device).expect("clamp shader must compile on WARP");
                let worker = compile_cs(&device, WORKER_CS).expect("worker shader must compile");
                Some(Self {
                    device,
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    clamp,
                    worker,
                })
            }
        }

        /// CPU-mapped L0 write-back buffer matching `Shadow`'s heap type.
        fn shared_buffer(&self, size: u64) -> (ID3D12Resource, *mut u8, u64) {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(4),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain buffer creation and persistent CPU mapping.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                buffer.Map(0, None, Some(&mut data)).unwrap();
                let gpu = buffer.GetGPUVirtualAddress();
                (buffer, data.cast(), gpu)
            }
        }

        /// Device-local `DEFAULT`-heap UAV scratch buffer.
        fn default_uav(&self, size: u64) -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size.max(64 << 10),
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain device-local buffer creation.
            unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        }

        fn signature(&self, kind: u32, stride: u32) -> ID3D12CommandSignature {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: stride,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: valid single-argument command signature description.
            unsafe {
                self.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        }

        fn submit_and_wait(&mut self) {
            self.submitted += 1;
            // SAFETY: closing, executing, waiting on fence, and resetting our list.
            unsafe {
                self.list.Close().unwrap();
                let cmd: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(cmd)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence
                    .SetEventOnCompletion(self.submitted, self.event)
                    .unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }
    }

    fn compile_cs(device: &ID3D12Device, source: &str) -> windows::core::Result<Clamp> {
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: source and entry names outlive `D3DCompile`.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                s!("worker"),
                None,
                None,
                s!("main"),
                s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(Clamp { root, pso })
        }
    }

    /// The compare of copies in the card's memory (`crate::host`), on the
    /// software adapter. Told 1 it flags the pieces whose bytes are not
    /// what was hashed last and leaves the hashes: a piece a shader changed
    /// and a later one changed back then looks untouched, which is right
    /// only if the piece was fetched after both. Told 2 (submissions sent
    /// ahead with the relay, whose pieces are fetched flight by flight) it
    /// stores the hash it made: each compare flags what changed since the
    /// compare before it, also a change back.
    #[test]
    fn warp_card_compare_stores_the_hash_it_made_when_told() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, crate::host::CARD_COMPARE).expect("the card compare must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES));
        let (_differs, differs_ptr, differs_gpu) = warp.shared_buffer(64);
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mapping holds `size` bytes.
        unsafe { std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size) };
        // One pass over the three pieces; what it left in `differs` (7s
        // where it stored nothing).
        let run = |warp: &mut WarpHarness, mode: u32| -> [u32; 3] {
            // SAFETY: our open list, live buffers, the compare's own root
            // signature; the mappings hold what is read and written.
            unsafe {
                for piece in 0..PIECES as usize {
                    differs_ptr.cast::<u32>().add(piece).write_volatile(7);
                }
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, 0, size as u32, PIECES, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                warp.list.Dispatch(PIECES, 1, 1);
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            [0, 1, 2].map(|piece| unsafe { differs_ptr.cast::<u32>().add(piece).read_volatile() })
        };
        let at = PIECE + 1234;
        // SAFETY (each): inside the mapping.
        let set = |value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // 0: the hashes are stored, nothing is flagged.
        assert_eq!(run(&mut warp, 0), [7, 7, 7]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // A change in the second piece: flagged, and with 1 flagged again
        // (the hash stays the old one).
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Changed back: with 1 the piece looks untouched.
        set(content[at]);
        assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        // With 2 the change is flagged once, and the hash is the new one.
        set(content[at] ^ 0x40);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Changed back: flagged, where 1 saw nothing.
        set(content[at]);
        assert_eq!(run(&mut warp, 2), [0, 1, 0]);
        assert_eq!(run(&mut warp, 2), [0, 0, 0]);
        // Every lane's slice is hashed: first byte of piece 0 (lane 0),
        // last byte of piece 2 (lane 63), and swapping two 16-byte blocks
        // across lanes in piece 1 must all be detected.
        for &(offset, expected) in &[
            (0usize, [1, 0, 0]),
            (PIECE * 3 - 1, [0, 0, 1]),
            (63 * 16 + 7, [1, 0, 0]),
        ] {
            // SAFETY: offset is inside the mapped buffer.
            unsafe { now_ptr.add(offset).write_volatile(content[offset] ^ 0x01) };
            assert_eq!(run(&mut warp, 1), expected);
            // SAFETY: restore original byte.
            unsafe { now_ptr.add(offset).write_volatile(content[offset]) };
            assert_eq!(run(&mut warp, 1), [0, 0, 0]);
        }
        // Swap lane 0's first 16 bytes with lane 1's first 16 bytes in piece 1.
        // SAFETY: both 16-byte blocks are inside piece 1 of the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE + 16..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 16);
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 16].as_ptr(), now_ptr.add(PIECE + 16), 16);
        }
        assert_eq!(run(&mut warp, 1), [0, 1, 0]);
        // Restore piece 1, then flip the sign bit of the first u32 in both
        // lane 0's and lane 32's final 16-byte loads of piece 0 (offsets
        // 64,512 and 65,024). The asymmetric reduction must not let the pair
        // cancel out.
        // SAFETY: all offsets are inside the mapped buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(content[PIECE..PIECE + 32].as_ptr(), now_ptr.add(PIECE), 32);
            now_ptr.add(64_512 + 3).write_volatile(content[64_512 + 3] ^ 0x80);
            now_ptr.add(65_024 + 3).write_volatile(content[65_024 + 3] ^ 0x80);
        }
        assert_eq!(run(&mut warp, 1), [1, 0, 0]);
    }

    /// The fetch inside flights (`crate::host::CARD_FETCH`), on the software
    /// adapter, in one list behind the compare as `Host::card_before`
    /// records it: each flagged piece takes a ticket and, while it is
    /// within the slots of the lowest ticket in the air, its bytes go to
    /// its slot; an unflagged piece's entry says so; a ticket past the
    /// slots is written but copies nothing.
    #[test]
    fn warp_card_fetch_copies_flagged_pieces_to_their_slots() {
        use crate::host::{CARD_COMPARE, CARD_FETCH, INFLIGHT_NONE, INFLIGHT_SLOT};
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        let compare = compile_cs(&warp.device, CARD_COMPARE).expect("the card compare must compile on WARP");
        let fetch = compile_cs(&warp.device, CARD_FETCH).expect("the card fetch must compile on WARP");
        const PIECE: usize = 64 << 10;
        const PIECES: u32 = 3;
        // The copy starts 40 bytes into its piece 0: piece 0 is short, the
        // others straddle title pieces and start off a multiple of 16.
        const SKEW: u32 = 40;
        let size = PIECE * PIECES as usize;
        let (_now, now_ptr, now_gpu) = warp.shared_buffer(size as u64);
        let (_hashes, _, hashes_gpu) = warp.shared_buffer(16 * u64::from(PIECES + 1));
        let (_differs, _, differs_gpu) = warp.shared_buffer(64);
        let (_table, table_ptr, table_gpu) = warp.shared_buffer(4 + 64);
        let slots = 1u32;
        let (_fetched, fetched_ptr, fetched_gpu) = warp.shared_buffer(INFLIGHT_SLOT * u64::from(slots));
        let content: Vec<u8> = (0..size).map(|i| (i * 31 + i / 251) as u8).collect();
        // SAFETY: the mappings hold what is written.
        unsafe {
            std::ptr::copy_nonoverlapping(content.as_ptr(), now_ptr, size);
            table_ptr.cast::<u32>().write_volatile(0);
        }
        let pieces = PIECES + 1;
        let run = |warp: &mut WarpHarness, mode: u32, landed: u32| -> Vec<u32> {
            // SAFETY: our open list, live buffers, the shaders' own root
            // signatures; the mappings hold what is read and written.
            unsafe {
                warp.list.SetComputeRootSignature(&compare.root);
                warp.list.SetPipelineState(&compare.pso);
                let constants = [0u32, SKEW, size as u32, pieces, 0, mode];
                warp.list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                warp.list.SetComputeRootUnorderedAccessView(2, hashes_gpu);
                warp.list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                warp.list.Dispatch(pieces, 1, 1);
                if mode == 2 {
                    warp.list.ResourceBarrier(&[uav_barrier()]);
                    warp.list.SetComputeRootSignature(&fetch.root);
                    warp.list.SetPipelineState(&fetch.pso);
                    // Two groups for four pieces: the loop over pieces.
                    let constants = [0u32, SKEW, size as u32, pieces, 0, landed, slots, 2];
                    warp.list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                    warp.list.SetComputeRootShaderResourceView(1, now_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(2, differs_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(3, table_gpu);
                    warp.list.SetComputeRootUnorderedAccessView(4, fetched_gpu);
                    warp.list.Dispatch(2, 1, 1);
                }
            }
            warp.submit_and_wait();
            // SAFETY: as above.
            (0..=pieces as usize).map(|i| unsafe { table_ptr.cast::<u32>().add(i).read_volatile() }).collect()
        };
        // SAFETY (each): inside the mapping of the copy.
        let set = |at: usize, value: u8| unsafe { now_ptr.add(at).write_volatile(value) };
        // SAFETY (each): the slot's mapping holds `INFLIGHT_SLOT` bytes.
        let slot = |len: usize| unsafe { std::slice::from_raw_parts(fetched_ptr, len).to_vec() };
        run(&mut warp, 0, 0);
        // Piece 2 of the copy (title piece 2: bytes 2 * 64 KiB - 40 on), its
        // slot from the multiple of 16 below to the one above its end.
        let from = 2 * PIECE - SKEW as usize;
        let widened = from & !15;
        assert_ne!(widened, from);
        set(from + 100, content[from + 100] ^ 0x40);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table, [1, INFLIGHT_NONE, INFLIGHT_NONE, 0, INFLIGHT_NONE]);
        let mut wanted = content[widened..widened + INFLIGHT_SLOT as usize].to_vec();
        wanted[from + 100 - widened] ^= 0x40;
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted, "piece 2 in slot 0");
        // Two pieces flagged with one slot, ticket 0 not landed: tickets 1
        // and 2 get none and the slot keeps what it held.
        set(5, content[5] ^ 1);
        set(PIECE + 7, content[PIECE + 7] ^ 1);
        let table = run(&mut warp, 2, 0);
        assert_eq!(table[0], 3);
        let mut tickets = [table[1], table[2]];
        tickets.sort_unstable();
        assert_eq!(tickets, [1, 2]);
        assert_eq!(&table[3..], [INFLIGHT_NONE, INFLIGHT_NONE]);
        assert_eq!(slot(INFLIGHT_SLOT as usize), wanted);
        // Every ticket up to 2 landed: the next one, 3, gets slot 0. Piece
        // 0 starts at the copy's start.
        set(9, content[9] ^ 2);
        let table = run(&mut warp, 2, 3);
        assert_eq!(table, [4, 3, INFLIGHT_NONE, INFLIGHT_NONE, INFLIGHT_NONE]);
        let mut piece0 = content[..PIECE - SKEW as usize].to_vec();
        piece0[5] ^= 1;
        piece0[9] ^= 2;
        assert_eq!(slot(PIECE - SKEW as usize), piece0);
    }

    /// The clamp compiles with the system's compiler and the host takes it.
    #[test]
    fn argument_clamp_builds() {
        if super::host().is_none() {
            return; // no host GPU here
        }
        assert!(super::clamp().is_some());
    }

    #[test]
    fn rejects_unaligned_or_undersized_layouts() {
        assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
        assert_eq!(validate_layout((1, 20, 4), 64, Some(128)), Some(80));
        assert_eq!(validate_layout((2, 12, 0), 0, Some(0)), Some(0));
        assert_eq!(validate_layout((10, 16, 2), 8, None), Some(32));
        // Undersized strides for each kind.
        assert_eq!(validate_layout((0, 12, 1), 0, None), None);
        assert_eq!(validate_layout((1, 16, 1), 0, None), None);
        assert_eq!(validate_layout((2, 8, 1), 0, None), None);
        assert_eq!(validate_layout((10, 8, 1), 0, None), None);
        // Unknown kind.
        assert_eq!(validate_layout((3, 16, 1), 0, None), None);
        // Unaligned stride, source offset, or count offset.
        assert_eq!(validate_layout((0, 18, 1), 0, None), None);
        assert_eq!(validate_layout((0, 16, 1), 2, None), None);
        assert_eq!(validate_layout((0, 16, 1), 0, Some(6)), None);
        // Total byte size exceeding 32-bit ByteAddressBuffer indexing.
        assert_eq!(validate_layout((1, 20, u32::MAX), 0, None), None);
        assert_eq!(scratch_bytes(12 * 3, 3, false), Some(36));
        assert_eq!(scratch_bytes(12 * 3, 3, true), Some(60));
        assert_eq!(scratch_bytes(24 * 3, 3, true), Some(72));
        assert_eq!(scratch_bytes(12, u32::MAX, true), None);
    }

    #[test]
    fn segments_across_toggle_defaults_off_and_inherits() {
        assert_eq!(parse_opt_in_mode(None), 0);
        assert_eq!(parse_opt_in_mode(Some("")), 0);
        assert_eq!(parse_opt_in_mode(Some("0")), 0);
        assert_eq!(parse_opt_in_mode(Some("1")), 1);
        assert_eq!(parse_opt_in_mode(Some(" 1 ")), 1);
        assert_eq!(parse_opt_in_mode(Some("alt")), 2);

        assert_eq!(parse_inherit_mode(None), None);
        assert_eq!(parse_inherit_mode(Some("")), None);
        assert_eq!(parse_inherit_mode(Some("0")), Some(0));
        assert_eq!(parse_inherit_mode(Some("1")), Some(1));
        assert_eq!(parse_inherit_mode(Some("alt")), Some(2));
    }

    /// Dispatch records spread across z (bit 3, `crate::draw`'s spread
    /// signature): every record is written as [row, asked x, x, y, z], 20
    /// bytes apart; one over 65,535 groups in x with z 1 is spread (115,200
    /// -> rows of 57,600, two of them), one within the limit is not (row 0).
    /// (After upstream VIctory pull request #2312 / fxceless 06702fe8.)
    #[test]
    fn warp_spread_records_split_large_x_and_keep_small_unspread() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        let records: [[u32; 3]; 3] = [[115_200, 1, 1], [100, 2, 1], [65_537, 1, 1]];
        let (src_buf, src_ptr, _) = warp.shared_buffer(256);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(256);
        let dst_buf = warp.default_uav(256);
        // SAFETY: buffers mapped with the capacities above.
        unsafe {
            for (i, r) in records.iter().enumerate() {
                for (w, v) in r.iter().enumerate() {
                    (src_ptr as *mut u32).add(i * 3 + w).write_volatile(*v);
                }
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(readback_ptr, 0, 256);
        }
        assert!(record_clamp_with(
            &warp.clamp,
            &warp.list,
            None,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_DISPATCH, STRIDE, records.len() as u32),
            false,
            true,
        ));
        // SAFETY: open command list; the clamp left `dst_buf` in `INDIRECT_ARGUMENT`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, 60);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; a mapped buffer.
        let out: Vec<u32> =
            unsafe { std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), 15).to_vec() };
        assert_eq!(&out[0..5], &[57_600, 115_200, 57_600, 1, 2], "115,200 x 1 x 1: spread");
        assert_eq!(&out[5..10], &[0, 100, 100, 2, 1], "100 x 2 x 1: not spread");
        assert_eq!(&out[10..15], &[32_769, 65_537, 32_769, 1, 2], "65,537 x 1 x 1: spread");
    }

    /// WARP D3D12 execution test proving:
    /// (a) `countBuffer` with a small count (`3`) and `4,093` garbage tail slots
    ///     (`max = 4096`) does NOT blow `BUDGET` or zero valid dispatches in
    ///     this or subsequent `ExecuteIndirect` calls in the same list,
    /// (b) `src_args` (and `count_buf`) are NOT mutated in-place, and
    /// (c) full `stride` bytes (`stride = 24` > `12`) are copied for active
    ///     records into `dst_args` at offset `0`.
    #[test]
    fn warp_count_buffer_ignores_garbage_tail_and_preserves_source() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 24; // 6 dwords: 3 dispatch group counts + 3 extra payload dwords
        const MAX: u32 = 4096;
        const ARGS_OFFSET: usize = 64; // non-zero offset with sentinel prefix
        const COUNT_OFFSET_1: usize = 128;
        const COUNT_OFFSET_2: usize = 192;

        let src_bytes = ARGS_OFFSET + (STRIDE as usize) * (MAX as usize) + 64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(src_bytes as u64);
        let (count_buf, count_ptr, _) = warp.shared_buffer(512);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer((STRIDE * 8) as u64);
        let dst_buf = warp.default_uav(u64::from(STRIDE) * u64::from(MAX));
        let sig = warp.signature(KIND_DISPATCH, STRIDE);

        // Fill the entire source buffer with non-zero sentinel bytes, then
        // populate 3 valid records at `ARGS_OFFSET` and 4,093 huge garbage
        // records in `3..MAX` that would exhaust `BUDGET` ~2,000x over if read.
        let mut initial_src = vec![0xA5u8; src_bytes];
        let write_record = |buf: &mut [u8], idx: usize, words: [u32; 6]| {
            let base = ARGS_OFFSET + idx * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                buf[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        };
        write_record(
            &mut initial_src,
            0,
            [3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666],
        );
        write_record(
            &mut initial_src,
            1,
            [5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC],
        );
        // Record 2 exceeds 65,535 in X -> clamped to (65535, 1, 1).
        write_record(
            &mut initial_src,
            2,
            [100_000, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567],
        );
        for slot in 3..MAX as usize {
            // Each garbage slot would clamp to 65535 * 16 * 1 = 1,048,560 groups
            // (`cost = 67,107,840 ~= BUDGET / 2`), exhausting `BUDGET` immediately!
            write_record(
                &mut initial_src,
                slot,
                [0xFFFF_FFFF, 16, 1, 0xDEAD_BEEF, 0xBAD0_C0DE, slot as u32],
            );
        }

        // Second indirect call's source records (at offset 0 of a second buffer,
        // or later in `count_buf`): put 2 active records + garbage tail in a
        // second range to run back-to-back in the SAME command list.
        let mut initial_count = vec![0x5Au8; 512];
        initial_count[COUNT_OFFSET_1..COUNT_OFFSET_1 + 4].copy_from_slice(&3u32.to_le_bytes());
        initial_count[COUNT_OFFSET_2..COUNT_OFFSET_2 + 4].copy_from_slice(&2u32.to_le_bytes());

        // SAFETY: buffers are mapped with exact capacities above.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, src_bytes);
            std::ptr::copy_nonoverlapping(initial_count.as_ptr(), count_ptr, 512);
            (budget_ptr as *mut u32).write_volatile(0);
            (hits_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, (STRIDE * 8) as usize);
        }

        // Record Call #1 (`eff_count = 3` out of `MAX = 4096`), copy the first
        // 5 records of `dst_buf` out for inspection, then record Call #2
        // (`eff_count = 2` out of `MAX = 4096`) reusing `dst_buf` in the same list!
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_1 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
            false,
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_1 as u64,
            );
        }

        // Snapshot `dst_buf` after Call #1 (copy 5 * STRIDE bytes, then leave
        // `dst_buf` readable as arguments again, as the clamp left it).
        // SAFETY: open command list; the clamp left `dst_buf` in `INDIRECT_ARGUMENT`.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, u64::from(STRIDE * 5));
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            )]);
        }

        // Call #2 in the SAME command list (`eff_count = 2` -> records 0 and 1:
        // 6 + 5 = 11 groups). Would run empty if Call #1's tail blew `BUDGET`!
        // The scratch buffer goes straight from arguments back to unordered
        // access.
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
            budget_gpu,
            (&src_buf, ARGS_OFFSET as u64),
            Some((&count_buf, COUNT_OFFSET_2 as u64)),
            (KIND_DISPATCH, STRIDE, MAX),
            false,
        ));
        // SAFETY: open command list, valid worker PSO/root and buffers.
        unsafe {
            warp.list.SetComputeRootSignature(&warp.worker.root);
            warp.list.SetPipelineState(&warp.worker.pso);
            warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            warp.list.ExecuteIndirect(
                &sig,
                MAX,
                &dst_buf,
                0,
                Some(&count_buf),
                COUNT_OFFSET_2 as u64,
            );
        }

        warp.submit_and_wait();

        // SAFETY: GPU execution finished; read mapped host results.
        let (hits, spent, after_src, after_count, clamped_words) = unsafe {
            let hits = (hits_ptr as *const u32).read_volatile();
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), src_bytes).to_vec();
            let after_count = std::slice::from_raw_parts(count_ptr.cast_const(), 512).to_vec();
            let words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                (STRIDE as usize / 4) * 5,
            )
            .to_vec();
            (hits, spent, after_src, after_count, words)
        };

        // Call #1: (3*2*1) + (5*1*1) + (65535*1*1) = 65,546 groups.
        // Call #2: (3*2*1) + (5*1*1) = 11 groups.
        let expected_groups = (6 + 5 + 65_535) + (6 + 5);
        assert_eq!(
            hits, expected_groups,
            "valid indirect dispatches must all execute"
        );
        assert_eq!(
            spent,
            expected_groups * 64,
            "budget must reflect only active records below countBuffer"
        );
        assert_eq!(
            after_src, initial_src,
            "src_args must never be mutated in-place"
        );
        assert_eq!(
            after_count, initial_count,
            "count_buf must never be mutated"
        );

        // Check `dst_args` records 0..3: clamped group counts + preserved extra stride words.
        assert_eq!(
            &clamped_words[0..6],
            &[3, 2, 1, 0x1111_2222, 0x3333_4444, 0x5555_6666]
        );
        assert_eq!(
            &clamped_words[6..12],
            &[5, 1, 1, 0x7777_8888, 0x9999_AAAA, 0xBBBB_CCCC]
        );
        assert_eq!(
            &clamped_words[12..18],
            &[65_535, 1, 1, 0xDDDD_EEEE, 0xFFFF_0001, 0x0123_4567]
        );
        // Inactive slot 3 was never copied from `src_args`.
        assert_ne!(clamped_words[21], 0xDEAD_BEEF);
    }

    /// WARP D3D12 test proving `BUDGET` saturates without 32-bit unsigned
    /// wraparound across >64 huge indexed-draw records (`count = None`), while
    /// preserving `StartIndexLocation`, `BaseVertexLocation`,
    /// `StartInstanceLocation`, and custom stride padding, and leaving
    /// `src_args` untouched.
    /// A window of mesh records clamped ahead: the filled ones come out as
    /// they are and are charged, the slots of all ones come out empty and
    /// charge nothing; clamped as single records the same slots are clamped
    /// to the most and spend the budget.
    #[test]
    fn gathered_records_must_fit_the_clamp() {
        // a mesh record 12 bytes wide at a 4-byte offset of a buffer on a 4-byte address
        assert_eq!(gatherable(0x1000, 0x6d71550, (10, 12)), Some(0x6d71550));
        assert_eq!(gatherable(0x1000, 0, (1, 20)), Some(0));
        // not on four bytes, too narrow, too wide, an unknown kind, past 4 GiB
        assert_eq!(gatherable(0x1000, 0x6d71552, (10, 12)), None);
        assert_eq!(gatherable(0x1002, 0x40, (10, 12)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, 8)), None);
        assert_eq!(gatherable(0x1000, 0x40, (10, GATHER_STRIDE + 4)), None);
        assert_eq!(gatherable(0x1000, 0x40, (7, 12)), None);
        assert_eq!(gatherable(0x1000, 1 << 32, (10, 12)), None);
        assert_eq!(gatherable(0x1000, u64::from(u32::MAX) - 3, (10, 12)), None);
    }

    #[test]
    fn warp_gathered_records_come_out_as_if_clamped_one_by_one() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 12;
        // Records scattered through a buffer as the title keeps them: 16 to
        // thousands of bytes apart, not in order, one of them twice over
        // the budget's most (65,535 groups), one of all ones (garbage).
        let records: [(u32, [u32; 3]); 7] = [
            (0x3350, [5, 1, 1]),
            (0x0040, [519, 1, 1]),
            (0x0050, [0, 1, 1]),
            (0x7ff0, [70000, 1, 1]),
            (0x1230, [u32::MAX, u32::MAX, u32::MAX]),
            (0x0010, [9, 7, 3]),
            (0x2000, [1, 0, 0]),
        ];
        let total = 0x8000usize;
        let mut src = vec![0x5Au8; total];
        for (at, words) in records {
            for (w, word) in words.into_iter().enumerate() {
                let i = at as usize + w * 4;
                src[i..i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let slots = (GATHER_MOST * STRIDE) as u64;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_table_buf, table_ptr, table_gpu) = warp.shared_buffer(u64::from(GATHER_MOST) * 4);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(slots);
        let dst_buf = warp.default_uav(slots);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
            std::ptr::write_bytes(table_ptr, 0, GATHER_MOST as usize * 4);
            for (i, (at, _)) in records.into_iter().enumerate() {
                (table_ptr as *mut u32).add(i).write_volatile(at);
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(readback_ptr, 0xEE, slots as usize);
        }
        assert!(record_gather_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            &src_buf,
            table_gpu,
            (KIND_MESH, STRIDE, records.len() as u32),
        ));
        // SAFETY: an open list; the scratch buffer, which the pass left
        // readable as arguments, is copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, slots);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), records.len() * 3).to_vec(),
            )
        };
        // Slot i holds record i as the clamp leaves a mesh record clamped
        // alone: the groups bounded to 65,535 and the other two to one.
        let want: Vec<[u32; 3]> = records.iter().map(|(_, w)| [w[0].min(65535), w[1].min(1), w[2].min(1)]).collect();
        for (i, want) in want.iter().enumerate() {
            assert_eq!(&out[i * 3..i * 3 + 3], want, "slot {i} (the record at {:#x})", records[i].0);
        }
        let charged: u32 = want.iter().map(|w| w[0] * w[1] * w[2] * 128).sum();
        assert_eq!(spent, charged, "each record charged once, as clamped alone");
        // The source is read only.
        // SAFETY: a mapped buffer.
        assert_eq!(unsafe { std::slice::from_raw_parts(src_ptr.cast_const(), total) }, &src[..]);
    }

    #[test]
    fn warp_window_leaves_unfilled_slots_empty_and_uncharged() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_MESH: u32 = 10;
        const STRIDE: u32 = 32;
        const RECORDS: u32 = 16;
        let filled = [5u32, 0, 519];
        let total = (STRIDE * RECORDS) as usize;
        let mut src = vec![0xffu8; total];
        for (i, groups) in filled.into_iter().enumerate() {
            let words = [groups, 1, 1, 0xAB00 + i as u32];
            for (w, word) in words.into_iter().enumerate() {
                let at = i * STRIDE as usize + w * 4;
                src[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        for ahead in [true, false] {
            let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
            let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
            let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
            let dst_buf = warp.default_uav(total as u64);
            // SAFETY: mapped buffers of these sizes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
                std::ptr::write_bytes(budget_ptr, 0, 256);
                std::ptr::write_bytes(readback_ptr, 0, total);
            }
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
                budget_gpu,
                (&src_buf, 0),
                None,
                (KIND_MESH, STRIDE, RECORDS),
                ahead,
            ));
            // SAFETY: an open list; the scratch buffer, which the clamp left
            // readable as arguments, is copied for the check.
            unsafe {
                warp.list.ResourceBarrier(&[transition(
                    &dst_buf,
                    D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
            }
            warp.submit_and_wait();
            // SAFETY: the work is done; mapped buffers.
            let (spent, largest, out) = unsafe {
                (
                    (budget_ptr as *const u32).read_volatile(),
                    (budget_ptr as *const u32).add(1).read_volatile(),
                    std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4).to_vec(),
                )
            };
            for (i, groups) in filled.into_iter().enumerate() {
                let rec = &out[i * 8..i * 8 + 4];
                assert_eq!(rec, [groups, u32::from(groups > 0).max(1).min(1), 1, 0xAB00 + i as u32], "filled record {i}, ahead {ahead}");
            }
            let charged_filled = (5 + 519) * 128;
            if ahead {
                for i in filled.len()..RECORDS as usize {
                    assert_eq!(out[i * 8..i * 8 + 3], [0, 0, 0], "unfilled slot {i} must come out empty");
                    assert_eq!(out[i * 8 + 3], u32::MAX, "the words after the record are copied as they are");
                }
                assert_eq!(spent, charged_filled, "unfilled slots charge nothing");
                assert_eq!(largest, 519, "and are not counted as asked for");
            } else {
                // Thirteen slots at 65,535 groups: sixteen would be all of it.
                assert_eq!(spent, charged_filled + 13 * 65535 * 128, "clamped one by one, each slot is charged the most");
                assert_eq!(largest, u32::MAX);
            }
        }
    }

    #[test]
    fn warp_budget_saturates_without_wraparound_and_preserves_draw_fields() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_INDEXED: u32 = 1;
        const STRIDE: u32 = 24; // 5 indexed-draw words + 1 trailing custom word
        const RECORDS: u32 = 128; // 2 waves of 64: old InterlockedAdd wrapped 2^32 at 64!
        const BUDGET_CAP: u32 = 1 << 27;

        let total_bytes = (STRIDE * RECORDS) as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total_bytes as u64);
        let dst_buf = warp.default_uav(total_bytes as u64);

        let mut initial_src = vec![0u8; total_bytes];
        for i in 0..RECORDS as usize {
            // The first record is no draw (2^24 indices): it runs empty
            // and charges nothing.
            let words: [u32; 6] = [
                if i == 0 { 1 << 24 } else { 1 << 22 }, // IndexCount
                if i == 0 { 1 } else { u32::MAX }, // InstanceCount -> clamps to 16 (cost = 1 << 26)
                1000 + i as u32,             // StartIndexLocation
                (-200i32 + i as i32) as u32, // BaseVertexLocation
                5000 + i as u32,             // StartInstanceLocation
                0xCAFE_0000 | (i as u32),    // Extra stride word
            ];
            let base = i * (STRIDE as usize);
            for (w, val) in words.into_iter().enumerate() {
                initial_src[base + w * 4..base + (w + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
        }

        // SAFETY: mapped buffers have sufficient capacity.
        unsafe {
            std::ptr::copy_nonoverlapping(initial_src.as_ptr(), src_ptr, total_bytes);
            (budget_ptr as *mut u32).write_volatile(0);
            std::ptr::write_bytes(readback_ptr, 0, total_bytes);
        }

        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_INDEXED, STRIDE, RECORDS),
            false,
        ));

        // SAFETY: open command list; copy clamped scratch buffer (left
        // readable as arguments) for verification.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list
                .CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total_bytes as u64);
        }
        warp.submit_and_wait();

        // SAFETY: GPU work completed.
        let (spent, after_src, out_words) = unsafe {
            let spent = (budget_ptr as *const u32).read_volatile();
            let after_src = std::slice::from_raw_parts(src_ptr.cast_const(), total_bytes).to_vec();
            let out_words = std::slice::from_raw_parts(
                readback_ptr.cast::<u32>().cast_const(),
                total_bytes / 4,
            )
            .to_vec();
            (spent, after_src, out_words)
        };

        assert_eq!(
            spent, BUDGET_CAP,
            "budget must saturate at BUDGET without wrapping"
        );
        assert_eq!(after_src, initial_src, "src_args must remain untouched");

        let mut kept = 0usize;
        let mut zeroed = 0usize;
        for i in 0..RECORDS as usize {
            let rec = &out_words[i * 6..(i + 1) * 6];
            if rec[0] == (1 << 22) && rec[1] == 16 {
                // Which two is the order of the atomics (the second group's can
                // win on WARP): never the one that is no draw.
                assert!(i != 0, "the record that is no draw must run empty (record {i})");
                kept += 1;
            } else {
                assert_eq!((rec[0], rec[1]), (0, 0), "excess draw must be zeroed");
                zeroed += 1;
            }
            assert_eq!(rec[2], 1000 + i as u32);
            assert_eq!(rec[3], (-200i32 + i as i32) as u32);
            assert_eq!(rec[4], 5000 + i as u32);
            assert_eq!(rec[5], 0xCAFE_0000 | (i as u32));
        }
        assert_eq!((kept, zeroed), (2, (RECORDS as usize) - 2));
    }

    /// Exercises `HostList::indirect_scratch`, `bound`, the scratch buffer's
    /// tracked state, `Host::execute`, and `HostList::reset` end-to-end on
    /// the host device.
    #[test]
    fn host_list_reuses_and_grows_scratch_across_submissions() {
        let Some(host) = super::host() else {
            return;
        };
        // What earlier tests left in the debug layer's queue, if it is on.
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let Some((src_buf, src_ptr)) = host.shared_buffer(256 << 10) else {
            return;
        };
        let Some((count_buf, count_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped host buffers.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0x7F, 256 << 10);
            (count_ptr as *mut u32).write_volatile(2);
        }

        let args = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        // First two calls fit inside the initial 64 KiB scratch buffer and
        // must reuse the exact same `ID3D12Resource`, which stays readable
        // as arguments between them.
        let b1 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (0, 16, 64), false).unwrap();
        assert_eq!(
            list.indirect_state(&b1),
            args,
            "a clamp leaves the scratch readable as arguments"
        );
        let b2 = bound(&list, (&src_buf, 64), Some((&count_buf, 0)), (1, 20, 128), false).unwrap();
        assert_eq!(
            b1.as_raw(),
            b2.as_raw(),
            "scratch buffer within capacity must be reused"
        );
        assert_eq!(list.indirect_state(&b2), args);

        // A call needing >64 KiB grows the scratch buffer mid-list while keeping
        // `b1` alive until reset. The new buffer starts out common.
        let grown = list.indirect_scratch(5000 * 20).unwrap();
        assert_eq!(
            list.indirect_state(&grown),
            D3D12_RESOURCE_STATE_COMMON,
            "a new scratch buffer is common"
        );
        let b3 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 5000), false).unwrap();
        assert_eq!(b3.as_raw(), grown.as_raw());
        assert_ne!(
            b3.as_raw(),
            b1.as_raw(),
            "larger request must grow scratch buffer"
        );
        assert_eq!(list.indirect_state(&b3), args);
        assert_eq!(
            list.indirect_state(&b1),
            D3D12_RESOURCE_STATE_COMMON,
            "the replaced buffer went back to common"
        );

        list.close();
        // With the debug layer on (`VICTORY_D3D12_DEBUG=1`, diagnostics):
        // every barrier recorded named the state the buffer was in. Read
        // before the submission, which moves the messages to the log.
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();

        // After reset, requests up to the grown high-water mark reuse `b3` with
        // zero new allocations; the buffer decayed to common when the
        // submission ran.
        assert_eq!(
            list.indirect_state(&b3),
            D3D12_RESOURCE_STATE_COMMON,
            "a reset list starts with a common scratch buffer"
        );
        let b4 = bound(&list, (&src_buf, 0), Some((&count_buf, 0)), (1, 20, 4096), false).unwrap();
        assert_eq!(
            b4.as_raw(),
            b3.as_raw(),
            "grown scratch buffer must persist across reset"
        );
        assert_eq!(list.indirect_state(&b4), args);
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
    }

    /// A group charges its records in lane order: with 300 left of the
    /// budget, the first draw (100) fits, the second (250) does not and
    /// takes the rest, and the ones after it run empty. (Racing for the
    /// word record by record, which of them fitted was up to the GPU.)
    #[test]
    fn warp_a_group_charges_its_records_in_lane_order() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DRAW: u32 = 0;
        const STRIDE: u32 = 16;
        const BUDGET_CAP: u32 = 1 << 27;
        let counts = [100u32, 250, 50, 100];
        let total = counts.len() * STRIDE as usize;
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(total as u64);
        let dst_buf = warp.default_uav(total as u64);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            for (i, &count) in counts.iter().enumerate() {
                let words = [count, 1, 7, 9];
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    src_ptr.add(i * STRIDE as usize),
                    16,
                );
            }
            std::ptr::write_bytes(budget_ptr, 0, 256);
            (budget_ptr as *mut u32).write_volatile(BUDGET_CAP - 300);
        }
        assert!(record_clamp_as(
            &warp.clamp,
            &warp.list,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            budget_gpu,
            (&src_buf, 0),
            None,
            (KIND_DRAW, STRIDE, counts.len() as u32),
            false,
        ));
        // SAFETY: an open list; the clamped records are copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, total as u64);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), total / 4)
                    .to_vec(),
            )
        };
        assert_eq!(out[0..4], [100, 1, 7, 9], "the first record fits");
        for i in 1..counts.len() {
            assert_eq!(out[i * 4..i * 4 + 4], [0, 0, 7, 9], "record {i} runs empty");
        }
        assert_eq!(spent, BUDGET_CAP, "the record that did not fit took the rest");
    }

    /// The list's budget starts empty at each submission, wherever it
    /// lives (the card's copy is zeroed in the list): a recording whose
    /// clamps spend all of it is followed, after the reset, by one whose
    /// small record still runs.
    #[test]
    fn host_list_budget_starts_empty_at_each_submission() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let _ = host.log_messages();
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        let signature = {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: STRIDE,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: a valid single-argument command signature description.
            unsafe {
                host.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        };
        // Three records of 65,535 x 16 groups: about half the budget each.
        let Some((big, big_ptr)) = host.shared_buffer(3 * u64::from(STRIDE)) else {
            return;
        };
        let Some((small, small_ptr)) = host.shared_buffer(u64::from(STRIDE)) else {
            return;
        };
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        // SAFETY: mapped buffers of these sizes; nothing runs yet.
        unsafe {
            for i in 0..3 {
                let words = [65535u32, 16, 1];
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    big_ptr.add(i * STRIDE as usize),
                    12,
                );
            }
            std::ptr::copy_nonoverlapping([1u32, 1, 1].as_ptr().cast::<u8>(), small_ptr, 12);
            std::ptr::write_bytes(hits_ptr, 0, 256);
        }
        // SAFETY: a live buffer.
        let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
        for round in 0..2 {
            // Spends the budget (clamped, not executed), then one group.
            bound(&list, (&big, 0), None, (KIND_DISPATCH, STRIDE, 3), false).unwrap();
            let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1), false).unwrap();
            // SAFETY: an open list; the worker's root signature and
            // pipeline; buffers the test holds until the list has run.
            unsafe {
                list.list.SetComputeRootSignature(&worker.root);
                list.list.SetPipelineState(&worker.pso);
                list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                list.list.ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
            }
            list.close();
            assert_eq!(host.log_messages(), None, "the debug layer found an error");
            host.execute(&[&list]);
            list.reset();
            // SAFETY: the list has run; a mapped buffer.
            let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
            // The small record comes after the big ones spent the budget:
            // it runs empty, in every round alike (none carries over).
            assert_eq!(hits, 0, "round {round}: the spent budget empties the record after it");
        }
        // A recording with only the small record: the budget is empty
        // again, so it runs.
        let scratch = bound(&list, (&small, 0), None, (KIND_DISPATCH, STRIDE, 1), false).unwrap();
        // SAFETY: as above.
        unsafe {
            list.list.SetComputeRootSignature(&worker.root);
            list.list.SetPipelineState(&worker.pso);
            list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
            list.list.ExecuteIndirect(&signature, 1, &scratch, 0, None, 0);
        }
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        list.reset();
        // SAFETY: the list has run; a mapped buffer.
        let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
        assert_eq!(hits, 1, "the budget starts empty at the next submission");
    }

    /// The window check: a record nothing wrote since its window clamped
    /// it compares equal; one written on the card after the window's clamp
    /// (an untracked writer) is found, and named as the window had it and
    /// as it is now.
    #[test]
    fn host_list_window_check_finds_a_record_written_under_its_window() {
        let Some(host) = super::host() else {
            return;
        };
        let Ok(list) = host.new_list() else {
            return;
        };
        let _ = host.log_messages();
        const KIND_DISPATCH: u32 = 2;
        const STEP: u32 = 32;
        let records = [[3u32, 1, 1], [5, 1, 1], [7, 1, 1], [9, 1, 1]];
        let total = records.len() * STEP as usize;
        let (Some((src, src_ptr)), Some((patch, patch_ptr))) =
            (host.shared_buffer(total as u64), host.shared_buffer(64))
        else {
            return;
        };
        // SAFETY: mapped buffers of these sizes; nothing runs yet.
        unsafe {
            std::ptr::write_bytes(src_ptr, 0, total);
            for (i, words) in records.iter().enumerate() {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    src_ptr.add(i * STEP as usize),
                    12,
                );
            }
            std::ptr::copy_nonoverlapping([11u32, 2, 1].as_ptr().cast::<u8>(), patch_ptr, 12);
        }
        let spec = (KIND_DISPATCH, STEP, records.len() as u32);
        let scratch = bound_ahead(&list, (&src, 0), spec).unwrap();
        // Record 0: nothing wrote it.
        assert!(check_hit(
            &list,
            (&src, 0),
            (KIND_DISPATCH, STEP),
            &scratch,
            0,
            true,
            CheckSource::Window,
        ));
        // Record 1 is written on the card after the window's clamp.
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        // SAFETY: an open list; `src` was read by the clamp (promoted to a
        // shader read), `patch` is common; both live until the list has run.
        unsafe {
            list.list.ResourceBarrier(&[transition(&src, read, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.list.CopyBufferRegion(&src, u64::from(STEP), &patch, 0, 12);
            list.list.ResourceBarrier(&[transition(&src, D3D12_RESOURCE_STATE_COPY_DEST, read)]);
        }
        let at = u64::from(STEP);
        assert!(check_hit(
            &list,
            (&src, at),
            (KIND_DISPATCH, STEP),
            &scratch,
            at,
            true,
            CheckSource::Window,
        ));
        list.close();
        assert_eq!(host.log_messages(), None, "the debug layer found an error");
        host.execute(&[&list]);
        let (checked, differed, window, fresh, tag) = list.window_check().unwrap().take();
        list.reset();
        assert_eq!((checked, differed), (2, 1), "two checks, the written record differs");
        assert_eq!(window[..3], [5, 1, 1], "as the window clamped it");
        assert_eq!(fresh[..3], [11, 2, 1], "as it is now");
        assert_eq!(tag, (KIND_DISPATCH << 8) | (CheckSource::Window as u32));
    }

    /// Records the dispatch records `groups` (three words each, `step`
    /// bytes apart, the rest of each record ones) into a fresh mapped
    /// buffer of `warp`'s device.
    fn dispatch_records(warp: &WarpHarness, groups: &[u32], step: u32) -> ID3D12Resource {
        let total = groups.len() * step as usize;
        let (buffer, ptr, _) = warp.shared_buffer(total as u64);
        let mut bytes = vec![0xffu8; total];
        for (i, &g) in groups.iter().enumerate() {
            for (w, word) in [g, 1, 1].into_iter().enumerate() {
                let at = i * step as usize + w * 4;
                bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        // SAFETY: the mapping holds `total` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
        buffer
    }

    /// Two windows in one list, as `crate::draw` records them: each clamps
    /// its records ahead, then one execution per record reads the scratch
    /// buffer with no barrier between them; the second clamp moves the
    /// scratch buffer straight from arguments back to unordered access.
    /// Every record runs once, with the group count it asked for.
    #[test]
    fn warp_window_executions_read_their_records_with_no_barrier_between() {
        let Some(mut warp) = WarpHarness::new() else {
            return;
        };
        const KIND_DISPATCH: u32 = 2;
        // The title names 12 bytes and keeps its records 32 apart.
        const STRIDE: u32 = 12;
        const STEP: u32 = 32;
        let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
        let sources: Vec<ID3D12Resource> =
            windows.iter().map(|g| dispatch_records(&warp, g, STEP)).collect();
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let dst_buf = warp.default_uav(u64::from(STEP) * 4);
        let sig = warp.signature(KIND_DISPATCH, STRIDE);
        // SAFETY: mapped buffers of these sizes.
        unsafe {
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(hits_ptr, 0, 256);
        }
        let mut state = D3D12_RESOURCE_STATE_COMMON;
        for (groups, src) in windows.iter().zip(&sources) {
            assert!(record_clamp_as(
                &warp.clamp,
                &warp.list,
                (&dst_buf, state),
                budget_gpu,
                (src, 0),
                None,
                (KIND_DISPATCH, STEP, groups.len() as u32),
                true,
            ));
            state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
            // SAFETY: an open list; the worker's root signature and
            // pipeline; the scratch buffer is readable as arguments.
            unsafe {
                warp.list.SetComputeRootSignature(&warp.worker.root);
                warp.list.SetPipelineState(&warp.worker.pso);
                warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                for i in 0..groups.len() as u64 {
                    warp.list.ExecuteIndirect(&sig, 1, &dst_buf, i * u64::from(STEP), None, 0);
                }
            }
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (hits, spent) = unsafe {
            (
                (hits_ptr as *const u32).read_volatile(),
                (budget_ptr as *const u32).read_volatile(),
            )
        };
        let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
        assert_eq!(hits, expected, "every record of both windows runs once");
        assert_eq!(spent, expected * 64, "and is charged what it asked for");
    }

    /// The windows of `warp_window_executions_read_their_records_with_no_barrier_between`
    /// through a host list (`bound_ahead`, the list's tracked scratch state,
    /// `Host::execute`), twice: on the first recording the scratch buffer
    /// starts common, on the second (after the reset) it starts common
    /// again. With the debug layer on (`VICTORY_D3D12_DEBUG=1` in a
    /// diagnostics build) no barrier names a state the buffer is not in.
    #[test]
    fn host_list_window_executions_need_no_barrier_of_their_own() {
        let Some(host) = super::host() else {
            return;
        };
        // What earlier tests left in the debug layer's queue, if it is on.
        let _ = host.log_messages();
        let Ok(list) = host.new_list() else {
            return;
        };
        let worker = compile_cs(&host.device, WORKER_CS).expect("worker shader must compile");
        const KIND_DISPATCH: u32 = 2;
        const STRIDE: u32 = 12;
        const STEP: u32 = 32;
        let signature = {
            let arg = D3D12_INDIRECT_ARGUMENT_DESC {
                Type: D3D12_INDIRECT_ARGUMENT_TYPE(KIND_DISPATCH as i32),
                ..Default::default()
            };
            let desc = D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: STRIDE,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            };
            let mut sig: Option<ID3D12CommandSignature> = None;
            // SAFETY: a valid single-argument command signature description.
            unsafe {
                host.device
                    .CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut sig)
                    .unwrap();
            }
            sig.unwrap()
        };
        let windows: [&[u32]; 2] = [&[1, 2, 3, 4], &[10, 11, 12, 13]];
        let mut sources = Vec::new();
        for groups in windows {
            let total = groups.len() * STEP as usize;
            let Some((buffer, ptr)) = host.shared_buffer(total as u64) else {
                return;
            };
            let mut bytes = vec![0xffu8; total];
            for (i, &g) in groups.iter().enumerate() {
                for (w, word) in [g, 1, 1].into_iter().enumerate() {
                    let at = i * STEP as usize + w * 4;
                    bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
            // SAFETY: the mapping holds `total` bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, total) };
            sources.push(buffer);
        }
        let Some((hits_buf, hits_ptr)) = host.shared_buffer(256) else {
            return;
        };
        let expected: u32 = windows.iter().flat_map(|g| g.iter()).sum();
        // SAFETY: a live buffer.
        let hits_gpu = unsafe { hits_buf.GetGPUVirtualAddress() };
        for _ in 0..2 {
            // SAFETY: the mapping holds 256 bytes; nothing runs.
            unsafe { std::ptr::write_bytes(hits_ptr, 0, 256) };
            for (groups, src) in windows.iter().zip(&sources) {
                let spec = (KIND_DISPATCH, STEP, groups.len() as u32);
                let scratch = bound_ahead(&list, (src, 0), spec).unwrap();
                assert_eq!(list.indirect_state(&scratch), D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
                // SAFETY: an open list; the worker's root signature and
                // pipeline; buffers the test holds until the list has run.
                unsafe {
                    list.list.SetComputeRootSignature(&worker.root);
                    list.list.SetPipelineState(&worker.pso);
                    list.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                    for i in 0..groups.len() as u64 {
                        let at = i * u64::from(STEP);
                        list.list.ExecuteIndirect(&signature, 1, &scratch, at, None, 0);
                    }
                }
            }
            list.close();
            // With the debug layer on: nothing it objects to was recorded.
            // Read before the submission, which moves the messages to the log.
            assert_eq!(host.log_messages(), None, "the debug layer found an error");
            host.execute(&[&list]);
            list.reset();
            // SAFETY: the list has run; a mapped buffer.
            let hits = unsafe { (hits_ptr as *const u32).read_volatile() };
            assert_eq!(hits, expected, "every record of both windows runs once");
        }
    }

    #[test]
    fn clamp_batch_parses_opt_in_values_only() {
        assert_eq!(parse_clamp_batch(None), ClampBatch::Off);
        assert_eq!(parse_clamp_batch(Some("0")), ClampBatch::Off);
        assert_eq!(parse_clamp_batch(Some("yes")), ClampBatch::Off);
        assert_eq!(parse_clamp_batch(Some("1")), ClampBatch::On);
        assert_eq!(parse_clamp_batch(Some(" 1 ")), ClampBatch::On);
        assert_eq!(parse_clamp_batch(Some("across")), ClampBatch::Across);
        assert_eq!([0, 1, DISPATCH_KIND, 10].map(kind_slot), [0, 0, 1, 2]);
    }

    /// A segment's pass of dispatch records (`VICTORY_CLAMP_BATCH`): the
    /// records that join after the pass is recorded (their offsets and the
    /// count written to the table before the list runs) come out clamped as
    /// each alone would, and every dispatch that reads its slot runs the
    /// groups the clamp left.
    #[test]
    fn warp_segment_clamps_dispatch_records_that_join_after_its_pass() {
        let Some(mut warp) = WarpHarness::new() else {
            assert!(std::env::var_os("VICTORY_TEST_ADAPTER").is_none(), "VICTORY_TEST_ADAPTER is set but no adapter was had");
            return;
        };
        const STRIDE: u32 = 12;
        // Two records the title asks for, one past a dimension's most, one
        // of garbage (the clamp's group limit empties it) and an empty one.
        let records: [(u32, [u32; 3]); 5] = [
            (0x0300, [5, 1, 1]),
            (0x0018, [3, 2, 1]),
            (0x0fe0, [70000, 1, 1]),
            (0x0100, [u32::MAX, u32::MAX, 1]),
            (0x0c00, [0, 1, 1]),
        ];
        let want: [[u32; 3]; 5] = [[5, 1, 1], [3, 2, 1], [65535, 1, 1], [0, 0, 0], [0, 1, 1]];
        let total = 0x1000usize;
        let mut src = vec![0x5Au8; total];
        for (at, words) in records {
            for (w, word) in words.into_iter().enumerate() {
                let i = at as usize + w * 4;
                src[i..i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let slots = u64::from(SEGMENT_PASS * GATHER_STRIDE);
        let (src_buf, src_ptr, _) = warp.shared_buffer(total as u64);
        let (_table_buf, table_ptr, table_gpu) = warp.shared_buffer(4 + u64::from(SEGMENT_PASS) * 4);
        let (_budget_buf, budget_ptr, budget_gpu) = warp.shared_buffer(256);
        let (_hits_buf, hits_ptr, hits_gpu) = warp.shared_buffer(256);
        let (readback_buf, readback_ptr, _) = warp.shared_buffer(slots);
        let dst_buf = warp.default_uav(slots);
        let signature = warp.signature(DISPATCH_KIND, STRIDE);
        // SAFETY: mapped buffers of these sizes; the table's count is zero
        // when the pass is recorded, as a pass recorded for its first record
        // has it (`HostList::segment_slot` writes the count after it).
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), src_ptr, total);
            std::ptr::write_bytes(table_ptr, 0, 4 + SEGMENT_PASS as usize * 4);
            std::ptr::write_bytes(budget_ptr, 0, 256);
            std::ptr::write_bytes(hits_ptr, 0, 256);
            std::ptr::write_bytes(readback_ptr, 0xEE, slots as usize);
        }
        assert!(record_segment_with(
            &warp.clamp,
            &warp.list,
            None,
            (&dst_buf, D3D12_RESOURCE_STATE_COMMON),
            0,
            budget_gpu,
            &src_buf,
            table_gpu,
            (DISPATCH_KIND, STRIDE),
        ));
        // The records join while the list is recorded, after the pass: each
        // dispatch reads its slot with no barrier of its own, as a dispatch
        // of a program that cannot store follows another.
        for (i, (at, _)) in records.into_iter().enumerate() {
            // SAFETY: the table holds a count and `SEGMENT_PASS` offsets; the
            // card reads it when the list runs. Count last, as `take` does.
            unsafe {
                (table_ptr as *mut u32).add(1 + i).write_volatile(at);
                (table_ptr as *mut u32).write_volatile(i as u32 + 1);
            }
            // SAFETY: an open list; the worker's root signature and pipeline;
            // the slot buffer readable as arguments since the pass.
            unsafe {
                warp.list.SetComputeRootSignature(&warp.worker.root);
                warp.list.SetPipelineState(&warp.worker.pso);
                warp.list.SetComputeRootUnorderedAccessView(0, hits_gpu);
                warp.list.ExecuteIndirect(&signature, 1, &dst_buf, i as u64 * u64::from(STRIDE), None, 0);
            }
        }
        // SAFETY: an open list; the slots copied for the check.
        unsafe {
            warp.list.ResourceBarrier(&[transition(
                &dst_buf,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            warp.list.CopyBufferRegion(&readback_buf, 0, &dst_buf, 0, slots);
        }
        warp.submit_and_wait();
        // SAFETY: the work is done; mapped buffers.
        let (spent, hits, out) = unsafe {
            (
                (budget_ptr as *const u32).read_volatile(),
                (hits_ptr as *const u32).read_volatile(),
                std::slice::from_raw_parts(readback_ptr.cast::<u32>().cast_const(), records.len() * 3).to_vec(),
            )
        };
        for (i, want) in want.iter().enumerate() {
            assert_eq!(&out[i * 3..i * 3 + 3], want, "slot {i} (the record at {:#x})", records[i].0);
        }
        let groups: u32 = want.iter().map(|w| w[0] * w[1] * w[2]).sum();
        assert_eq!(hits, groups, "each dispatch ran the groups its slot holds");
        assert_eq!(spent, groups * 64, "each record charged once, as clamped alone");
    }

    /// A title-like writer of one dispatch record: record `i` asks for
    /// `groups` groups.
    const BENCH_WRITER_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer C : register(b0) { uint index; uint groups; };
RWByteAddressBuffer records : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    records.Store3(index * 12u, uint3(groups, 1u, 1u));
}
"#;

    /// The title's indirect dispatch: 64 threads a group, one store each.
    const BENCH_WORK_CS: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer out_words : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    out_words.Store((id.x & 65535u) * 4u, id.x);
}
"#;

    /// A pass of ours of the clamp's shape that does no clamping: one
    /// thread copies the record.
    const BENCH_COPY_CS: &str = r#"
#define RS "RootConstants(num32BitConstants=7, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Record : register(b0) { uint kind; uint stride; uint records; uint args_offset; uint has_count; uint count_offset; uint base; };
ByteAddressBuffer src_args : register(t0);
ByteAddressBuffer count_buf : register(t1);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    dst_args.Store3(0, src_args.Load3(args_offset));
}
"#;

    /// What sits between the title's writer of a dispatch record (and the
    /// title's wait after it) and the dispatch that reads the record.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum ClampBench {
        /// The record read where the title wrote it: no pass of ours.
        Direct,
        /// The clamp of one record, as `bound` records it.
        Clamp,
        /// Only the clamp's two transitions of the scratch buffer.
        Transitions,
        /// The clamp's transitions and binds around a pass that only copies.
        CopyPass,
        /// All writers first, one wait, then every record clamped in one
        /// pass, then the dispatches with nothing between them.
        Batched,
        /// As `Batched` without the clamp: the floor for it.
        BatchedDirect,
    }

    /// Microseconds of card time a dispatch for `n` dispatches of `groups`
    /// groups each with `between`, timed by one pair of stamps around the
    /// whole list.
    fn clamp_bench_run(warp: &mut WarpHarness, between: ClampBench, n: u32, groups: u32, parts: &ClampBenchParts) -> f64 {
        let l = warp.list.clone();
        let records_gpu = unsafe { parts.records.GetGPUVirtualAddress() };
        let out_gpu = unsafe { parts.out_words.GetGPUVirtualAddress() };
        let budget_gpu = unsafe { parts.budget.GetGPUVirtualAddress() };
        let write = |i: u32| unsafe {
            l.SetComputeRootSignature(&parts.writer.root);
            l.SetPipelineState(&parts.writer.pso);
            l.SetComputeRoot32BitConstants(0, 2, [i, groups].as_ptr().cast(), 0);
            l.SetComputeRootUnorderedAccessView(1, records_gpu);
            l.Dispatch(1, 1, 1);
        };
        let run = |args: &ID3D12Resource, at: u64| unsafe {
            l.SetComputeRootSignature(&parts.work.root);
            l.SetPipelineState(&parts.work.pso);
            l.SetComputeRootUnorderedAccessView(0, out_gpu);
            l.ExecuteIndirect(&parts.signature, 1, args, at, None, 0);
        };
        let mut scratch_state = D3D12_RESOURCE_STATE_COMMON;
        unsafe {
            // The budget starts at zero (as `HostList::budget` zeroes it).
            l.ResourceBarrier(&[transition(&parts.budget, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            l.CopyBufferRegion(&parts.budget, 0, &parts.zeros, 0, 256);
            l.ResourceBarrier(&[transition(&parts.budget, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            l.EndQuery(&parts.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
        match between {
            ClampBench::Batched | ClampBench::BatchedDirect => {
                for i in 0..n {
                    write(i);
                }
                unsafe { l.ResourceBarrier(&[uav_barrier()]) };
                if between == ClampBench::Batched {
                    assert!(record_clamp_inner(&warp.clamp, &l, None, (&parts.scratch, scratch_state), budget_gpu, (&parts.records, 0), None, (2, 12, n), false, false, false));
                    scratch_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
                }
                for i in 0..n {
                    if between == ClampBench::Batched {
                        run(&parts.scratch, u64::from(i) * 12);
                    } else {
                        run(&parts.records, u64::from(i) * 12);
                    }
                }
            }
            _ => {
                for i in 0..n {
                    write(i);
                    // The title's wait between its writer and its dispatch.
                    unsafe { l.ResourceBarrier(&[uav_barrier()]) };
                    match between {
                        ClampBench::Direct => run(&parts.records, u64::from(i) * 12),
                        ClampBench::Clamp => {
                            assert!(record_clamp_inner(&warp.clamp, &l, None, (&parts.scratch, scratch_state), budget_gpu, (&parts.records, u64::from(i) * 12), None, (2, 12, 1), false, false, false));
                            scratch_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
                            run(&parts.scratch, 0);
                        }
                        ClampBench::Transitions => unsafe {
                            l.ResourceBarrier(&[transition(&parts.scratch, scratch_state, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                            l.ResourceBarrier(&[transition(&parts.scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]);
                            scratch_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
                            run(&parts.records, u64::from(i) * 12);
                        },
                        ClampBench::CopyPass => {
                            assert!(record_clamp_inner(&parts.copy, &l, None, (&parts.scratch, scratch_state), budget_gpu, (&parts.records, u64::from(i) * 12), None, (2, 12, 1), false, false, false));
                            scratch_state = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
                            run(&parts.scratch, 0);
                        }
                        _ => unreachable!(),
                    }
                }
            }
        }
        unsafe {
            l.EndQuery(&parts.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            l.ResolveQueryData(&parts.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &parts.back, 0);
            if scratch_state != D3D12_RESOURCE_STATE_COMMON {
                l.ResourceBarrier(&[transition(&parts.scratch, scratch_state, D3D12_RESOURCE_STATE_COMMON)]);
            }
            l.ResourceBarrier(&[transition(&parts.budget, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
        }
        warp.submit_and_wait();
        let mut data = std::ptr::null_mut();
        let ticks = unsafe {
            parts.back.Map(0, None, Some(&mut data)).unwrap();
            let t = std::slice::from_raw_parts(data.cast::<u64>(), 2);
            let d = t[1].saturating_sub(t[0]);
            parts.back.Unmap(0, None);
            d
        };
        let frequency = unsafe { warp.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
        ticks as f64 * 1e6 / frequency as f64 / f64::from(n)
    }

    struct ClampBenchParts {
        writer: Clamp,
        work: Clamp,
        copy: Clamp,
        records: ID3D12Resource,
        out_words: ID3D12Resource,
        budget: ID3D12Resource,
        zeros: ID3D12Resource,
        scratch: ID3D12Resource,
        signature: ID3D12CommandSignature,
        stamps: ID3D12QueryHeap,
        back: ID3D12Resource,
    }

    /// What our clamp of one indirect dispatch record costs on the card
    /// against the dispatch reading its record where the title wrote it,
    /// split into its transitions, its pass and its shader: a measurement,
    /// not a check. Run on a card with `VICTORY_TEST_ADAPTER=first` and
    /// `VICTORY_CLAMP_WAITS=0` (the trial profiles' setting):
    /// `<test exe> --ignored --nocapture bench_dispatch_clamp_cost`.
    #[test]
    #[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
    fn bench_dispatch_clamp_cost() {
        let Some(mut warp) = WarpHarness::new() else {
            eprintln!("no adapter; skipped");
            return;
        };
        let n = 256u32;
        let readback = |size: u64| -> ID3D12Resource {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: size,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            unsafe { warp.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut b).unwrap() };
            b.unwrap()
        };
        let upload_zeros = {
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut b: Option<ID3D12Resource> = None;
            unsafe {
                warp.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut b).unwrap();
                let b = b.unwrap();
                let mut p = std::ptr::null_mut();
                b.Map(0, None, Some(&mut p)).unwrap();
                std::ptr::write_bytes(p.cast::<u8>(), 0, 256);
                b
            }
        };
        let stamps = {
            let mut q: Option<ID3D12QueryHeap> = None;
            unsafe {
                warp.device
                    .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut q)
                    .unwrap()
            };
            q.unwrap()
        };
        let parts = ClampBenchParts {
            writer: compile_cs(&warp.device, BENCH_WRITER_CS).expect("writer"),
            work: compile_cs(&warp.device, BENCH_WORK_CS).expect("work"),
            copy: compile_cs(&warp.device, BENCH_COPY_CS).expect("copy pass"),
            records: warp.default_uav(u64::from(n) * 12),
            out_words: warp.default_uav(65536 * 4),
            budget: warp.default_uav(256),
            zeros: upload_zeros,
            scratch: warp.default_uav(u64::from(n) * 12),
            signature: warp.signature(2, 12),
            stamps,
            back: readback(16),
        };
        let desc = unsafe { warp.device.GetAdapterLuid() };
        eprintln!(
            "dispatch clamp cost: {n} title dispatches a list, each after a writer of its record and the title's wait (adapter luid {:x}:{:x}; VICTORY_CLAMP_WAITS={:?})",
            desc.HighPart,
            desc.LowPart,
            std::env::var("VICTORY_CLAMP_WAITS").ok()
        );
        let variants = [
            ("(a) the record read where the title wrote it", ClampBench::Direct),
            ("(b) our clamp of the record, as now", ClampBench::Clamp),
            ("(c) only the clamp's two transitions", ClampBench::Transitions),
            ("(d) the clamp's transitions and binds around a one-thread copy", ClampBench::CopyPass),
            ("(e) all records clamped in one pass after all writers", ClampBench::Batched),
            ("(f) as (e) without the clamp", ClampBench::BatchedDirect),
        ];
        for groups in [1u32, 64] {
            // A first batch pays for first use.
            clamp_bench_run(&mut warp, ClampBench::Clamp, n, groups, &parts);
            for (name, between) in variants {
                let mut runs: Vec<f64> = (0..5).map(|_| clamp_bench_run(&mut warp, between, n, groups, &parts)).collect();
                runs.sort_by(f64::total_cmp);
                eprintln!("{groups:>3} groups {name}: {:.2} us a dispatch (median {:.2}, most {:.2})", runs[0], runs[2], runs[4]);
            }
        }
    }
}

/// The benchmark of the clamp and its barriers (ignored by default).
#[cfg(test)]
mod bench;

/// What one small draw costs this card, bare and with one thing changed
/// between every two draws: a measurement, not a check (it asserts only
/// that the card answered). The timing run of the lit scene (run 187) has
/// some 11,000 small commands a frame at 5 to 16 microseconds each, and no
/// log says whether that is what we put around a command or what the card
/// takes for one. Each variant here is 10,000 one-triangle draws into a
/// 2560x1440 target, timed on the card by one pair of timestamps around
/// the whole batch (not one per command, which would time the stamps).
///
/// Run by name, no game needed:
/// `cargo test -p victory-gpu --release -- --ignored bare_command_cost --nocapture`
#[cfg(test)]
mod bare_cost {
    use windows::Win32::Foundation::{HANDLE, RECT};
    use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    use windows::core::{Interface, s};

    use crate::host::{compile, transition};

    /// Draws in a batch.
    const DRAWS: u32 = 10_000;
    const WIDTH: u32 = 2560;
    const HEIGHT: u32 = 1440;

    /// One small triangle in the middle of the target (about 180 pixels),
    /// and two pixel programs that read one texel of a texture through a
    /// table, so that the view heap set is in use.
    const DRAW: &str = r#"
#define RS "DescriptorTable(SRV(t0))"
Texture2D<float4> image : register(t0);
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    float2 p = float2((i << 1) & 2, i & 2);
    return float4(p * 0.02 - 0.01, 0.5, 1.0);
}
[RootSignature(RS)]
float4 first(float4 at : SV_Position) : SV_Target {
    return image.Load(int3(0, 0, 0));
}
[RootSignature(RS)]
float4 second(float4 at : SV_Position) : SV_Target {
    return 1.0 - image.Load(int3(0, 0, 0));
}
"#;

    /// A compute pass of next to nothing, as our clamp of an indirect
    /// record is: one group of one thread that writes one word.
    const WORK: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer words : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void work() {
    words.Store(0, words.Load(0) + 1);
}
"#;

    /// What changes between every two draws of a batch.
    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        /// Nothing.
        Nothing,
        /// The pipeline: two alternate.
        Pipeline,
        /// A second texture goes from target to shader read and back.
        BarrierPair,
        /// The depth texture bound for testing goes from write to read or
        /// back.
        DepthMove,
        /// The pair of descriptor heaps: two pairs alternate.
        Heaps,
        /// The colour target: two alternate.
        Targets,
        /// A compute pass of ours of one group, and the pipeline back.
        Compute,
        /// The same between two waits for every earlier shader write, as
        /// the clamp records them.
        ComputeWithWaits,
    }

    struct Rig {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        submitted: u64,
        event: HANDLE,
        root: ID3D12RootSignature,
        pipelines: [ID3D12PipelineState; 2],
        work_root: ID3D12RootSignature,
        work: ID3D12PipelineState,
        words: ID3D12Resource,
        other: ID3D12Resource,
        depth: ID3D12Resource,
        /// Kept alive: the views below name them.
        _kept: Vec<ID3D12Resource>,
        _target_heaps: [ID3D12DescriptorHeap; 2],
        heap_pairs: [[Option<ID3D12DescriptorHeap>; 2]; 2],
        tables: [D3D12_GPU_DESCRIPTOR_HANDLE; 2],
        targets: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
        /// Kept with the bench: the view the depth clears go through.
        _depth_written: D3D12_CPU_DESCRIPTOR_HANDLE,
        depth_tested: D3D12_CPU_DESCRIPTOR_HANDLE,
        stamps: ID3D12QueryHeap,
        back: ID3D12Resource,
        card: String,
    }

    fn texture(
        device: &ID3D12Device,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain texture creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn buffer(
        device: &ID3D12Device,
        size: u64,
        kind: D3D12_HEAP_TYPE,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain buffer creation.
        unsafe {
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, count: u32, visible: bool) -> ID3D12DescriptorHeap {
        let flags = if visible {
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE
        } else {
            D3D12_DESCRIPTOR_HEAP_FLAG_NONE
        };
        // SAFETY: plain heap creation.
        unsafe {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count,
                    Flags: flags,
                    NodeMask: 0,
                })
                .unwrap()
        }
    }

    fn pipeline(device: &ID3D12Device, root: &ID3D12RootSignature, vs: &[u8], ps: &[u8]) -> ID3D12PipelineState {
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: the description points at live data and never releases
        // its pointer to the root signature.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                VS: code(vs),
                PS: code(ps),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Depth is tested and never written, so the texture may be
                // in the write state or in the read state under one view.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                    DepthFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                DSVFormat: DXGI_FORMAT_D32_FLOAT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc).unwrap()
        }
    }

    impl Rig {
        /// The default adapter, as the layer takes it; `None` without one
        /// or on a software adapter.
        fn new() -> Option<Self> {
            let vs = compile(DRAW, s!("corner"), s!("vs_5_1")).ok()?;
            let ps = [
                compile(DRAW, s!("first"), s!("ps_5_1")).ok()?,
                compile(DRAW, s!("second"), s!("ps_5_1")).ok()?,
            ];
            let cs = compile(WORK, s!("work"), s!("cs_5_1")).ok()?;
            // SAFETY: plain object creation on a device of our own; the
            // views are made in heaps that live as long as the rig.
            unsafe {
                let mut device: Option<ID3D12Device> = None;
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                let device = device?;
                let desc = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                    .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
                    .ok()?
                    .cast::<IDXGIAdapter1>()
                    .ok()?
                    .GetDesc1()
                    .ok()?;
                if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                    return None;
                }
                let card = String::from_utf16_lossy(&desc.Description)
                    .trim_end_matches('\0')
                    .to_owned();
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                    .ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;

                let root: ID3D12RootSignature = device.CreateRootSignature(0, &vs[..]).ok()?;
                let pipelines = [
                    pipeline(&device, &root, &vs, &ps[0]),
                    pipeline(&device, &root, &vs, &ps[1]),
                ];
                let work_root: ID3D12RootSignature = device.CreateRootSignature(0, &cs[..]).ok()?;
                let work: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&work_root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: cs.as_ptr().cast(),
                            BytecodeLength: cs.len(),
                        },
                        ..Default::default()
                    })
                    .ok()?;

                let size = (WIDTH, HEIGHT);
                let colour = |state| texture(&device, size, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, state);
                let target = [
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                    colour(D3D12_RESOURCE_STATE_RENDER_TARGET),
                ];
                let other = colour(D3D12_RESOURCE_STATE_RENDER_TARGET);
                let depth = texture(
                    &device,
                    size,
                    DXGI_FORMAT_D32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
                let image = texture(
                    &device,
                    (4, 4),
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
                let words = buffer(
                    &device,
                    64 << 10,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = buffer(
                    &device,
                    16,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_FLAG_NONE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                let mut stamps: Option<ID3D12QueryHeap> = None;
                device
                    .CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 2,
                            NodeMask: 0,
                        },
                        &mut stamps,
                    )
                    .ok()?;
                let stamps = stamps?;

                // Target and depth views.
                let rtvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
                let rtv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
                let mut targets = [rtvs.GetCPUDescriptorHandleForHeapStart(); 2];
                targets[1].ptr += rtv_step;
                device.CreateRenderTargetView(&target[0], None, targets[0]);
                device.CreateRenderTargetView(&target[1], None, targets[1]);
                let dsvs = heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 2, false);
                let dsv_step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV) as usize;
                let depth_written = dsvs.GetCPUDescriptorHandleForHeapStart();
                let mut depth_tested = depth_written;
                depth_tested.ptr += dsv_step;
                device.CreateDepthStencilView(&depth, None, depth_written);
                let tested = D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    Flags: D3D12_DSV_FLAG_READ_ONLY_DEPTH,
                    ..Default::default()
                };
                device.CreateDepthStencilView(&depth, Some(&tested), depth_tested);

                // Two pairs of shader-visible heaps: views (one view of the
                // small texture each) and samplers (none used).
                let view_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true),
                ];
                let sampler_heaps = [
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                    heap(&device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 1, true),
                ];
                for views in &view_heaps {
                    device.CreateShaderResourceView(&image, None, views.GetCPUDescriptorHandleForHeapStart());
                }
                let tables = [
                    view_heaps[0].GetGPUDescriptorHandleForHeapStart(),
                    view_heaps[1].GetGPUDescriptorHandleForHeapStart(),
                ];
                let heap_pairs = [
                    [Some(view_heaps[0].clone()), Some(sampler_heaps[0].clone())],
                    [Some(view_heaps[1].clone()), Some(sampler_heaps[1].clone())],
                ];

                // The first list: both targets and the depth texture cleared.
                list.ClearRenderTargetView(targets[0], &[0.0; 4], None);
                list.ClearRenderTargetView(targets[1], &[0.0; 4], None);
                list.ClearDepthStencilView(depth_written, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                let [first_target, second_target] = target;
                let mut rig = Rig {
                    queue,
                    allocator,
                    list,
                    fence,
                    submitted: 0,
                    event,
                    root,
                    pipelines,
                    work_root,
                    work,
                    words,
                    other,
                    depth,
                    _kept: vec![first_target, second_target, image],
                    _target_heaps: [rtvs, dsvs],
                    heap_pairs,
                    tables,
                    targets,
                    _depth_written: depth_written,
                    depth_tested,
                    stamps,
                    back,
                    card,
                };
                rig.finish();
                Some(rig)
            }
        }

        /// Closes the open list, runs it, waits for the card and opens the
        /// list again.
        fn finish(&mut self) {
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished everything recorded from it.
            unsafe {
                self.list.Close().unwrap();
                let run: ID3D12CommandList = self.list.cast().unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                WaitForSingleObject(self.event, INFINITE);
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        /// What every list starts with: a new list has nothing set.
        fn begin(&self) {
            let l = &self.list;
            // SAFETY: an open list and live objects and views.
            unsafe {
                l.SetDescriptorHeaps(&self.heap_pairs[0]);
                l.SetGraphicsRootSignature(&self.root);
                l.SetPipelineState(&self.pipelines[0]);
                l.SetGraphicsRootDescriptorTable(0, self.tables[0]);
                l.OMSetRenderTargets(1, Some(&self.targets[0]), false, Some(&self.depth_tested));
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: WIDTH as f32,
                    Height: HEIGHT as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                l.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: WIDTH as i32,
                    bottom: HEIGHT as i32,
                }]);
                // A triangle list.
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(4));
            }
        }

        /// One batch of [`DRAWS`] draws in `lists` lists run one by one,
        /// with `between` recorded before every draw: the microseconds a
        /// draw took on the card, and the milliseconds recording took.
        fn batch(&mut self, between: Between, lists: u32) -> (f64, f64) {
            let (target, read, written, tested) = (
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
                D3D12_RESOURCE_STATE_DEPTH_READ,
            );
            let started = std::time::Instant::now();
            let mut drawn = 0u32;
            for part in 0..lists {
                let l = &self.list;
                // SAFETY: an open list; our query heap; live objects.
                unsafe {
                    if part == 0 {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    }
                }
                self.begin();
                // SAFETY: an open list with everything set; live objects.
                // Every state moved is moved back within the batch (the
                // draws of a list are an even number).
                unsafe {
                    for _ in 0..DRAWS / lists {
                        let odd = (drawn % 2) as usize;
                        match between {
                            Between::Nothing => {}
                            Between::Pipeline => l.SetPipelineState(&self.pipelines[odd]),
                            Between::BarrierPair => {
                                l.ResourceBarrier(&[transition(&self.other, target, read)]);
                                l.ResourceBarrier(&[transition(&self.other, read, target)]);
                            }
                            Between::DepthMove => {
                                let (from, to) = if odd == 0 { (written, tested) } else { (tested, written) };
                                l.ResourceBarrier(&[transition(&self.depth, from, to)]);
                            }
                            Between::Heaps => {
                                l.SetDescriptorHeaps(&self.heap_pairs[odd]);
                                l.SetGraphicsRootDescriptorTable(0, self.tables[odd]);
                            }
                            Between::Targets => {
                                l.OMSetRenderTargets(1, Some(&self.targets[odd]), false, Some(&self.depth_tested));
                            }
                            Between::Compute | Between::ComputeWithWaits => {
                                let waits = between == Between::ComputeWithWaits;
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetComputeRootSignature(&self.work_root);
                                l.SetPipelineState(&self.work);
                                l.SetComputeRootUnorderedAccessView(0, self.words.GetGPUVirtualAddress());
                                l.Dispatch(1, 1, 1);
                                if waits {
                                    l.ResourceBarrier(&[super::uav_barrier()]);
                                }
                                l.SetPipelineState(&self.pipelines[0]);
                            }
                        }
                        l.DrawInstanced(3, 1, 0, 0);
                        drawn += 1;
                    }
                    if part + 1 < lists {
                        // The next list of the batch: this one is sent on
                        // its own and the list is opened again at once
                        // (the allocator is not reset before the card is
                        // done with all of them).
                        l.Close().unwrap();
                        let run: ID3D12CommandList = l.cast().unwrap();
                        self.queue.ExecuteCommandLists(&[Some(run)]);
                        l.Reset(&self.allocator, None).unwrap();
                    } else {
                        l.EndQuery(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                        l.ResolveQueryData(&self.stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &self.back, 0);
                    }
                }
            }
            let recording = started.elapsed().as_secs_f64() * 1e3;
            self.finish();
            let mut data = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: 16 };
            // SAFETY: a read-back buffer the finished list resolved two
            // timestamps into.
            let ticks = unsafe {
                self.back.Map(0, Some(&range), Some(&mut data)).unwrap();
                let stamps = std::slice::from_raw_parts(data.cast::<u64>(), 2).to_vec();
                self.back.Unmap(0, None);
                stamps[1].saturating_sub(stamps[0])
            };
            // SAFETY: a plain query of our queue.
            let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
            (ticks as f64 * 1e6 / frequency as f64 / f64::from(drawn.max(1)), recording)
        }
    }

    #[test]
    #[ignore = "a measurement on the card: run it by name with --ignored --nocapture"]
    fn bare_command_cost() {
        let Some(mut rig) = Rig::new() else {
            eprintln!("no hardware adapter, or our shaders did not compile; skipped");
            return;
        };
        eprintln!("bare command cost on {}: {DRAWS} one-triangle draws into {WIDTH}x{HEIGHT}, three batches each", rig.card);
        // The first batch pays for whatever the driver does at first use.
        rig.batch(Between::Nothing, 1);
        let variants = [
            ("(a) nothing changes between draws", Between::Nothing, 1),
            ("(b) another pipeline every draw", Between::Pipeline, 1),
            ("(c) a barrier pair on a second texture every draw", Between::BarrierPair, 1),
            ("(d) the tested depth texture moved between write and read every draw", Between::DepthMove, 1),
            ("(e) another pair of descriptor heaps every draw", Between::Heaps, 1),
            ("(f) another colour target every draw", Between::Targets, 1),
            ("(g) nothing changes, in 100 lists run one by one", Between::Nothing, 100),
            ("(h) a compute pass of ours of one group before every draw", Between::Compute, 1),
            ("(i) the same pass between two waits for earlier shader writes", Between::ComputeWithWaits, 1),
        ];
        let mut least = Vec::new();
        for (name, between, lists) in variants {
            let mut runs: Vec<(f64, f64)> = (0..3).map(|_| rig.batch(between, lists)).collect();
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            eprintln!(
                "{name}: {:.2} microseconds a draw on the card (the three: {:.2}, {:.2}, {:.2}); recording took {:.1} ms",
                runs[0].0, runs[0].0, runs[1].0, runs[2].0, runs[0].1
            );
            least.push(runs[0].0);
        }
        assert!(least.iter().all(|us| us.is_finite() && *us > 0.0), "the card gave no time for a batch");
    }
}
