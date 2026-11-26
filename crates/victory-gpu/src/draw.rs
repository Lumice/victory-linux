//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
    /// For the run of the texture pass `State::bake_sources_pass` makes
    /// before a draw of the title's skin bake: the title slots that draw
    /// samples and that wait in the queue. That run serves them alone,
    /// whatever their turn, and none of the queue's upkeep. Set and taken
    /// on the thread that records the draw only: the worker's passes
    /// (`crate::heap_worker`) never see it.
    static PASS_SOURCES: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
    /// What that run did with them: uploaded, their bytes, left because
    /// their memory is not mapped, and left because no more of their
    /// memory is mapped than at their last upload.
    static PASS_SOURCED: std::cell::Cell<[u64; 4]> = const { std::cell::Cell::new([0; 4]) };
    /// The tables a pixel shader reads as a skin bake does
    /// ([`bake_tables`]), by the shader's hash.
    static BAKE_TABLES: std::cell::RefCell<std::collections::HashMap<String, Option<BakeTables>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

#[cfg(test)]
thread_local! {
    /// Fault-injection mask for [`State::bind_heaps`] tests:
    /// bit 0: title view heap fails, bit 1: title sampler heap fails,
    /// bit 2: `memory::heap()` fails, bit 3: `fallback_samplers()` fails.
    static FAIL_BIND_HEAPS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Where a pixel shader of the title's skin bake finds what it samples
/// (fork pull request #1264, head 4c14ca41): the root parameter of its one
/// table, and in that table the dwords of its buffer of decoration records
/// and of its constants.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BakeTables {
    slot: u8,
    records: u32,
    constants: u32,
}

const BAKE_RECORD: u64 = 304;
const BAKE_CONSTANT_INDICES: [usize; 5] = [0x20, 0x30, 0x40, 0x50, 0x60];
const BAKE_RECORD_INDICES: [usize; 5] = [0, 0x10, 0x20, 0x30, 0x40];

/// [`BakeTables`] of pipeline `p`, if its pixel shader reads one table
/// with a buffer of 304-byte records and constants and nothing else
/// through tables.
fn bake_tables(p: &HostPipeline) -> Option<BakeTables> {
    let stage = p.stages.iter().find(|s| s.shader.stage == "pixel")?;
    let read = || {
        let mut tabled = stage.translated().used.iter().filter(|u| u.root == RootType::Table);
        let (a, b) = (tabled.next()?, tabled.next()?);
        if tabled.next().is_some() {
            return None;
        }
        let (records, constants) = if a.kind == ResourceType::Srv { (a, b) } else { (b, a) };
        (records.kind == ResourceType::Srv
            && u64::from(records.stride) == BAKE_RECORD
            && constants.kind == ResourceType::Cbv
            && records.slot == constants.slot)
            .then_some(BakeTables {
                slot: records.slot,
                records: records.table_offset_dwords,
                constants: constants.table_offset_dwords,
            })
    };
    BAKE_TABLES.with_borrow_mut(|known| match known.get(stage.shader.hash.as_str()) {
        Some(&tables) => tables,
        None => {
            let tables = read();
            known.insert(stage.shader.hash.clone(), tables);
            tables
        }
    })
}

/// The view heap indices a bake draw names, in order and each once, and
/// the records it walks with how many of them were read.
fn bake_named(
    constants: &[u8; 0x80],
    held: u32,
    mut record: impl FnMut(u32) -> Option<[u8; 0x44]>,
) -> (Vec<u32>, (u32, u32)) {
    let word = |bytes: &[u8], at: usize| {
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    };
    let mut named: Vec<u32> = BAKE_CONSTANT_INDICES.iter().map(|&at| word(constants, at)).collect();
    let (first, end) = (word(constants, 0x78), word(constants, 0x7c));
    let mut read = 0;
    let last = if end > first { end.saturating_add(1) } else { first };
    for i in first..last.min(held).min(first.saturating_add(256)) {
        let Some(record) = record(i) else {
            break;
        };
        named.extend(BAKE_RECORD_INDICES.iter().map(|&at| word(&record, at)));
        read += 1;
    }
    named.sort_unstable();
    named.dedup();
    (named, (end.saturating_sub(first), read))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BakeMode {
    Off,
    Count,
    Upload,
}

fn bake_sources_mode() -> (BakeMode, u64) {
    static MODE: std::sync::OnceLock<(BakeMode, u64)> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_BAKE_SOURCES").ok().as_deref().map(str::trim) {
            Some("count") => BakeMode::Count,
            Some("1") => BakeMode::Upload,
            _ => BakeMode::Off,
        };
        let mb = std::env::var("VICTORY_BAKE_SOURCES_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(64);
        if mode != BakeMode::Off {
            tracing::info!(?mode, megabytes_a_draw = mb, "skin-bake draws' own textures (VICTORY_BAKE_SOURCES)");
        }
        (mode, mb << 20)
    })
}

#[derive(Default, Debug)]
struct BakeSources {
    records: (u32, u32),
    textures: Vec<(u32, u64)>,
    ready: u32,
    queued: Vec<u32>,
    unmade: Vec<u32>,
    other: u32,
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
///
/// Off for the rest of the run from the first error the card's driver
/// reports to the system (`crate::drvwatch`): every loss of the card in a
/// run with windows was announced that way seconds ahead.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1")) && !crate::drvwatch::tripped()
}

/// Whether a record that is not on the window's walk opens a window of its
/// own at once, with the step the title was last seen to walk that
/// argument buffer by (`VICTORY_WINDOW_JUMP=1`; `alt`: twenty seconds
/// with, twenty without, in turn, each change said in the log). Off by
/// default. Needs [`windows`].
///
/// Run 243 counted, per frame, 2,370 indirect commands read from a window
/// and 2,370 clamped by a pass of ours; 960 of those passes were for
/// records "off the window's walk": the title draws a few records one
/// after the other and then jumps to another place in the same argument
/// buffer, some 480 times a frame. The record after a jump was clamped
/// alone (its step is not known from one record), and the one after it
/// opened a window of sixteen: two passes a jump, each one a trip of the
/// card from drawing to compute and back (9 microseconds in the game).
///
/// With the switch the step of the last window that draws did read from
/// is remembered with its argument buffer, kind and stride, and a record
/// that would be clamped alone on that buffer opens sixteen records at
/// that step instead: what the next record would have opened anyway, one
/// record earlier, so no more of the list's budget is spent than before.
/// If no draw reads from a window opened that way before the next pass,
/// the step is forgotten until a walk shows it again: a title that draws
/// lone records all over a buffer gets what it had.
fn jump_windows() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_WINDOW_JUMP").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "a record off the window's walk opens a window at the remembered step from now (VICTORY_WINDOW_JUMP=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Whether a single record that misses its window is gathered: given a
/// slot that the list's prelude fills in one pass with the list's other
/// such records, in place of a pass of ours in front of its draw
/// (`crate::indirect::gather`; `VICTORY_INDIRECT_GATHER=1`; `alt`: twenty
/// seconds with, twenty without, in turn, each change said in the log).
/// Off by default. Needs [`windows`].
fn gathers() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_INDIRECT_GATHER").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "single indirect records are gathered for their list's prelude from now (VICTORY_INDIRECT_GATHER=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// The records of a window opened at a remembered step ([`jump_windows`]):
/// what the record after a lone one opens.
const WINDOW_JUMP: u32 = 16;

/// What a record that would be clamped alone opens instead, if the step
/// its argument buffer is walked by is remembered: that step and how many
/// records (never past the buffer, of which `left` bytes are left from
/// the record on). None if nothing is remembered for this buffer, kind
/// and stride, or no second record fits.
fn jump_window(remembered: Option<(u64, u32, u32, u32)>, (copy, kind, stride): (u64, u32, u32), left: u64) -> Option<(u32, u32)> {
    let (c, k, s, step) = remembered?;
    if (c, k, s) != (copy, kind, stride) || step == 0 {
        return None;
    }
    let fit = (left / u64::from(step)).min(u64::from(WINDOW_JUMP)) as u32;
    (fit > 1).then_some((step, fit))
}

/// Diagnostics of [`windows`]: indirect commands since the last line, by
/// what became of their clamp. In order: read from a window (no pass of
/// ours); then clamped by a pass of ours because: it is a dispatch; it
/// asks for more than one record; it has a count buffer; its shaders can
/// store to buffers; it is the list's first; there was no window on its
/// argument buffer (another buffer, kind or stride, or the window was
/// ended); its record does not continue the window's walk; it is past the
/// window's end (the next window: as meant). And the records those passes
/// clamped in all; the passes that opened a window at a remembered step
/// ([`jump_windows`]), and those of them no draw read from; the commands
/// that read a gathered record ([`gathers`]: no pass of ours either), and
/// those that asked for one and got none (the list no longer gathers, or
/// its set is full).
#[cfg(feature = "diagnostics")]
pub(crate) static WINDOW_WHY: [std::sync::atomic::AtomicU64; 14] = [const { std::sync::atomic::AtomicU64::new(0) }; 14];

/// The line of [`WINDOW_WHY`], per frame over `frames` frames.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_line(frames: f64) {
    let n: Vec<f64> = WINDOW_WHY.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    let g: Vec<f64> = crate::indirect::GATHER_NONE.iter().map(|n| n.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames.max(1.0)).collect();
    tracing::info!(
        "indirect commands per frame by their clamp: {:.0} read from a window (no pass of ours); a pass of ours for {:.0}: {:.0} dispatches, {:.0} of more than one record, {:.0} with a count \
         buffer, {:.0} whose shaders can store to buffers, {:.0} first on their list, {:.0} with no window on their argument buffer, {:.0} off the window's walk, {:.0} past the window's end; \
         {:.0} records clamped by those passes; {:.0} of the passes opened a window at a remembered step (VICTORY_WINDOW_JUMP=1), {:.0} of those windows were read by no draw; \
         {:.0} read a record gathered for their list's prelude (VICTORY_INDIRECT_GATHER=1), {:.0} asked for one and got none          (no fit for the clamp {:.0}, the list had stopped gathering {:.0}, too many buffers {:.0}, the set full {:.0}, no buffer {:.0})",
        n[0],
        n[1..9].iter().sum::<f64>(),
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        n[8],
        n[9],
        n[10],
        n[11],
        n[12],
        n[13],
        g[0],
        g[1],
        g[2],
        g[3],
        g[4],
    );
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// With [`jump_windows`]: the argument buffer (its copy's number), kind
    /// and stride of the last window of several records that a draw read
    /// from, and that window's step.
    walk_step: Option<(u64, u32, u32, u32)>,
    /// Whether [`State::window`] was opened at the remembered step, and
    /// whether a draw has read from it since.
    window_jumped: bool,
    window_read: bool,
    /// Diagnostics: the argument buffer and the offset of the indirect
    /// command before this one on the list.
    #[cfg(feature = "diagnostics")]
    last_indirect: (u64, u64),
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// `None` once the heaps the host list has are not known: `wanted`'s
    /// `Some` pairs never equal it, so the next bind rebinds.
    host_heaps: Option<[usize; 2]>,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), u32>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
}

/// The key of our own view heap (`crate::memory::heap`) among the title's.
const MEMORY_HEAP: usize = crate::memory::OURS;

/// The sampler heap we bind when the title binds none (a value no title heap
/// address takes).
const SAMPLERS_OURS: usize = usize::MAX;

/// Gives dynamic slots back to the title heap or our fallback view heap.
fn release_list_dynamic(heap: usize, first: u32, n: u32) {
    match (heap, (heap == MEMORY_HEAP).then(crate::memory::heap).flatten()) {
        (MEMORY_HEAP, Some(ours)) => ours.release(first, n),
        (MEMORY_HEAP, None) => {}
        _ => crate::descriptor::release_dynamic(heap, first, n),
    }
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            release_list_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// Records that what is on the host list cannot be assumed any more (the
    /// list was cut or recorded to directly): the heaps, root signatures and
    /// pipeline are set again before the next draw or dispatch.
    pub(crate) fn host_state_lost(&mut self) {
        // A `None` pair differs from every `wanted`, including
        // `[MEMORY_HEAP, SAMPLERS_OURS]` (#2881 / PR #3039).
        (self.host_pipeline, self.host_roots, self.host_heaps) = (0, [0; 2], None);
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            release_list_dynamic(heap, first, n);
        }
        self.fresh_tables.clear();
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
/// Per host heap, for [`State::heap_buffers`]: its passes so far, and the
/// host copy and range each slot's buffer view reads. (At the module's
/// level so that the marked pass can have this one start anew:
/// [`State::heap_buffers_marked`].)
type Ranges = std::collections::HashMap<u32, (std::sync::Arc<crate::shadow::Shadow>, u64, u64)>;
static RANGES: std::sync::Mutex<Option<std::collections::HashMap<usize, (u64, Ranges)>>> =
    std::sync::Mutex::new(None);
/// Per host heap, for [`State::heap_buffers_marked`]: what the marked pass
/// keeps (`VICTORY_HEAP_PASS_MARKED`; nothing while that is unset).
type Marked = crate::heap_pass::Picked<std::sync::Arc<crate::shadow::Shadow>>;
static MARKED: std::sync::Mutex<Option<std::collections::HashMap<usize, Marked>>> = std::sync::Mutex::new(None);
#[cfg(test)]
static TEST_BEFORE_MARKED_MIRROR: std::sync::Mutex<Option<std::sync::Arc<dyn Fn(u32) + Send + Sync>>> =
    std::sync::Mutex::new(None);

#[cfg(test)]
fn set_test_before_marked_mirror_hook(
    hook: Option<std::sync::Arc<dyn Fn(u32) + Send + Sync>>,
) {
    *TEST_BEFORE_MARKED_MIRROR
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = hook;
}
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Where the pass over textures picked by index records its uploads: into
/// a list of the title's, or into lists of the thread that runs it ahead.
pub(crate) enum Into<'a> {
    List(&'a HostList),
    Ahead(&'a mut crate::heap_worker::Batch),
}
/// Of [`HEAP_BUFFER_MICROS`], the microseconds of the pass over textures
/// picked by index that runs inside it (`heap_textures`), and the buffer
/// slots the pass over buffer views looked at; since the last frame line.
pub(crate) static HEAP_PASS_PARTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    #[cfg(feature = "diagnostics")]
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        return Some(gpu);
    }
    if crate::host::list_reuse() {
        return list.fill_scratch(address as *const u8, len);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize);
    Some(gpu)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut rtvs = Vec::new();
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            rtvs.push(host.rtv(Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some(host.dsv(texture, record.depth_desc().as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_state_lost();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        // The title address of the buffer view at that dword of the table.
        let address = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::buffer_range(&view))
                .map_or(0, |range| range.0),
            _ => 0,
        };
        if address == 0 {
            once!(slot, dword, "a shader takes the address of a buffer view that is not there: it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(&self, list: &HostList, compute: bool, writes: bool) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => crate::memory::heap(),
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        crate::memory::ready(list, heap, &addresses, &constants, writes)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            // A view that writes neither plane keeps the texture readable:
            // the depth read state, together with the shader read states
            // if this draw's shaders read the same texture (the write state
            // put it out of the state those views need, and a move to it
            // and back for every such draw).
            let state = if self.depth_state == DEPTH_READ {
                let (tested, read) = TESTED_DEPTH.get();
                if read && tested == self.depth {
                    DEPTH_READ | SHADER_RESOURCE
                } else {
                    DEPTH_READ
                }
            } else {
                DEPTH_WRITE
            };
            crate::list::ensure_state(list, self.depth as This, state);
        }
        true
    }

    /// The heaps a list must have bound before a root signature that indexes
    /// them directly is set: the title's of each kind, and ours for a kind
    /// it binds none of — D3D12 requires a heap of both kinds to be bound
    /// before such a signature (debug layer id 1419), and breaking that
    /// rule removes the device on NVIDIA.
    fn wanted(title: [usize; 2], memory_heap: bool) -> [usize; 2] {
        let sampler = if title[1] != 0 {
            title[1]
        } else {
            SAMPLERS_OURS
        };
        let views = if memory_heap { MEMORY_HEAP } else { title[0] };
        [views, sampler]
    }

    /// Gives the host list the title's heaps (or our fallbacks) when they differ.
    /// Returns `false` (dropping the draw/dispatch before binding a root
    /// signature) if either required shader-visible heap kind cannot be obtained.
    fn bind_heaps(&mut self, list: &HostList, memory_heap: bool) -> bool {
        let want = Self::wanted(self.heaps, memory_heap);
        if self.host_heaps == Some(want) {
            return true;
        }
        #[cfg(test)]
        let fail_mask = FAIL_BIND_HEAPS.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let fail_mask = 0u8;

        let view_host = if want[0] == MEMORY_HEAP {
            if fail_mask & (1 << 2) != 0 {
                None
            } else {
                crate::memory::heap()
            }
        } else if want[0] != 0 && fail_mask & (1 << 0) == 0 {
            let heap = crate::descriptor::heap(want[0] as This);
            (!heap.samplers()).then(|| heap.host()).flatten()
        } else {
            None
        };
        let Some(view_host) = view_host else {
            if want[0] == MEMORY_HEAP {
                once!("no view heap of ours to bind");
            } else {
                once!("a title view heap has no host heap: the draw is dropped");
            }
            return false;
        };

        let sampler_host = if want[1] == SAMPLERS_OURS {
            if fail_mask & (1 << 3) != 0 {
                None
            } else {
                crate::descriptor::fallback_samplers()
            }
        } else if want[1] != 0 && fail_mask & (1 << 1) == 0 {
            let heap = crate::descriptor::heap(want[1] as This);
            heap.samplers().then(|| heap.host()).flatten()
        } else {
            None
        };
        let Some(sampler_host) = sampler_host else {
            if want[1] == SAMPLERS_OURS {
                once!("no sampler heap of ours to bind");
            } else {
                once!("a title sampler heap has no host heap: the draw is dropped");
            }
            return false;
        };

        if want[0] == MEMORY_HEAP {
            tracing::debug!("the title binds no view heap: binding ours");
        }
        if want[1] == SAMPLERS_OURS {
            tracing::debug!("the title binds no sampler heap: binding ours");
        }
        if want[0] != MEMORY_HEAP
            && want[0] != 0
            && let Some(held) = crate::heap_worker::HeldHeap::from_alive(want[0] as This)
        {
            list.keep_lease(std::sync::Arc::new(held));
        }
        if want[1] != SAMPLERS_OURS
            && want[1] != 0
            && let Some(held) = crate::heap_worker::HeldHeap::from_alive(want[1] as This)
        {
            list.keep_lease(std::sync::Arc::new(held));
        }
        list.keep(&view_host.heap);
        list.keep(&sampler_host.heap);
        let heaps = [Some(view_host.heap.clone()), Some(sampler_host.heap.clone())];
        // SAFETY: an open list with one view and one sampler shader-visible heap.
        unsafe { list.list.SetDescriptorHeaps(&heaps) };
        self.host_heaps = Some(want);
        self.host_roots = [0; 2];
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if !self.bind_heaps(list, self.heaps[0] == 0) {
            return false;
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            list.used_pipeline(&p.name);
            // The title may release the pipeline before it submits the list.
            // (`VICTORY_LIST_REUSE`: kept at the list's first bind of it only.)
            if !crate::host::list_reuse() || list.first_bind(p.pso.as_raw() as usize) {
                list.keep(&p.pso);
                list.keep(&p.root);
            }
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            let made = self.tables(list, &t.used, &t.host.root_indexed_views, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                let mut values = vec![0u32; dwords as usize];
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let (heap_key, host) = match self.heaps[0] {
            0 => (MEMORY_HEAP, crate::memory::heap()),
            h => {
                let heap = crate::descriptor::heap(h as This);
                (std::ptr::from_ref(heap) as usize, heap.host())
            }
        };
        let Some(host) = host else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (heap_key, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let (heap_key, host) = match self.heaps[0] {
            0 => (MEMORY_HEAP, crate::memory::heap()),
            h => {
                let heap = crate::descriptor::heap(h as This);
                (std::ptr::from_ref(heap) as usize, heap.host())
            }
        };
        let Some(host) = host else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (heap_key, address.unwrap_or(0) | u64::from(biased) << 63);
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = host.dynamic(1) else {
                    return false;
                };
                self.dynamic.push((key.0, index, 1));
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        // `VICTORY_HEAP_PASS_MARKED` (off unless set): the pass that looks
        // only at marked slots, in place of everything below.
        if crate::heap_pass::marked() {
            self.heap_buffers_marked(list, heap, host, frame);
            return Some(gpu);
        }
        // (`alt`, the marked pass's turn just over: the host copies it
        // kept are let go.)
        if crate::heap_pass::marked_paused() {
            *MARKED.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        let started = std::time::Instant::now();
        // Per host heap: the host copy and range each slot's buffer view
        // reads, kept from pass to pass. Only the slots written since the
        // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
        // at best); all of them every 16 passes, because a view of a
        // released resource goes stale without a write, and a slot written
        // before its memory had a host copy is only made then.
        let mut kept = RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let (passes, ranges) = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_insert_with(|| (0, Ranges::new()));
        let changed = host.buffer_changes();
        let slots = if *passes % 16 == 0 {
            ranges.clear();
            host.buffer_slots()
        } else {
            changed
        };
        *passes += 1;
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        HEAP_PASS_PARTS[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
        for (n, &index) in slots.iter().enumerate() {
            ranges.remove(&index);
            let Some(handle) = heap.handle(index) else {
                continue;
            };
            let Some(view) = host.mirror(index, handle, true) else {
                continue;
            };
            // Every 64 views while the device lives (a cheap query).
            if alive
                && n % 64 == 63
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                alive = false;
                GONE.store(true, Ordering::Relaxed);
                let last: Vec<String> = slots[n - 63..=n]
                    .iter()
                    .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                crate::host::log_removal_context();
            }
            // The copy the slot shows (`buffer_copy`), not the one the
            // view's range alone would find.
            let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else {
                continue;
            };
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            ranges.insert(index, (shadow, address, address + len));
        }
        let views = ranges.len() as u32;
        // Per host copy, the span its picked views cover.
        let mut spans: std::collections::HashMap<usize, (std::sync::Arc<crate::shadow::Shadow>, u64, u64)> =
            std::collections::HashMap::new();
        for (shadow, from, to) in ranges.values() {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
            span.1 = span.1.min(*from);
            span.2 = span.2.max(*to);
        }
        drop(kept);
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        // Memory that is not write-watched is copied whole by every refresh.
        // It was once refreshed only every 120 frames (unmapped pages read
        // one by one cost 14 GB a frame in run 11, before they were
        // remembered): streamed geometry then drew from stale buffers, and
        // the garbage ended runs (the card stopped answering 14-90 frames
        // into the opening cutscene; with every frame it ran on). The pass
        // costs some 30 ms a frame this way.
        static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        for (shadow, from, to) in spans.values() {
            if shadow.unwatched() {
                // By the copy's number: a copy made where one let go was
                // (`shadow::let_go_idle`) has never been refreshed.
                let key = shadow.id() as usize;
                // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
                static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let every = *EVERY.get_or_init(|| {
                    std::env::var("VICTORY_UNWATCHED_FRAMES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1)
                });
                match whole.get(&key) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            }
            shadow.refresh(list, *from, to - from);
        }
        let textures_began = std::time::Instant::now();
        if !crate::heap_worker::kick(heap) {
            Self::heap_textures(Into::List(list), heap, host);
        }
        HEAP_PASS_PARTS[0].fetch_add(textures_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::info!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index"
            );
        }
        Some(gpu)
    }

    /// [`State::heap_buffers`]' pass with `VICTORY_HEAP_PASS_MARKED`
    /// (`crate::heap_pass`, after fork pull request #523): a slot is looked
    /// at again only when its view was written, the table entry its record
    /// names was freed, its record in title memory is not the one seen at
    /// its last look, or it found no host copy (every 16 passes); every slot
    /// every 256 passes. A copy's span is worked out again only when one of
    /// its slots went. What follows the slots (the refreshes, the textures,
    /// the counts) is the other pass's, line for line.
    fn heap_buffers_marked(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
    ) {
        let started = std::time::Instant::now();
        let mut kept = MARKED.lock().unwrap_or_else(|e| e.into_inner());
        let heaps = kept.get_or_insert_with(Default::default);
        // `alt`, back from the other pass's turn: what is kept here is from
        // before it, and it took the heap's changes meanwhile. Both start
        // anew: this one now, the other at its next turn (with no entry it
        // begins at pass 0, which looks at every slot).
        if crate::heap_pass::RESUMED.swap(false, Ordering::Relaxed) {
            heaps.clear();
            *RANGES.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        // One list of freed table entries for all heaps: each heap's pass is told.
        let forgotten = crate::descriptor::take_forgotten();
        for picked in heaps.values_mut() {
            picked.note_forgotten(forgotten.as_deref());
        }
        let ranges = heaps.entry(std::ptr::from_ref(host) as usize).or_insert_with(|| Marked::new(false));
        let changed = host.buffer_changes();
        let record = |index: u32| heap.handle(index).and_then(crate::descriptor::try_record_at);
        let slots = ranges.plan(changed, || host.buffer_slots(), record, crate::descriptor::record_entry);
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        HEAP_PASS_PARTS[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
        // Of the slots looked at, those whose record is the one seen at
        // their last look (a view written again as it was).
        let mut same = 0u64;
        for (n, &index) in slots.iter().enumerate() {
            let Some(handle) = heap.handle(index) else {
                ranges.forget(index);
                continue;
            };
            let was_tracked = ranges.is_tracked(index);
            let prev_record = ranges.record_of(index);
            #[cfg(test)]
            if let Some(hook) = TEST_BEFORE_MARKED_MIRROR
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                hook(index);
            }
            // Read and mirror fault-safely under one `made` lock acquisition: a
            // temporarily inaccessible page keeps an `orphans(..., None)` marker
            // even if access vanished between `plan()` and `mirror_record()`.
            let (record, view) = match host.mirror_record(index, handle, true) {
                crate::descriptor::host::MirrorRecord::Unreadable { tracked_buffer } => {
                    if was_tracked || tracked_buffer {
                        ranges.orphan(index, None, None);
                    } else {
                        ranges.forget(index);
                    }
                    continue;
                }
                crate::descriptor::host::MirrorRecord::Readable { record, view } => (record, view),
            };
            let entry = crate::descriptor::record_entry(record);
            same += u64::from(prev_record == Some(record));
            ranges.forget(index);
            let Some(view) = view else {
                continue;
            };
            // Every 64 views while the device lives (a cheap query).
            if alive
                && n % 64 == 63
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                alive = false;
                GONE.store(true, Ordering::Relaxed);
                let last: Vec<String> = slots[n - 63..=n]
                    .iter()
                    .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(why, slot = index, "the host device went while buffer views of the heap were made; one of: {last:#?}");
                crate::host::log_removal_context();
            }
            // The copy the slot shows (`buffer_copy`), not the one the
            // view's range alone would find.
            let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else {
                // A buffer view whose memory has no host copy (yet): tried
                // again every 16 passes. (Other views: left out until
                // written, as in the other pass.)
                if crate::descriptor::host::buffer_range(&view).is_some_and(|(_, len)| len > 0) {
                    ranges.orphan(index, Some(record), entry);
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            if host.shows(index, &shadow.buffer) == Some(false) {
                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
            }
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            ranges.keep(index, key, &shadow, address, address + len, record, entry);
        }
        let views = ranges.views() as u32;
        // Per host copy, the span its picked views cover.
        let spans = ranges.spans();
        drop(kept);
        let bytes: u64 = spans.iter().map(|s| s.2 - s.1).sum();
        // Memory that is not write-watched is copied whole by every refresh
        // (see the other pass).
        static WHOLE: std::sync::Mutex<Option<std::collections::HashMap<usize, u64>>> = std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        for (shadow, from, to) in &spans {
            if shadow.unwatched() {
                let key = shadow.id() as usize;
                // `VICTORY_UNWATCHED_FRAMES` sets the interval (1: every frame).
                static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let every = *EVERY.get_or_init(|| {
                    std::env::var("VICTORY_UNWATCHED_FRAMES")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(1)
                });
                match whole.get(&key) {
                    Some(&last) if frame < last + every => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            }
            shadow.refresh(list, *from, *to - *from);
        }
        let textures_began = std::time::Instant::now();
        if !crate::heap_worker::kick(heap) {
            Self::heap_textures(Into::List(list), heap, host);
        }
        HEAP_PASS_PARTS[0].fetch_add(textures_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        // Every 256 passes: how many of the slots looked at held the record
        // of their last look (what a further cut could leave alone).
        static SEEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
        SEEN[1].fetch_add(slots.len() as u64, Ordering::Relaxed);
        SEEN[2].fetch_add(same, Ordering::Relaxed);
        if SEEN[0].fetch_add(1, Ordering::Relaxed) % 256 == 255 {
            tracing::info!(
                "the marked pass over the heap's buffer views (VICTORY_HEAP_PASS_MARKED), its last 256 passes: {} slots looked at, {} of them held the record seen at their last look; {} views kept now",
                SEEN[1].swap(0, Ordering::Relaxed),
                SEEN[2].swap(0, Ordering::Relaxed),
                views,
            );
        }
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::info!(
                slots = slots.len(),
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views of the heap made ready for shaders that pick them by index (the marked pass)"
            );
        }
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    /// Then, for a draw of the title's skin bake, what
    /// `VICTORY_BAKE_SOURCES` asks for its own textures
    /// ([`State::bake_sources_pass`]).
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        if compute {
            return;
        }
        self.early_textures_budgeted(list, p);
        if bake_sources_mode().0 != BakeMode::Off {
            self.bake_sources_pass(list, p);
        }
    }

    /// [`State::early_textures`]' runs within budgets of their own.
    fn early_textures_budgeted(&self, list: &HostList, p: &HostPipeline) {
        let (early_ms, bake_ms) = early_budgets();
        if early_ms == 0 && bake_ms == 0 {
            return;
        }
        // Before `FRAME.swap`: a draw without a non-sampler heap (or with
        // one that has no host heap yet) must not use up the frame's first
        // look, or the frame's early pass never runs.
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let bake = bake && left > 0;
        // What can wait for a later list is the worker's.
        if !bake && crate::heap_worker::kick(heap) {
            return;
        }
        let _pass = crate::heap_worker::on().then(crate::heap_worker::urgent);
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some(budget));
        Self::heap_textures(Into::List(list), heap, host);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// For a draw of the title's skin bake (any pixel shader with the
    /// bake's tables, [`bake_tables`]): the textures it samples by index,
    /// read from its own constants and records, after the budgeted runs
    /// above.
    fn bake_sources_pass(&self, list: &HostList, p: &HostPipeline) {
        let (mode, _) = bake_sources_mode();
        let Some(tables) = bake_tables(p) else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let Some(sources) = self.bake_sources(tables, heap, host) else {
            return;
        };
        let waiting = !sources.queued.is_empty() || !sources.unmade.is_empty();
        let mut done = [0u64; 4];
        let mut skipped = false;
        if mode == BakeMode::Upload && waiting {
            if crate::resource::room() {
                let _pass = crate::heap_worker::on().then(crate::heap_worker::urgent);
                host.texture_slots_requeue(&sources.unmade, crate::frame::current());
                PASS_SOURCES.set(Some(sources.queued.iter().chain(&sources.unmade).copied().collect()));
                PASS_SOURCED.set([0; 4]);
                PASS_BUDGET.set(Some((0, 0)));
                Self::heap_textures(Into::List(list), heap, host);
                PASS_BUDGET.set(None);
                PASS_SOURCES.set(None);
                done = PASS_SOURCED.get();
            } else {
                skipped = true;
            }
        }
        Self::log_bake_sources(p, &sources, done, Self::bake_missing(&sources, host), skipped);
    }

    /// The textures a draw of the title's skin bake samples ([`BakeTables`]).
    fn bake_sources(
        &self,
        tables: BakeTables,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) -> Option<BakeSources> {
        let Some(&Root::Table(table)) = self.roots_ref(false).get(usize::from(tables.slot)) else {
            return None;
        };
        let View::Constant(constants, size) = crate::descriptor::view(table + u64::from(tables.constants) * 4)?
        else {
            return None;
        };
        let mut words = [0u8; 0x80];
        if (size as usize) < words.len() || !crate::host::read_into(constants as *const u8, &mut words) {
            return None;
        }
        let (address, len) = crate::descriptor::view(table + u64::from(tables.records) * 4)
            .and_then(|view| crate::descriptor::host::clamped_buffer_range(&view))
            .unwrap_or((0, 0));
        let held = u32::try_from(len / BAKE_RECORD).unwrap_or(u32::MAX);
        let (named, records) = bake_named(&words, held, |i| {
            let mut record = [0u8; 0x44];
            crate::host::read_into((address + u64::from(i) * BAKE_RECORD) as *const u8, &mut record).then_some(record)
        });
        let mut sources = BakeSources { records, ..Default::default() };
        let mut textures = Vec::new();
        for index in named {
            let Some(handle) = heap.handle(index) else {
                continue;
            };
            if crate::descriptor::view(handle).is_some_and(|view| crate::descriptor::host::is_texture_view(&view)) {
                textures.push((index, handle));
            }
        }
        let indices: Vec<u32> = textures.iter().map(|t| t.0).collect();
        sources.queued = host.texture_slots_queued(&indices).into_iter().map(|q| q.0).collect();
        sources.textures = textures;
        for &(index, handle) in &sources.textures {
            if sources.queued.contains(&index) {
                continue;
            }
            if host.texture_slot_made_from(index, handle) {
                sources.ready += 1;
            } else if let Some(View::Placed(false, resource, desc)) = crate::descriptor::view(handle)
                && crate::texture::mapped_bytes(
                    (u64::from(desc[10]) | u64::from(desc[11]) << 32) as *const u8,
                    crate::resource::placed_bytes(&resource).unwrap_or(1) as usize,
                ) > 0
            {
                sources.unmade.push(index);
            } else {
                sources.other += 1;
            }
        }
        Some(sources)
    }

    fn bake_missing(sources: &BakeSources, host: &crate::descriptor::host::HostHeap) -> u64 {
        let missing = |&&(index, handle): &&(u32, u64)| {
            !host.texture_slot_made_from(index, handle)
                && matches!(
                    crate::descriptor::view(handle),
                    Some(View::Placed(false, resource, desc)) if crate::texture::mapped_bytes(
                        (u64::from(desc[10]) | u64::from(desc[11]) << 32) as *const u8,
                        crate::resource::placed_bytes(&resource).unwrap_or(1) as usize,
                    ) > 0
                )
        };
        sources.textures.iter().filter(missing).count() as u64
    }

    fn log_bake_sources(p: &HostPipeline, sources: &BakeSources, done: [u64; 4], missing: u64, skipped: bool) {
        static TOTALS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
        static LINES: AtomicU64 = AtomicU64::new(0);
        static SAID_MS: AtomicU64 = AtomicU64::new(0);
        let waiting = sources.queued.len() as u64;
        let unmade = sources.unmade.len() as u64;
        let [uploaded, bytes, unmapped, as_before] = done;
        for (total, now) in TOTALS.iter().zip([
            1,
            u64::from(missing > 0),
            waiting,
            unmade,
            missing,
            uploaded,
            bytes,
            u64::from(skipped),
        ]) {
            total.fetch_add(now, Ordering::Relaxed);
        }
        let frame = crate::frame::current();
        if missing > 0 && LINES.fetch_add(1, Ordering::Relaxed) < 64 {
            let pixel = p.stages.iter().find(|s| s.shader.stage == "pixel").map_or("", |s| s.shader.hash.as_str());
            tracing::warn!(
                frame,
                pixel,
                records = sources.records.0,
                records_read = sources.records.1,
                textures = sources.textures.len(),
                on_the_card = sources.ready,
                waiting,
                made_stale = unmade,
                the_host_s_own = sources.other,
                uploaded,
                kilobytes = bytes >> 10,
                as_far_as_mapped_already = as_before,
                not_mapped = unmapped,
                skipped_no_room = skipped,
                sampled_wrong = missing,
                "a skin-bake draw samples textures that are not on the card (VICTORY_BAKE_SOURCES)"
            );
        }
        let now = crate::host::now_ms();
        let said = SAID_MS.load(Ordering::Relaxed);
        if now.saturating_sub(said) >= 1000
            && SAID_MS.compare_exchange(said, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            let [draws, short, waited, stale, wrong, ups, up_bytes, no_room] =
                TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bake_draws = draws,
                draws_sampling_wrong = short,
                sources_waiting = waited,
                made_stale = stale,
                sampled_wrong = wrong,
                uploaded = ups,
                megabytes = up_bytes >> 20,
                skipped_no_room = no_room,
                "skin-bake draws and their own textures, so far (VICTORY_BAKE_SOURCES)"
            );
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    /// On a thread of its own the pass records into lists of its own, and
    /// the slots show what they upload from then on
    /// (`crate::heap_worker`).
    pub(crate) fn heap_textures(
        mut into: Into<'_>,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        /// Bytes of texture memory staged per frame.
        static PER_FRAME_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let per_frame: u64 = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192)
        }) << 20;
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        let mut room = crate::resource::room();
        let sources = PASS_SOURCES.take();
        let only = sources.is_some();
        let mut since_asked = 0u64;
        if !room && !only {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        if !only {
            if room {
                host.texture_slots_room(frame);
            }
            host.texture_slots_remapped(frame);
            host.texture_views_remade();
            if room {
                host.texture_slots_waiting(frame);
            }
        }
        let due = match &sources {
            Some(slots) => host.texture_slots_queued(slots),
            None => {
                let (due, census) = host.texture_slots_due(frame, 4096);
                #[cfg(feature = "diagnostics")]
                host.placed_slot_census();
                HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
                for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
                    count.store(now, Ordering::Relaxed);
                }
                Self::card_accounting(heap, host, frame, room);
                due
            }
        };
        let sourced_at_most = bake_sources_mode().1;
        let mut sourced_bytes = 0u64;
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = if only { 100 } else { now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1) };
        let took = if matches!(into, Into::Ahead(_)) { took.max(100) } else { took };
        let most = (4000 / took).clamp(16, 256);
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && due.len() >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        struct WorkerMadeGuard(bool);
        impl Drop for WorkerMadeGuard {
            fn drop(&mut self) {
                if self.0 {
                    crate::heap_worker::abandon_worker_made();
                }
            }
        }
        let began = std::time::Instant::now();
        for (index, write) in due {
            if only {
                if sourced_bytes >= sourced_at_most {
                    once!("a skin-bake draw samples more than VICTORY_BAKE_SOURCES_MB of textures not on the card yet: the rest take their turn");
                    break;
                }
            } else if SPENT.load(Ordering::Relaxed) >= bytes_at_most || began.elapsed() > span {
                break;
            }
            let ahead = matches!(into, Into::Ahead(_));
            if ahead && crate::heap_worker::make_way() {
                break;
            }
            let mut worker_guard = WorkerMadeGuard(ahead);
            let record = heap.handle(index).and_then(crate::descriptor::view_and_key);
            let _held = match &record {
                Some((View::Shader(object, _), _)) if ahead => {
                    let held = crate::resource::hold(*object as This);
                    if held.is_none() {
                        host.texture_slot_done(index, write, None);
                        continue;
                    }
                    held
                }
                _ => None,
            };
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                if crate::texture::fingerprint(at, len) == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    tracing::warn!(
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            if let Some((View::Placed(false, resource, desc), _)) = &record {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    if only {
                        let [uploaded, bytes, unmapped, as_before] = PASS_SOURCED.get();
                        PASS_SOURCED.set([uploaded, bytes, unmapped + 1, as_before]);
                    }
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                if mapped < len {
                    if mapped <= host.texture_slot_mapped(index)
                        && !(only
                            && !heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)))
                    {
                        if only {
                            let [uploaded, bytes, unmapped, as_before] = PASS_SOURCED.get();
                            PASS_SOURCED.set([uploaded, bytes, unmapped, as_before + 1]);
                        }
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            if let Some((View::Shader(object, _), _)) = &record
                && crate::resource::is_live_texture(*object as This)
                && !crate::resource::title_fills(*object as This)
            {
                host.texture_slot_done(index, write, None);
                continue;
            }
            if !room {
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle));
                if !has_its_texture {
                    refused += 1;
                    if full_card_pass() {
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            let view = match &into {
                Into::List(_) => heap.handle(index).and_then(|handle| host.mirror(index, handle, true)),
                Into::Ahead(_) => record.as_ref().map(|(view, _)| view.clone()),
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let Some(resource_hold) = crate::resource::hold(resource) else {
                host.texture_slot_done(index, write, None);
                continue;
            };
            let title_fills = crate::resource::host_resource(resource).is_some_and(crate::texture::title_written);
            if !title_fills {
                host.texture_slot_done(index, write, None);
                continue;
            }
            let tabled = crate::texture::is_staged(resource);
            if let Some(view) = &view {
                match &mut into {
                    Into::List(list) => readable(list, sampled.kind, view),
                    Into::Ahead(batch) => {
                        let Some(list) = batch.list() else {
                            return;
                        };
                        readable(list, sampled.kind, view);
                        if crate::resource::has_ahead_pending_flag(resource) {
                            crate::heap_worker::note_made_texture(resource);
                        }
                        batch.take_worker_made();
                        worker_guard.0 = false;
                        if let (Some(handle), Some((_, key))) = (heap.handle(index), &record) {
                            batch.publish(index, handle, *key, Some(resource_hold.clone()));
                        }
                    }
                }
            }
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource).unwrap_or((0, true));
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if only {
                let [uploaded, was, unmapped, as_before] = PASS_SOURCED.get();
                let staged = if tabled { 0 } else { bytes };
                PASS_SOURCED.set([uploaded + 1, was + staged, unmapped, as_before]);
                sourced_bytes += staged;
            }
            if tabled {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            if let Into::Ahead(batch) = &mut into {
                batch.uploaded(bytes);
            }
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room();
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + RECHECK_FRAMES[0], (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Whether the shaders of the pipeline bound now can store to buffers
    /// (or the pipeline is not known): a draw with them may write the
    /// arguments of draws after it, which ends a list's gathering
    /// (`crate::indirect::gather`). The same test keeps such a draw out of
    /// a window ([`windows`]).
    fn may_store(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        list.gather_close();
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // A program that walks ray-tracing structures nothing has built.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)".to_owned());
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            #[cfg(feature = "diagnostics")]
            self.list_dropped_roots([x, y, z]);
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_off("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        self.ambient(list, p);
    }

    /// `ClearUnorderedAccessViewUint` or `...Float` (`float`): the view the
    /// title made at `cpu` (its CPU handle; the GPU one names the same view
    /// in the bound heap) cleared to `values` on the host, through a
    /// dynamic slot of the bound view heap that the list holds until reset.
    /// The AMD upscaler DLL clears its buffers and textures this way.
    /// (After upstream Marvisak/VIctory 0b35b7f.)
    pub(crate) fn clear_unordered(
        &mut self,
        list: &HostList,
        cpu: u64,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    ) {
        let Some(view @ (View::Unordered(..) | View::Placed(true, ..))) = crate::descriptor::view(cpu) else {
            once!("an unordered access clear of a slot without a view");
            return;
        };
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let (Some(heap), Some(host)) = (heap, crate::host::host()) else {
            once!("an unordered access clear without a bound view heap");
            return;
        };
        let Some(visible) = heap.host() else { return };
        if !self.bind_heaps(list, false) {
            return;
        }
        let Some(slot) = visible.dynamic(1) else {
            return;
        };
        let Some((at, resource)) = host.clear_view().and_then(|at| {
            visible.make_clear_view(slot, &view, at).map(|resource| (at, resource))
        }) else {
            visible.release(slot, 1);
            once!("an unordered access clear of a view the host cannot make");
            return;
        };
        self.dynamic
            .push((std::ptr::from_ref(heap) as usize, slot, 1));
        // What the clear writes to a buffer's host copy goes back to title
        // memory, as a shader's stores do.
        self.window = None;
        list.gather_close();
        let stores = STORES.replace(true);
        readable(list, ResourceType::Uav, &view);
        STORES.set(stores);
        list.keep(&resource);
        let gpu = visible.gpu_handle(slot);
        // SAFETY: an open list; both slots view the live resource.
        unsafe {
            if float {
                let values = values.map(f32::from_bits);
                list.list
                    .ClearUnorderedAccessViewFloat(gpu, at, &resource, &values, rects);
            } else {
                list.list
                    .ClearUnorderedAccessViewUint(gpu, at, &resource, &values, rects);
            }
        }
    }

    /// After a dispatch of `p`: the ambient light (`crate::ambient`), if it
    /// is the program that resolves the indirect light or the last that
    /// writes reflections. If a pass was recorded, the list's heaps, root
    /// signature and pipeline are ours, so the next draw or dispatch sets
    /// the title's again.
    fn ambient(&mut self, list: &HostList, p: &HostPipeline) {
        if crate::ambient::level().is_none() {
            return;
        }
        let Some(stage) = p
            .stages
            .first()
            .filter(|s| s.shader.resolves_light || s.shader.ends_reflections)
        else {
            return;
        };
        let view = |kind: ResourceType, (slot, offset): (u8, u32)| {
            let u = stage.translated().used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(u.slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
        };
        let recorded = if stage.shader.resolves_light {
            match view(ResourceType::Uav, crate::ambient::LIGHT) {
                Some(View::Unordered(light, ..)) if light != 0 => {
                    let depth = match view(ResourceType::Srv, crate::ambient::DEPTH) {
                        Some(View::Shader(r, _)) if r != 0 => Some(r as This),
                        _ => None,
                    };
                    crate::ambient::raise(list, light as This, depth)
                }
                _ => {
                    once!("no ambient light: the light resolve's tables are not as expected");
                    false
                }
            }
        } else {
            match view(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                Some(View::Unordered(r, ..)) if r != 0 => crate::ambient::hold(list, r as This),
                _ => false,
            }
        };
        if recorded {
            self.host_pipeline = 0;
            self.host_roots = [0; 2];
            self.host_heaps = None;
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x, 1, 1) };
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some((view, deferred_hold)) = host.mirror_for_draw(index, handle) {
            if let Some(repair_hold) = deferred_hold {
                readable_deferred(list, u.kind, repair_hold.ptr());
                list.defer_host(move || {
                    let _hold = &repair_hold;
                });
            } else if view.ahead_pending_texture().is_none() {
                readable(list, u.kind, &view);
                // Up to date by this draw: not the texture pass's to make.
                if crate::descriptor::host::is_texture_view(&view) {
                    host.texture_slot_tabled(index, true);
                }
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        indexed: &[RootIndexedView],
        compute: bool,
    ) -> Vec<(u8, u32)> {
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        let mut fresh: Vec<u8> = used
            .iter()
            .filter(tables)
            .filter(|u| u.kind == ResourceType::Cbv)
            .map(|u| u.slot)
            .collect();
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if fresh.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                fresh.push(u.slot);
            }
        }
        fresh.sort_unstable();
        fresh.dedup();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute);
            }
        }
        let mut made = Vec::new();
        for slot in fresh {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = indexed
                .iter()
                .filter(|index| index.table_slot == slot)
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8)
                .chain(selected.last().copied())
                .max()
                .unwrap_or(0)
                + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }.hash(&mut h);
                }
                (table, n, h.finish())
            };
            if let Some(&first) = self.fresh_tables.get(&key) {
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        if let Some(repair_hold) = view.hold_ahead_pending_for_repair() {
                            readable_deferred(list, u.kind, repair_hold.ptr());
                            list.defer_host(move || {
                                let _hold = &repair_hold;
                            });
                        } else if view.ahead_pending_texture().is_none() {
                            readable(list, u.kind, &view);
                        }
                    }
                }
                for k in selected {
                    if entries.iter().any(|u| u.table_offset_dwords / 8 == k) {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        if let Some(repair_hold) = view.hold_ahead_pending_for_repair() {
                            readable_deferred(list, kind, repair_hold.ptr());
                            list.defer_host(move || {
                                let _hold = &repair_hold;
                            });
                        } else if view.ahead_pending_texture().is_none() {
                            readable(list, kind, &view);
                        }
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, first, n));
            let mut had_deferred = false;
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                let used = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        let Some((gpu, to)) = list.scratch(u64::from(size)) else {
                            host.null_constant_at(index);
                            continue;
                        };
                        list.defer_fill(to, address as *const u8, size as usize);
                        host.constant_at(index, gpu, size);
                    }
                    Some(view) => {
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(repair_hold) = host.make_at(index, &view) {
                            had_deferred = true;
                            if let Some(kind) = kind {
                                readable_deferred(list, kind, repair_hold.ptr());
                            }
                            let heap_hold = crate::heap_worker::hold_heap(heap);
                            let view_copy = view.clone();
                            let ran = std::sync::atomic::AtomicBool::new(false);
                            list.defer_host(move || {
                                let _hold = &repair_hold;
                                if !ran.swap(true, Ordering::AcqRel)
                                    && let Some(host_heap) = heap_hold.heap().host()
                                {
                                    let _ = host_heap.make_at(index, &view_copy);
                                }
                            });
                        } else {
                            if let Some(kind) = kind
                                && view.ahead_pending_texture().is_none()
                            {
                                readable(list, kind, &view);
                            }
                            // The title's slot is a table's: out of the queue
                            // of textures picked by index if the draw read it
                            // (its texture is up to date now), and made in
                            // place as the texture pass would have made it,
                            // for a shader that picks it by index all the same.
                            if let Some(title) = title_first
                                && crate::descriptor::host::is_texture_view(&view)
                                && view.ahead_pending_texture().is_none()
                            {
                                host.texture_slot_tabled(title + k, kind.is_some());
                                if kind.is_some() {
                                    host.mirror(title + k, table + u64::from(k) * 32, true);
                                }
                            }
                        }
                    }
                    None => {
                        if used.is_some_and(|u| u.kind == ResourceType::Cbv) {
                            host.null_constant_at(index);
                        } else {
                            host.make_null(index);
                        }
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            if !had_deferred {
                self.fresh_tables.insert(key, first);
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading();
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        self.window = None;
        if self.may_store() {
            list.gather_close();
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        // A program that walks ray-tracing structures nothing has built:
        // dropped before the argument clamp, like a skipped one.
        if crate::pipeline::walk_held(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why("a walk of ray-tracing structures that are not built (VICTORY_BVH_HOLD=1)".to_owned());
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        let first_on_list = list.first_use(WINDOW_USE);
        if !windowed || first_on_list {
            self.window = None;
        }
        if !windowed {
            // A dispatch, or shaders that store to buffers: arguments may
            // be written from here on.
            list.gather_close();
        }
        // Diagnostics: why this command gets a pass of ours, if it does.
        #[cfg(feature = "diagnostics")]
        let why_not = if !windows() {
            usize::MAX
        } else if kind == DISPATCH {
            1
        } else if max != 1 {
            2
        } else if count.is_some() {
            3
        } else if !windowed {
            4
        } else if first_on_list {
            5
        } else {
            match &self.window {
                None => 6,
                Some(w) if !(w.copy == args.id() && w.kind == kind && w.stride == stride) => 6,
                Some(w) if offset >= w.base && (offset - w.base) % u64::from(w.step) == 0 => 8,
                Some(_) => 7,
            }
        };
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step));
        // A record that misses its window: a slot the list's prelude fills,
        // if the list still gathers ([`gathers`]).
        let gathered = if hit.is_none() && windowed && gathers() {
            let slot = crate::indirect::gather(list, (&args.buffer, args.id()), offset, (kind, stride));
            #[cfg(feature = "diagnostics")]
            WINDOW_WHY[if slot.is_some() { 12 } else { 13 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            slot
        } else {
            None
        };
        let (bounded, at) = match (hit, gathered) {
            (Some((scratch, at, step)), _) => {
                // Diagnostics of windows: the record clamped again and
                // compared (`crate::indirect::window_check`).
                if crate::indirect::window_check()
                    && crate::indirect::check_hit(
                        list,
                        (&args.buffer, offset),
                        (kind, step),
                        &scratch,
                        at,
                    )
                {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                #[cfg(feature = "diagnostics")]
                WINDOW_WHY[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if !self.window_read {
                    self.window_read = true;
                    if let Some(w) = self.window.as_ref().filter(|w| w.records > 1) {
                        self.walk_step = Some((w.copy, w.kind, w.stride, w.step));
                    }
                }
                (scratch, at)
            }
            (None, Some((scratch, at))) => {
                // The record's bytes are up to date when the list is
                // submitted, as for a record clamped in the list.
                args.refresh(list, arguments, len);
                // Diagnostics of windows, for gathered records too: the
                // record clamped again here and compared.
                if crate::indirect::window_check() && crate::indirect::check_hit(list, (&args.buffer, offset), (kind, stride), &scratch, at) {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                }
                (scratch, at)
            }
            (None, None) => {
                // A window opened at the remembered step that no draw read
                // from: the title does not walk here by that step.
                if self.window_jumped && !self.window_read {
                    self.walk_step = None;
                    #[cfg(feature = "diagnostics")]
                    WINDOW_WHY[11].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.window_jumped = false;
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                // A record that would be clamped alone, on a buffer whose
                // step is remembered: the window the next record would
                // open, opened here ([`jump_windows`]).
                let (step, records) = match (windowed && records == 1 && jump_windows())
                    .then(|| jump_window(self.walk_step, (args.id(), kind, stride), args.left(arguments)))
                    .flatten()
                {
                    Some(jumped) => {
                        self.window_jumped = true;
                        #[cfg(feature = "diagnostics")]
                        WINDOW_WHY[10].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        jumped
                    }
                    None => (step, records),
                };
                self.window_read = false;
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                #[cfg(feature = "diagnostics")]
                if why_not < WINDOW_WHY.len() {
                    WINDOW_WHY[why_not].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    WINDOW_WHY[9].fetch_add(u64::from(records), std::sync::atomic::Ordering::Relaxed);
                    // One in 256 of the draws that miss their window, said:
                    // where the record lies against the window and against
                    // the record drawn before it.
                    if (6..=8).contains(&why_not) {
                        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 256 == 0 {
                            let (last_copy, last_offset) = self.last_indirect;
                            tracing::info!(
                                "a window miss (one in 256): cause {why_not}, kind {kind}, stride {stride}, buffer {} offset {offset:#x} ({} left); the command before it on the list: buffer {last_copy} offset \
                                 {last_offset:#x} (this one is {} bytes on); the window it missed: {}; clamped now: {records} records at step {step}",
                                args.id(),
                                args.left(arguments),
                                offset as i64 - last_offset as i64,
                                match &self.window {
                                    Some(w) => format!("buffer {} kind {} stride {} base {:#x} step {} records {} (this record is {} bytes from its base)", w.copy, w.kind, w.stride, w.base, w.step, w.records, offset as i64 - w.base as i64),
                                    None => "none".to_string(),
                                }
                            );
                        }
                    }
                }
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        #[cfg(feature = "diagnostics")]
        {
            self.last_indirect = (args.id(), offset);
        }
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            self.ambient(list, p);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// Records intra-list state transitions and `self.states` prelude tracking
/// for a draw that reads or writes a worker-created texture before the
/// worker's upload list is published, without re-triggering staging uploads.
fn readable_deferred(list: &HostList, kind: ResourceType, tex: This) {
    const UNORDERED_ACCESS: u32 = 0x8;
    match kind {
        ResourceType::Srv => {
            if let Some(source) = crate::resource::alias_of(tex) {
                let _ = crate::texture::alias(list, tex, &source);
            }
            list.twin_use(tex, false, false);
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == tex as usize {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, tex, state);
        }
        ResourceType::Uav => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(tex);
            if !list.twin_use(tex, true, true) {
                crate::list::ensure_state(list, tex, UNORDERED_ACCESS);
            }
        }
        ResourceType::Cbv | ResourceType::Sampler | ResourceType::Other(_) => {}
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            let Some(held_res) = crate::resource::hold_resource(*resource as This) else {
                return;
            };
            let res = held_res.ptr();
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(res)
                .is_some_and(|source| crate::texture::alias(list, res, &source));
            if !aliased
                && let Some(t) = crate::resource::host_resource(res)
                && crate::texture::title_written(t)
            {
                crate::texture::upload(list, res, t);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(res, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, res, state);
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(res) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            let Some(held_res) = crate::resource::hold_resource(*resource as This) else {
                return;
            };
            let res = held_res.ptr();
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(res);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(res, true, true) {
                crate::list::ensure_state(list, res, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Lock-free draw, dispatch, and heap-worker summary (`stallwatch`).
pub(crate) fn summary() -> String {
    let drawn = DRAWN.load(Ordering::Relaxed);
    let dispatched = DISPATCHED.load(Ordering::Relaxed);
    let dropped = DROPPED.load(Ordering::Relaxed);
    let passes = HEAP_BUFFER_PASSES.load(Ordering::Relaxed);
    let queued = HEAP_TEXTURES_QUEUE[0].load(Ordering::Relaxed);
    let due = HEAP_TEXTURES_QUEUE[1].load(Ordering::Relaxed);
    let away = HEAP_TEXTURES_QUEUE[2].load(Ordering::Relaxed);
    let [busy, _, worker_lists, shown, ..] =
        crate::heap_worker::STATS.each_ref().map(|s| s.load(Ordering::Relaxed));
    format!(
        "drawn={drawn} dispatched={dispatched} dropped={dropped} heap_passes={passes} tex_q={queued}(due={due},away={away}) worker_lists={worker_lists} worker_shown={shown} worker_ms={:.0}",
        busy as f64 / 1e6
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A root signature that indexes the heaps directly needs one of each
    /// kind bound before it is set: our sampler heap stands in for a title
    /// that binds none, which a compute list that only reads views does.
    #[test]
    fn a_list_without_a_sampler_heap_gets_ours() {
        // The title binds both: nothing of ours.
        assert_eq!(State::wanted([0x10, 0x20], false), [0x10, 0x20]);
        // Views only: our sampler heap after them.
        assert_eq!(State::wanted([0x10, 0], false), [0x10, SAMPLERS_OURS]);
        // Neither, with our view heap needed: ours of both kinds.
        assert_eq!(State::wanted([0, 0], true), [MEMORY_HEAP, SAMPLERS_OURS]);
        // A title sampler heap stays whatever the views are.
        assert_eq!(State::wanted([0, 0x20], true), [MEMORY_HEAP, 0x20]);
    }

    /// `Default` and `host_state_lost` leave `host_heaps == None`, which matches
    /// no pair `wanted` can make — including `[MEMORY_HEAP, SAMPLERS_OURS]`
    /// (#2881 / PR #3039).
    #[test]
    fn a_lost_host_state_matches_no_wanted_heaps() {
        let mut state = State::default();
        assert_eq!(state.host_heaps, None);
        state.host_state_lost();
        assert_eq!(state.host_heaps, None);
        for views in [0, 0x10] {
            for samplers in [0, 0x20] {
                for memory_heap in [false, true] {
                    assert_ne!(
                        state.host_heaps,
                        Some(State::wanted([views, samplers], memory_heap))
                    );
                }
            }
        }
    }

    #[test]
    fn a_lone_record_opens_a_window_at_the_remembered_step() {
        // (a mesh dispatch is kind 10, a draw kind 0)
        let remembered = Some((7u64, 10u32, 12u32, 32u32));
        // the same buffer, kind and stride: sixteen records at the title's step
        assert_eq!(jump_window(remembered, (7, 10, 12), 1 << 20), Some((32, 16)));
        // never past the buffer: 100 bytes left hold three records 32 apart
        assert_eq!(jump_window(remembered, (7, 10, 12), 100), Some((32, 3)));
        // one record fits: nothing to open
        assert_eq!(jump_window(remembered, (7, 10, 12), 40), None);
        // another buffer, kind or stride, or nothing remembered: alone, as before
        assert_eq!(jump_window(remembered, (8, 10, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 0, 12), 1 << 20), None);
        assert_eq!(jump_window(remembered, (7, 10, 16), 1 << 20), None);
        assert_eq!(jump_window(None, (7, 10, 12), 1 << 20), None);
    }

    #[test]
    fn marked_heap_pass_handles_placed_unmap_raw_sync_and_pass_256() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGE: usize = crate::watch::PAGE;
        const SLOTS_PER_PAGE: usize = PAGE / 32;
        const HEAP_SLOTS: u32 = (2 * SLOTS_PER_PAGE) as u32;
        const READ_SLOTS: &str = r#"
#define RS "RootConstants(num32BitConstants=1, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), SRV(t2), UAV(u0)"
cbuffer Args : register(b0) { uint slot1_byte_offset; }
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer strides : register(t2);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    dst.Store(0, src0.Load(0));
    dst.Store(4, src1.Load(0));
    dst.Store(8, strides.Load(0));
    dst.Store(12, strides.Load(slot1_byte_offset));
}
"#;
        struct MarkedReset;
        impl Drop for MarkedReset {
            fn drop(&mut self) {
                crate::heap_pass::TEST_FORCE_MARKED.store(0, Ordering::Relaxed);
                crate::descriptor::host::set_test_clear_unreadable_hook(None);
                crate::descriptor::host::set_test_after_copied_snapshot_hook(None);
                set_test_before_marked_mirror_hook(None);
            }
        }
        let _reset = MarkedReset;

        let Some(host) = crate::host::test_host() else {
            return;
        };

        // 2-page placed view heap (`2 * PAGE`: slot `SLOTS_PER_PAGE` starts page 2).
        // SAFETY: private write-watched allocation freed at the end of the test.
        let heap_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!heap_mem.is_null());
        let h = crate::descriptor::test_create_heap(0, HEAP_SLOTS, heap_mem as u64, (2 * PAGE) as u64);
        assert_eq!(crate::descriptor::heap(h).index(heap_mem as u64), Some(0));
        let host_heap = crate::descriptor::heap(h).host().expect("host view heap");
        let host_heap_ptr = std::ptr::from_ref(host_heap) as usize;

        // Two private title buffers plus an orphan buffer registered mid-test.
        // SAFETY: private write-watched allocations freed at the end of the test.
        let buf_a = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        let buf_b = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        let buf_orphan = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!buf_a.is_null() && !buf_b.is_null() && !buf_orphan.is_null());
        crate::shadow::register_buffer(buf_a as usize, buf_a as u64, PAGE as u64, false);
        crate::shadow::register_buffer(buf_b as usize, buf_b as u64, PAGE as u64, false);

        // Tabled resource + SRV in slot 2 so `descriptor::forget` invalidation is exercised.
        let mut tabled_res: This = std::ptr::null();
        let tabled_heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let tabled_res_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let tabled_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: (PAGE / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let srv_words: [u32; 10] = unsafe {
            std::ptr::from_ref(&tabled_srv_desc)
                .cast::<[u32; 10]>()
                .read_unaligned()
        };
        let hr = crate::resource::create_committed(
            std::ptr::null(),
            std::ptr::from_ref(&tabled_heap_props).cast(),
            0,
            std::ptr::from_ref(&tabled_res_desc).cast(),
            0,
            std::ptr::null(),
            std::ptr::from_ref(&ID3D12Resource::IID).cast(),
            &mut tabled_res,
        );
        assert_eq!(hr, crate::object::S_OK);

        let placed_res_desc = {
            let mut r = [0u32; 14];
            r[0] = 1;
            r[4] = PAGE as u32;
            r[6] = 1;
            r[7] = 1 | (1 << 16);
            r[11] = 1;
            r
        };
        let placed_desc_for = |va: u64| {
            let mut d = [0u32; 16];
            d[..10].copy_from_slice(&srv_words);
            d[10] = va as u32;
            d[11] = (va >> 32) as u32;
            d
        };

        let slot_handle = |slot: usize| heap_mem as u64 + (slot * 32) as u64;
        let desc_a = placed_desc_for(buf_a as u64);
        crate::descriptor::create_placed_srv(std::ptr::null(), &placed_res_desc, &desc_a, slot_handle(0));
        let mut scratch = [0u8; 32];
        let desc_b = placed_desc_for(buf_b as u64);
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_desc,
            &desc_b,
            scratch.as_mut_ptr() as u64,
        );
        // Raw byte copy into `SLOTS_PER_PAGE` (start of page 2), mirrored via `sync_heaps`.
        // SAFETY: both `scratch` and page 2 start hold 32 bytes inside committed memory.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch.as_ptr(), heap_mem.add(PAGE), 32);
        }
        crate::descriptor::create_srv(std::ptr::null(), tabled_res, &srv_words, slot_handle(2));
        crate::descriptor::sync_heaps();

        let code = crate::host::compile_hlsl(READ_SLOTS, "marked_heap_read", "main", "cs_5_1")
            .expect("HLSL compute shader");
        let uav_heap_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let uav_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut uav_out: Option<ID3D12Resource> = None;
        // SAFETY: live device creating default UAV buffer.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature =
                host.device.CreateRootSignature(0, &code).expect("root signature");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("compute pso");
            host.device
                .CreateCommittedResource(
                    &uav_heap_props,
                    D3D12_HEAP_FLAG_NONE,
                    &uav_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut uav_out,
                )
                .expect("uav_out");
            (root, pso)
        };
        let uav_out = uav_out.unwrap();
        let readback = host.read_back_buffer(16).unwrap();

        let mut state = State::default();
        state.set_heaps(&[h]);

        let run_pass_and_read = |mode: u8, val_a: u32, val_b: u32, pass_only: bool| -> [u32; 4] {
            crate::heap_pass::TEST_FORCE_MARKED.store(mode, Ordering::Relaxed);
            // SAFETY: writing within private committed buffers `buf_a` and `buf_b`.
            unsafe {
                buf_a.cast::<u32>().write_volatile(val_a);
                buf_b.cast::<u32>().write_volatile(val_b);
            }
            crate::frame::bump_for_test();
            let list = host.new_list().unwrap();
            let strides_gpu = state.heap_buffers(&list).expect("heap_buffers strides SRV");
            if !pass_only {
                let heaps = [Some(host_heap.heap.clone())];
                // SAFETY: open list, live heap, root signature, PSO, strides SRV, and UAV output buffer.
                unsafe {
                    list.list.SetDescriptorHeaps(&heaps);
                    list.list.SetComputeRootSignature(&root);
                    list.list.SetPipelineState(&pso);
                    list.list.SetComputeRoot32BitConstant(0, (SLOTS_PER_PAGE * 4) as u32, 0);
                    list.list.SetComputeRootDescriptorTable(1, host_heap.gpu_handle(0));
                    list.list
                        .SetComputeRootDescriptorTable(2, host_heap.gpu_handle(SLOTS_PER_PAGE as u32));
                    list.list.SetComputeRootShaderResourceView(3, strides_gpu);
                    list.list.SetComputeRootUnorderedAccessView(4, uav_out.GetGPUVirtualAddress());
                    list.list.Dispatch(1, 1, 1);
                }
            }
            list.close();
            host.execute(&[&list]);
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            if pass_only {
                return [0; 4];
            }
            let copy_list = host.new_list().unwrap();
            // SAFETY: previous execute decayed `uav_out` back to COMMON for readback.
            unsafe {
                copy_list.list.CopyBufferRegion(&readback, 0, &uav_out, 0, 16);
            }
            copy_list.close();
            host.execute(&[&copy_list]);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: 16-byte readback completed and fenced.
            unsafe {
                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let words = mapped.cast::<[u32; 4]>().read_unaligned();
                readback.Unmap(0, None);
                words
            }
        };

        // Parity between marked (`2`) and unmarked (`1`) passes.
        assert_eq!(
            run_pass_and_read(2, 0x1111_0001, 0x2222_0002, false),
            [0x1111_0001, 0x2222_0002, 1, 1]
        );
        assert!(host_heap.made(0));
        assert!(host_heap.made(SLOTS_PER_PAGE as u32));
        assert_eq!(
            run_pass_and_read(1, 0x3333_0003, 0x4444_0004, false),
            [0x3333_0003, 0x4444_0004, 1, 1]
        );
        assert_eq!(
            run_pass_and_read(2, 0x5555_0005, 0x6666_0006, false),
            [0x5555_0005, 0x6666_0006, 1, 1]
        );

        // Releasing tabled resource triggers `descriptor::forget` -> next marked pass unmakes slot 2.
        crate::heap_pass::TEST_FORCE_MARKED.store(2, Ordering::Relaxed);
        crate::object::slot::<extern "system" fn(This) -> u32>(tabled_res, 0x10)(tabled_res);
        run_pass_and_read(2, 0x5555_0005, 0x6666_0006, true);
        assert!(!host_heap.made(2), "released tabled SRV must be cleared in marked pass");

        // Temporarily mark page 2 `PAGE_NOACCESS` across both `ORPHANS_EVERY` (16) and
        // `FULL_EVERY` (256), then restore `PAGE_READWRITE` with unchanged descriptor bytes
        // and WITHOUT calling `sync_heaps()` or `create_placed_srv()`: marked pass recovers at once.
        let mut old_prot = 0u32;
        // SAFETY: protects second page of our private heap allocation.
        unsafe {
            assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old_prot), 0);
        }
        crate::heap_pass::TEST_FORCE_MARKED.store(2, Ordering::Relaxed);
        for _ in 0..260 {
            let list = host.new_list().unwrap();
            crate::frame::bump_for_test();
            assert!(state.heap_buffers(&list).is_some());
            list.close();
        }
        let while_noaccess = run_pass_and_read(2, 0x7777_0007, 0x8888_0008, false);
        assert!(host_heap.made(0));
        assert!(!host_heap.made(SLOTS_PER_PAGE as u32), "inaccessible slot must read null");
        assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));
        assert_eq!(while_noaccess, [0x7777_0007, 0, 1, 0]);
        // SAFETY: restores read/write protection on unchanged page 2 descriptor bytes.
        unsafe {
            assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_READWRITE, &mut old_prot), 0);
        }
        let after_restore_marked = run_pass_and_read(2, 0x1212_0001, 0x3434_0002, false);
        assert!(
            host_heap.made(SLOTS_PER_PAGE as u32),
            "marked pass must recover unchanged descriptor after restored access without rewrite"
        );
        assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(1));
        assert_eq!(after_restore_marked, [0x1212_0001, 0x3434_0002, 1, 1]);

        // Unmarked pass (`mode = 1`) must also recover unchanged descriptor bytes across `PAGE_NOACCESS` -> `PAGE_READWRITE`.
        assert_eq!(
            run_pass_and_read(1, 0x3535_0003, 0x4646_0004, false),
            [0x3535_0003, 0x4646_0004, 1, 1]
        );
        // SAFETY: protects page 2 while unmarked pass runs 17 passes (crossing `passes % 16 == 0`).
        unsafe {
            assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old_prot), 0);
        }
        crate::heap_pass::TEST_FORCE_MARKED.store(1, Ordering::Relaxed);
        for _ in 0..17 {
            let list = host.new_list().unwrap();
            crate::frame::bump_for_test();
            assert!(state.heap_buffers(&list).is_some());
            list.close();
        }
        assert_eq!(
            run_pass_and_read(1, 0x5656_0005, 0x6767_0006, false),
            [0x5656_0005, 0, 1, 0]
        );
        assert!(!host_heap.made(SLOTS_PER_PAGE as u32));
        assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));
        // SAFETY: restores read/write protection on unchanged page 2 descriptor bytes.
        unsafe {
            assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_READWRITE, &mut old_prot), 0);
        }
        for _ in 0..17 {
            let list = host.new_list().unwrap();
            crate::frame::bump_for_test();
            assert!(state.heap_buffers(&list).is_some());
            list.close();
        }
        assert!(
            host_heap.made(SLOTS_PER_PAGE as u32),
            "unmarked pass must recover unchanged descriptor on 16-pass scan after restored access"
        );
        assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(1));
        assert_eq!(
            run_pass_and_read(1, 0x7878_0007, 0x8989_0008, false),
            [0x7878_0007, 0x8989_0008, 1, 1]
        );
        assert_eq!(
            run_pass_and_read(2, 0x7979_0009, 0x8A8A_000A, false),
            [0x7979_0009, 0x8A8A_000A, 1, 1]
        );

        // Concurrent `clear_unreadable` vs `mirror` stride race: pausing inside `clear_unreadable`
        // must serialize against a remirror on another thread so `stride_at` is never overwritten with 0.
        {
            use std::sync::{Arc, Condvar, Mutex};
            use std::sync::atomic::AtomicBool;
            use std::time::{Duration, Instant};

            let entered = Arc::new(AtomicBool::new(false));
            let release = Arc::new((Mutex::new(false), Condvar::new()));
            crate::descriptor::host::set_test_clear_unreadable_hook(Some(Arc::new({
                let entered = entered.clone();
                let release = release.clone();
                move |idx| {
                    if idx == SLOTS_PER_PAGE as u32 {
                        entered.store(true, Ordering::Release);
                        let mut ok = release.0.lock().unwrap();
                        let t0 = Instant::now();
                        while !*ok && t0.elapsed() < Duration::from_secs(5) {
                            ok = release.1.wait_timeout(ok, Duration::from_secs(1)).unwrap().0;
                        }
                    }
                }
            })));
            std::thread::scope(|scope| {
                let clear_t = scope.spawn(|| {
                    assert!(host_heap.clear_unreadable(SLOTS_PER_PAGE as u32));
                });
                let wait_t = Instant::now();
                while !entered.load(Ordering::Acquire) && wait_t.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                assert!(entered.load(Ordering::Acquire));

                let handle = slot_handle(SLOTS_PER_PAGE);
                let mirror_t = scope.spawn(move || {
                    host_heap.mirror(SLOTS_PER_PAGE as u32, handle, true)
                });
                std::thread::sleep(Duration::from_millis(15));
                *release.0.lock().unwrap() = true;
                release.1.notify_all();
                clear_t.join().unwrap();
                assert!(mirror_t.join().unwrap().is_some());
            });
            crate::descriptor::host::set_test_clear_unreadable_hook(None);
            assert!(host_heap.made(SLOTS_PER_PAGE as u32));
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(1));
            assert_eq!(
                run_pass_and_read(2, 0xAAAA_1001, 0xBBBB_2002, false),
                [0xAAAA_1001, 0xBBBB_2002, 1, 1]
            );
        }

        // Second-read gap: page becomes `PAGE_NOACCESS` AFTER `plan()` read it and right BEFORE
        // `mirror_record()`. Must keep orphan tracking and recover in ONE pass when access returns.
        {
            use std::sync::Arc;
            use std::sync::atomic::AtomicBool;

            let flipped = Arc::new(AtomicBool::new(false));
            set_test_before_marked_mirror_hook(Some(Arc::new({
                let flipped = flipped.clone();
                let target = heap_mem as usize + PAGE;
                move |idx| {
                    if idx == SLOTS_PER_PAGE as u32
                        && !flipped.swap(true, Ordering::AcqRel)
                    {
                        let mut prev = 0u32;
                        // SAFETY: protects second page of private heap allocation mid-pass.
                        unsafe {
                            assert_ne!(VirtualProtect(target as *mut _, PAGE, PAGE_NOACCESS, &mut prev), 0);
                        }
                    }
                }
            })));
            // `changed` queue entry triggered when page 2 is still readable for `plan()`
            // using a distinct `NumElements` so `made[SLOTS_PER_PAGE] != key`.
            let srv_gap = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: (PAGE / 4 - 1) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let mut desc_b_gap = [0u32; 16];
            // SAFETY: `D3D12_SHADER_RESOURCE_VIEW_DESC` fits in 40 bytes (`[u32; 10]`).
            desc_b_gap[..10].copy_from_slice(&unsafe {
                std::ptr::from_ref(&srv_gap).cast::<[u32; 10]>().read_unaligned()
            });
            desc_b_gap[10] = buf_b as u64 as u32;
            desc_b_gap[11] = ((buf_b as u64) >> 32) as u32;
            crate::descriptor::create_placed_srv(
                std::ptr::null(),
                &placed_res_desc,
                &desc_b_gap,
                slot_handle(SLOTS_PER_PAGE),
            );
            let gap_noaccess = run_pass_and_read(2, 0xCCCC_3003, 0xDDDD_4004, false);
            set_test_before_marked_mirror_hook(None);
            assert!(flipped.load(Ordering::Acquire));
            assert!(!host_heap.made(SLOTS_PER_PAGE as u32));
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));
            assert_eq!(gap_noaccess, [0xCCCC_3003, 0, 1, 0]);

            // Restore read access WITHOUT rewriting descriptor bytes and verify 1-pass recovery.
            // SAFETY: restores read/write protection on unchanged page 2 descriptor bytes.
            unsafe {
                assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_READWRITE, &mut old_prot), 0);
            }
            let gap_recovered = run_pass_and_read(2, 0xEEEE_5005, 0xFFFF_6006, false);
            assert!(
                host_heap.made(SLOTS_PER_PAGE as u32),
                "second-read unreadable slot must recover in a single pass once readable"
            );
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(1));
            assert_eq!(gap_recovered, [0xEEEE_5005, 0xFFFF_6006, 1, 1]);
        }

        // Snapshot race (`sync_heaps` vs unreadable clear): `sync_heaps()` snapshots readable page 2
        // (`mirror_copied_page`), then pauses before `made` while page 2 turns `PAGE_NOACCESS` and
        // `heap_buffers_marked` clears the slot. Resuming `sync_heaps()` must not restore stale
        // words or stride from its snapshot, `mirror_copied` must also return false while
        // `PAGE_NOACCESS`, and restoring `PAGE_READWRITE` must recover in one pass.
        {
            use std::sync::{Arc, Condvar, Mutex};
            use std::sync::atomic::AtomicBool;
            use std::time::{Duration, Instant};

            let srv_sync_race = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: 0,
                        NumElements: (PAGE / 4 - 2) as u32,
                        StructureByteStride: 0,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    },
                },
            };
            let mut desc_b_sync_race = [0u32; 16];
            // SAFETY: `D3D12_SHADER_RESOURCE_VIEW_DESC` fits in 40 bytes (`[u32; 10]`).
            desc_b_sync_race[..10].copy_from_slice(&unsafe {
                std::ptr::from_ref(&srv_sync_race).cast::<[u32; 10]>().read_unaligned()
            });
            desc_b_sync_race[10] = buf_b as u64 as u32;
            desc_b_sync_race[11] = ((buf_b as u64) >> 32) as u32;
            let mut scratch_race = [0u8; 32];
            crate::descriptor::create_placed_srv(
                std::ptr::null(),
                &placed_res_desc,
                &desc_b_sync_race,
                scratch_race.as_mut_ptr() as u64,
            );
            // SAFETY: raw byte copy of a distinct placed SRV into page 2 start triggers write-watch
            // for `sync_heaps` without going through `HostHeap::mirror`.
            unsafe {
                std::ptr::copy_nonoverlapping(scratch_race.as_ptr(), heap_mem.add(PAGE), 32);
            }

            let entered = Arc::new(AtomicBool::new(false));
            let release = Arc::new((Mutex::new(false), Condvar::new()));
            crate::descriptor::host::set_test_after_copied_snapshot_hook(Some(Arc::new({
                let entered = entered.clone();
                let release = release.clone();
                move |idx| {
                    if idx == SLOTS_PER_PAGE as u32 {
                        entered.store(true, Ordering::Release);
                        let mut ok = release.0.lock().unwrap();
                        let t0 = Instant::now();
                        while !*ok && t0.elapsed() < Duration::from_secs(5) {
                            ok = release.1.wait_timeout(ok, Duration::from_secs(1)).unwrap().0;
                        }
                    }
                }
            })));

            std::thread::scope(|scope| {
                let sync_t = scope.spawn(|| {
                    crate::descriptor::sync_heaps();
                });
                let wait_t = Instant::now();
                while !entered.load(Ordering::Acquire) && wait_t.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
                assert!(
                    entered.load(Ordering::Acquire),
                    "sync_heaps must reach TEST_AFTER_COPIED_SNAPSHOT_HOOK for SLOTS_PER_PAGE"
                );

                // SAFETY: marks page 2 `PAGE_NOACCESS` after `sync_heaps` snapshotted it.
                unsafe {
                    assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old_prot), 0);
                }
                assert_eq!(
                    run_pass_and_read(2, 0x1234_5001, 0x5678_6002, false),
                    [0x1234_5001, 0, 1, 0]
                );
                assert!(!host_heap.made(SLOTS_PER_PAGE as u32));
                assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));

                *release.0.lock().unwrap() = true;
                release.1.notify_all();
                sync_t.join().unwrap();
            });
            crate::descriptor::host::set_test_after_copied_snapshot_hook(None);

            assert!(
                !host_heap.made(SLOTS_PER_PAGE as u32),
                "stale sync_heaps snapshot must not undo unreadable slot clear"
            );
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));
            assert_eq!(
                run_pass_and_read(2, 0x2345_7003, 0x6789_8004, false),
                [0x2345_7003, 0, 1, 0]
            );
            assert!(
                !host_heap.mirror_copied(SLOTS_PER_PAGE as u32, slot_handle(SLOTS_PER_PAGE), &scratch_race),
                "direct mirror_copied must reject unreadable slot without restoring stride"
            );
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));

            // Restore read access WITHOUT rewriting descriptor bytes and verify 1-pass recovery.
            // SAFETY: restores read/write protection on unchanged page 2 descriptor bytes.
            unsafe {
                assert_ne!(VirtualProtect(heap_mem.add(PAGE).cast(), PAGE, PAGE_READWRITE, &mut old_prot), 0);
            }
            let race_recovered = run_pass_and_read(2, 0x3456_9005, 0x789A_A006, false);
            assert!(host_heap.made(SLOTS_PER_PAGE as u32));
            assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(1));
            assert_eq!(race_recovered, [0x3456_9005, 0x789A_A006, 1, 1]);
        }

        // Decommit page 2 (slot `SLOTS_PER_PAGE`) and advance through `FULL_EVERY` (256) passes without fault.
        // SAFETY: decommits second page of our private heap allocation.
        unsafe {
            assert_ne!(VirtualFree(heap_mem.add(PAGE).cast(), PAGE, MEM_DECOMMIT), 0);
        }
        crate::heap_pass::TEST_FORCE_MARKED.store(2, Ordering::Relaxed);
        for _ in 0..257 {
            let list = host.new_list().unwrap();
            crate::frame::bump_for_test();
            assert!(state.heap_buffers(&list).is_some());
            list.close();
        }
        let after_decommit = run_pass_and_read(2, 0x7777_0007, 0x8888_0008, false);
        assert!(host_heap.made(0));
        assert!(!host_heap.made(SLOTS_PER_PAGE as u32), "decommitted page 2 slot must be cleared without fault");
        assert_eq!(host_heap.stride_at(SLOTS_PER_PAGE as u32), Some(0));
        assert_eq!(after_decommit, [0x7777_0007, 0, 1, 0], "decommitted page 2 slot reads zero");

        // Recommit page 2 (zeroed memory `[0; 3]`): marked pass cleanly drops it, and copying
        // IDENTICAL original `scratch` bytes + `sync_heaps` still re-mirrors it because `copied` was cleared.
        // SAFETY: recommits page 2 within our private 2-page allocation.
        unsafe {
            let recommitted = VirtualAlloc(heap_mem.add(PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE);
            assert!(!recommitted.is_null());
        }
        run_pass_and_read(2, 0x7777_0007, 0x8888_0008, true);
        assert!(!host_heap.made(SLOTS_PER_PAGE as u32));
        assert!(
            !host_heap.buffer_slots().contains(&(SLOTS_PER_PAGE as u32)),
            "readable zeroed memory drops slot from buffer_slots cleanly"
        );
        // SAFETY: writes exact original `scratch` bytes to page 2 start.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch.as_ptr(), heap_mem.add(PAGE), 32);
        }
        crate::descriptor::sync_heaps();
        assert_eq!(
            run_pass_and_read(2, 0x8888_0008, 0x9999_0009, false),
            [0x8888_0008, 0x9999_0009, 1, 1]
        );

        // Place orphan buffer view in slot 1 before registering `buf_orphan`, then test
        // rewritten placed descriptor (`scratch2`) + advance across `ORPHANS_EVERY` (16).
        let desc_orphan = placed_desc_for(buf_orphan as u64);
        crate::descriptor::create_placed_srv(std::ptr::null(), &placed_res_desc, &desc_orphan, slot_handle(1));
        run_pass_and_read(2, 0x7777_0007, 0x8888_0008, true);
        crate::shadow::register_buffer(buf_orphan as usize, buf_orphan as u64, PAGE as u64, false);
        let srv_offset = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 4,
                    NumElements: ((PAGE - 16) / 4) as u32,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let mut desc_b2 = [0u32; 16];
        // SAFETY: `D3D12_SHADER_RESOURCE_VIEW_DESC` fits in 40 bytes (`[u32; 10]`).
        desc_b2[..10].copy_from_slice(&unsafe {
            std::ptr::from_ref(&srv_offset).cast::<[u32; 10]>().read_unaligned()
        });
        desc_b2[10] = buf_b as u64 as u32;
        desc_b2[11] = ((buf_b as u64) >> 32) as u32;
        let mut scratch2 = [0u8; 32];
        crate::descriptor::create_placed_srv(
            std::ptr::null(),
            &placed_res_desc,
            &desc_b2,
            scratch2.as_mut_ptr() as u64,
        );
        // SAFETY: writes `buf_b + 16` view descriptor and value within private buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(scratch2.as_ptr(), heap_mem.add(PAGE), 32);
            buf_b.add(16).cast::<u32>().write_volatile(0xBBBB_000B);
        }
        crate::descriptor::sync_heaps();
        for _ in 0..17 {
            let list = host.new_list().unwrap();
            crate::frame::bump_for_test();
            assert!(state.heap_buffers(&list).is_some());
            list.close();
        }
        assert!(host_heap.made(1), "orphan slot must be picked up by pass 16");
        assert!(host_heap.made(SLOTS_PER_PAGE as u32), "recommitted page 2 slot must recover after sync_heaps");
        assert_eq!(
            run_pass_and_read(2, 0x9999_0009, 0xAAAA_000A, false),
            [0x9999_0009, 0xBBBB_000B, 1, 1]
        );

        // Clean up static test state, shadow entries, descriptor heap, and allocations.
        if let Some(map) = MARKED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&host_heap_ptr);
        }
        if let Some(map) = RANGES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&host_heap_ptr);
        }
        crate::shadow::unregister(buf_a as usize, buf_a as u64);
        crate::shadow::unregister(buf_b as usize, buf_b as u64);
        crate::shadow::unregister(buf_orphan as usize, buf_orphan as u64);
        crate::descriptor::test_release_heap(h);
        crate::watch::test_forget_written(heap_mem as usize, 2 * PAGE);
        crate::watch::test_forget_written(buf_a as usize, PAGE);
        crate::watch::test_forget_written(buf_b as usize, PAGE);
        crate::watch::test_forget_written(buf_orphan as usize, PAGE);
        // SAFETY: all lists executed and heap/buffers unregistered.
        unsafe {
            VirtualFree(heap_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(buf_a.cast(), 0, MEM_RELEASE);
            VirtualFree(buf_b.cast(), 0, MEM_RELEASE);
            VirtualFree(buf_orphan.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn bind_heaps_covers_all_combinations_cuts_and_allocation_failures() {
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

        struct FailMaskReset;
        impl Drop for FailMaskReset {
            fn drop(&mut self) {
                FAIL_BIND_HEAPS.with(|c| c.set(0));
                crate::descriptor::host::FAIL_HOST_HEAP_NEW.with(|c| c.set(0));
                crate::descriptor::host::FAIL_HOST_HEAP_STRIDES.with(|c| c.set(0));
            }
        }
        let _reset = FailMaskReset;

        let Some(host) = crate::host::test_host() else {
            return;
        };
        let vh = crate::descriptor::test_create_heap(0, 64, 0, 0);
        let sh = crate::descriptor::test_create_heap(1, 16, 0, 0);
        let gfx = crate::pipeline::host::tests::test_pipeline(false).expect("test graphics pipeline");
        let cs = crate::pipeline::host::tests::test_pipeline(true).expect("test compute pipeline");

        // 4x4 render target + RTV heap so graphics draws execute genuinely on the card.
        let rt_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let rt_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut rt: Option<ID3D12Resource> = None;
        // SAFETY: live device creating a private 4x4 render target + 1-slot RTV heap.
        let (rtv_heap, rtv) = unsafe {
            host.device
                .CreateCommittedResource(
                    &rt_props,
                    D3D12_HEAP_FLAG_NONE,
                    &rt_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut rt,
                )
                .expect("test render target");
            let rtv_heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
                .expect("test rtv heap");
            let rtv = rtv_heap.GetCPUDescriptorHandleForHeapStart();
            host.device.CreateRenderTargetView(rt.as_ref().unwrap(), None, rtv);
            (rtv_heap, rtv)
        };
        let record_op = |list: &HostList, compute: bool| {
            // SAFETY: open list, live PSO/root signature, and bound 4x4 RTV (when graphics).
            unsafe {
                if compute {
                    list.list.Dispatch(1, 1, 1);
                } else {
                    let vp = D3D12_VIEWPORT {
                        Width: 4.0,
                        Height: 4.0,
                        MaxDepth: 1.0,
                        ..Default::default()
                    };
                    let sc = RECT {
                        left: 0,
                        top: 0,
                        right: 4,
                        bottom: 4,
                    };
                    list.list.RSSetViewports(&[vp]);
                    list.list.RSSetScissorRects(&[sc]);
                    list.list.OMSetRenderTargets(1, Some(&rtv), false, None);
                    list.list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    list.list.DrawInstanced(3, 1, 0, 0);
                }
            }
        };

        // All 4 heap combinations across both graphics and compute plus command-list cuts.
        let combos: &[(&[This], [usize; 2])] = &[
            (&[], [MEMORY_HEAP, SAMPLERS_OURS]),
            (&[vh], [vh as usize, SAMPLERS_OURS]),
            (&[sh], [MEMORY_HEAP, sh as usize]),
            (&[vh, sh], [vh as usize, sh as usize]),
        ];
        for (heaps, expected) in combos {
            for (pipe, compute) in [(&gfx, false), (&cs, true)] {
                let mut state = State::default();
                state.set_heaps(heaps);
                let list = host.new_list().unwrap();
                assert!(state.bind(&list, pipe, compute), "combo {expected:#x?} compute={compute}");
                assert_eq!(state.host_heaps, Some(*expected));
                record_op(&list, compute);
                // Simulate a command-list cut (`host_state_lost`) and rebind + execute again.
                state.host_state_lost();
                assert_eq!(state.host_heaps, None);
                assert_eq!(state.host_roots, [0, 0]);
                assert!(state.bind(&list, pipe, compute), "rebind after cut");
                assert_eq!(state.host_heaps, Some(*expected));
                record_op(&list, compute);
                list.close();
                host.execute(&[&list]);
                // SAFETY: live device query.
                assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            }
        }
        drop((rtv_heap, rt));

        // All 4 `FAIL_BIND_HEAPS` fault-injection bits drop cleanly before root sig/pso or caching.
        let fault_cases: &[(u8, &[This])] = &[
            (1 << 0, &[vh, sh]),
            (1 << 1, &[vh, sh]),
            (1 << 2, &[]),
            (1 << 3, &[vh]),
        ];
        for &(mask, heaps) in fault_cases {
            let mut state = State::default();
            state.set_heaps(heaps);
            let list = host.new_list().unwrap();
            FAIL_BIND_HEAPS.with(|c| c.set(mask));
            assert!(
                !state.bind(&list, &cs, true),
                "mask {mask:#x} must fail State::bind cleanly"
            );
            assert_eq!(state.host_heaps, None, "failed bind must not cache heaps");
            assert_eq!(state.host_roots, [0, 0], "failed bind must not bind root signature");
            FAIL_BIND_HEAPS.with(|c| c.set(0));
            assert!(state.bind(&list, &cs, true), "recovery bind must succeed");
            record_op(&list, true);
            list.close();
            host.execute(&[&list]);
            // SAFETY: live device query.
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        }

        // Transient failure INSIDE `HostHeap::new` (both full-heap and stride
        // upload-buffer failure) must NOT poison `Heap::host` or
        // `get_or_try_init_heap`, and must preserve queued `pending` writes
        // so retry binds a working stride SRV and reads the pending descriptor.
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let retry_page = crate::watch::PAGE;
        // SAFETY: private write-watched buffer released at the end of the test.
        let retry_buf = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                retry_page,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!retry_buf.is_null());
        // SAFETY: writes within private committed page.
        unsafe { retry_buf.cast::<u32>().write_volatile(0xCAFE_1234) };
        crate::shadow::register_buffer(retry_buf as usize, retry_buf as u64, retry_page as u64, false);

        let vh_retry = crate::descriptor::test_create_heap(0, 64, 0, 0);
        let sh_retry = crate::descriptor::test_create_heap(1, 16, 0, 0);
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: (retry_page / 4) as u32,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        let srv_words: [u32; 10] = unsafe {
            std::ptr::from_ref(&srv_desc)
                .cast::<[u32; 10]>()
                .read_unaligned()
        };
        let mut fake_buf_desc = [0u32; 14];
        fake_buf_desc[0] = 1;
        fake_buf_desc[4] = retry_page as u32;
        fake_buf_desc[6] = 1;
        fake_buf_desc[7] = 1 | (1 << 16);
        fake_buf_desc[11] = 1;
        let mut desc16 = [0u32; 16];
        desc16[..10].copy_from_slice(&srv_words);
        desc16[10] = retry_buf as u64 as u32;
        desc16[11] = ((retry_buf as u64) >> 32) as u32;
        let pending_handle = crate::descriptor::heap(vh_retry).handle(0).unwrap();
        crate::descriptor::create_placed_srv(std::ptr::null(), &fake_buf_desc, &desc16, pending_handle);

        let mut retry_state = State::default();
        retry_state.set_heaps(&[vh_retry, sh_retry]);
        let retry_list = host.new_list().unwrap();
        crate::descriptor::host::FAIL_HOST_HEAP_NEW.with(|c| c.set(1));
        assert!(
            !retry_state.bind(&retry_list, &cs, true),
            "transient HostHeap::new failure must fail State::bind cleanly"
        );
        assert_eq!(retry_state.host_heaps, None);
        assert_eq!(crate::descriptor::host::FAIL_HOST_HEAP_NEW.with(|c| c.get()), 0);

        crate::descriptor::host::FAIL_HOST_HEAP_STRIDES.with(|c| c.set(1));
        assert!(
            !retry_state.bind(&retry_list, &cs, true),
            "partial stride upload-buffer failure must not cache a strides=None HostHeap"
        );
        assert_eq!(retry_state.host_heaps, None);
        assert_eq!(crate::descriptor::host::FAIL_HOST_HEAP_STRIDES.with(|c| c.get()), 0);

        assert!(
            retry_state.bind(&retry_list, &cs, true),
            "retry after transient heap and stride failures must succeed without permanent None cache"
        );
        assert_eq!(retry_state.host_heaps, Some([vh_retry as usize, sh_retry as usize]));
        crate::frame::bump_for_test();
        let strides_gpu = retry_state
            .heap_buffers(&retry_list)
            .expect("recovered view heap must expose a valid strides SRV");
        assert_ne!(strides_gpu, 0);
        let retry_host_heap = crate::descriptor::heap(vh_retry)
            .host()
            .expect("host view heap after retry");
        assert!(
            retry_host_heap.made(0),
            "queued pending descriptor written before failures must be mirrored after recovery"
        );
        assert_eq!(retry_host_heap.stride_at(0), Some(1));

        let read_hlsl = crate::host::compile_hlsl(
            r#"
#define RS "DescriptorTable(SRV(t0)), SRV(t1), UAV(u0)"
ByteAddressBuffer pending_buf : register(t0);
ByteAddressBuffer strides : register(t1);
RWByteAddressBuffer out_uav : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    out_uav.Store(0, pending_buf.Load(0));
    out_uav.Store(4, strides.Load(0));
}
"#,
            "retry_pending_verify",
            "main",
            "cs_5_1",
        )
        .expect("retry verification HLSL");
        let uav_props = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let uav_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut retry_uav: Option<ID3D12Resource> = None;
        // SAFETY: live device creating verification root signature, PSO, and 8-byte UAV.
        let (r_root, r_pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host
                .device
                .CreateRootSignature(0, &read_hlsl)
                .expect("retry root sig");
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: read_hlsl.as_ptr().cast(),
                        BytecodeLength: read_hlsl.len(),
                    },
                    ..Default::default()
                })
                .expect("retry pso");
            host.device
                .CreateCommittedResource(
                    &uav_props,
                    D3D12_HEAP_FLAG_NONE,
                    &uav_desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut retry_uav,
                )
                .expect("retry uav");
            (root, pso)
        };
        let retry_uav = retry_uav.unwrap();
        let retry_readback = host.read_back_buffer(8).unwrap();
        let heaps = [Some(retry_host_heap.heap.clone())];
        // SAFETY: open list with bound heap, root sig, PSO, slot 0 SRV, strides SRV, and UAV.
        unsafe {
            retry_list.list.SetDescriptorHeaps(&heaps);
            retry_list.list.SetComputeRootSignature(&r_root);
            retry_list.list.SetPipelineState(&r_pso);
            retry_list
                .list
                .SetComputeRootDescriptorTable(0, retry_host_heap.gpu_handle(0));
            retry_list.list.SetComputeRootShaderResourceView(1, strides_gpu);
            retry_list
                .list
                .SetComputeRootUnorderedAccessView(2, retry_uav.GetGPUVirtualAddress());
            retry_list.list.Dispatch(1, 1, 1);
        }
        retry_list.close();
        host.execute(&[&retry_list]);
        // SAFETY: live device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let rb_list = host.new_list().unwrap();
        // SAFETY: `retry_uav` decayed to COMMON after execute.
        unsafe {
            rb_list.list.CopyBufferRegion(&retry_readback, 0, &retry_uav, 0, 8);
        }
        rb_list.close();
        host.execute(&[&rb_list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: 8-byte readback completed and fenced.
        let retry_words = unsafe {
            retry_readback.Map(0, None, Some(&mut mapped)).unwrap();
            let words = mapped.cast::<[u32; 2]>().read_unaligned();
            retry_readback.Unmap(0, None);
            words
        };
        assert_eq!(retry_words, [0xCAFE_1234, 1]);

        let try_cell: std::sync::OnceLock<crate::descriptor::host::HostHeap> =
            std::sync::OnceLock::new();
        let try_lock = std::sync::Mutex::new(());
        crate::descriptor::host::FAIL_HOST_HEAP_NEW.with(|c| c.set(1));
        assert!(
            crate::descriptor::host::get_or_try_init_heap(&try_cell, &try_lock, || {
                crate::descriptor::host::HostHeap::new(true, 1)
            })
            .is_none()
        );
        assert!(
            crate::descriptor::host::get_or_try_init_heap(&try_cell, &try_lock, || {
                crate::descriptor::host::HostHeap::new(true, 1)
            })
            .is_some(),
            "get_or_try_init_heap must succeed after transient HostHeap::new failure"
        );

        let retry_heap_ptr = std::ptr::from_ref(retry_host_heap) as usize;
        if let Some(map) = MARKED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&retry_heap_ptr);
        }
        if let Some(map) = RANGES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            map.remove(&retry_heap_ptr);
        }
        crate::shadow::unregister(retry_buf as usize, retry_buf as u64);
        crate::descriptor::test_release_heap(vh_retry);
        crate::descriptor::test_release_heap(sh_retry);
        crate::descriptor::test_release_heap(vh);
        crate::descriptor::test_release_heap(sh);
        crate::watch::test_forget_written(retry_buf as usize, retry_page);
        // SAFETY: private allocation freed after unregistering shadow and releasing heaps.
        unsafe {
            VirtualFree(retry_buf.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn marked_heap_pass_measures_real_placed_descriptor_reads() {
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        const N_SLOTS: u32 = 81_920;
        const SLOTS_PER_COPY: u32 = 20;
        const PASSES: u64 = 32;
        const MUTATIONS_PER_PASS: u32 = 64;
        const BYTES: usize = N_SLOTS as usize * 32;

        // SAFETY: private committed descriptor array released at the end of the test.
        let heap_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                BYTES,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as *mut u8;
        assert!(!heap_mem.is_null());
        for s in 0..N_SLOTS {
            let rec = [1u32, 1000 + s, 1];
            // SAFETY: within committed `BYTES` allocation at 32-byte slot stride.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    rec.as_ptr().cast::<u8>(),
                    heap_mem.add(s as usize * 32),
                    12,
                );
            }
        }
        let base = heap_mem as u64;
        let all_slots: Vec<u32> = (0..N_SLOTS).collect();
        let entry = |r: crate::heap_pass::Record| Some(r[1]);

        let mut p_full: crate::heap_pass::Picked<u32> = crate::heap_pass::Picked::new(true);
        let mut p_marked: crate::heap_pass::Picked<u32> = crate::heap_pass::Picked::new(false);
        let mut full_scans_steady = 0u64;
        let mut marked_scans_steady = 0u64;
        let mut full_reads_steady = 0u64;
        let mut marked_reads_steady = 0u64;
        let mut full_steady_us = 0u128;
        let mut marked_steady_us = 0u128;

        for pass_idx in 0..PASSES {
            let mut changed = Vec::new();
            if pass_idx > 0 {
                for m in 0..MUTATIONS_PER_PASS {
                    let slot = ((pass_idx as u32 * 97 + m * 251) % N_SLOTS) as u32;
                    let rec = [1u32, 1000 + slot, (pass_idx as u32) + 2];
                    // SAFETY: within committed `BYTES` allocation.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            rec.as_ptr().cast::<u8>(),
                            heap_mem.add(slot as usize * 32),
                            12,
                        );
                    }
                    changed.push(slot);
                }
                changed.sort_unstable();
                changed.dedup();
            }

            let f_reads = AtomicU64::new(0);
            let t0 = std::time::Instant::now();
            let due_f = p_full.plan(
                changed.clone(),
                || all_slots.clone(),
                |s| {
                    f_reads.fetch_add(1, Ordering::Relaxed);
                    crate::descriptor::try_record_at(base + u64::from(s) * 32)
                },
                entry,
            );
            for &s in &due_f {
                f_reads.fetch_add(1, Ordering::Relaxed);
                let r = crate::descriptor::try_record_at(base + u64::from(s) * 32).unwrap();
                let copy = s / SLOTS_PER_COPY;
                let from = u64::from(s) * 16;
                p_full.keep(s, copy as usize, &copy, from, from + 16, r, entry(r));
            }
            let mut spans_f = p_full.spans();
            spans_f.sort_unstable();
            let dt_f = t0.elapsed().as_micros();

            let m_reads = AtomicU64::new(0);
            let t1 = std::time::Instant::now();
            p_marked.note_forgotten(Some(&[]));
            let due_m = p_marked.plan(
                changed,
                || all_slots.clone(),
                |s| {
                    m_reads.fetch_add(1, Ordering::Relaxed);
                    crate::descriptor::try_record_at(base + u64::from(s) * 32)
                },
                entry,
            );
            for &s in &due_m {
                m_reads.fetch_add(1, Ordering::Relaxed);
                let r = crate::descriptor::try_record_at(base + u64::from(s) * 32).unwrap();
                let copy = s / SLOTS_PER_COPY;
                let from = u64::from(s) * 16;
                p_marked.keep(s, copy as usize, &copy, from, from + 16, r, entry(r));
            }
            let mut spans_m = p_marked.spans();
            spans_m.sort_unstable();
            let dt_m = t1.elapsed().as_micros();

            assert_eq!(spans_f, spans_m, "span mismatch at pass {pass_idx}");
            if pass_idx > 0 {
                full_scans_steady += due_f.len() as u64;
                marked_scans_steady += due_m.len() as u64;
                full_reads_steady += f_reads.into_inner();
                marked_reads_steady += m_reads.into_inner();
                full_steady_us += dt_f;
                marked_steady_us += dt_m;
            }
        }

        eprintln!(
            "real placed try_record_at ({N_SLOTS} slots, {PASSES} passes): full_scans_steady={full_scans_steady} marked_scans_steady={marked_scans_steady} full_reads_steady={full_reads_steady} marked_reads_steady={marked_reads_steady} full_steady_us={full_steady_us} marked_steady_us={marked_steady_us}"
        );
        assert!(marked_scans_steady < full_scans_steady / 10);

        // SAFETY: frees the private descriptor buffer allocated at start of test.
        unsafe {
            assert_ne!(VirtualFree(heap_mem.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// `clear_unordered` clears a uint buffer UAV (`ClearUnorderedAccessViewUint`,
    /// written back to title memory) and a float 2D texture UAV
    /// (`ClearUnorderedAccessViewFloat`).
    #[test]
    fn clear_unordered_clears_uint_buffer_and_float_texture() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G32B32A32_FLOAT,
        };

        let Some(host) = crate::host::test_host() else {
            return;
        };
        crate::host::verify_test_adapter(host, "clear_unordered_clears_uint_buffer_and_float_texture");

        let vh = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let h_buf = heap.handle(0).expect("buffer UAV handle");
        let h_tex = heap.handle(1).expect("texture UAV handle");

        let buf = crate::resource::test_uav_buffer(256);
        let (buf_ptr, buf_len) = crate::resource::buffer_bytes(buf).expect("title buffer bytes");
        assert_eq!(buf_len, 256);
        // SAFETY: committed title buffer of 256 bytes, exclusively ours in this test.
        unsafe { std::ptr::write_bytes(buf_ptr, 0x11, 256) };
        let tex = crate::resource::test_uav_texture(4, 4, DXGI_FORMAT_R32G32B32A32_FLOAT.0 as u32);

        let uav_words = |desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC| -> [u32; 10] {
            const _: () = assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == size_of::<[u32; 10]>());
            // SAFETY: layout-identical 40-byte UAV description.
            unsafe { std::ptr::from_ref(desc).cast::<[u32; 10]>().read_unaligned() }
        };
        let buf_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 64,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        let tex_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav_words(&buf_desc), h_buf);
        crate::descriptor::create_uav(std::ptr::null(), tex, std::ptr::null(), &uav_words(&tex_desc), h_tex);

        let list = host.new_list().expect("clear list");
        let mut state = State::default();
        state.set_heaps(&[vh]);
        state.clear_unordered(&list, h_buf, [0xDEAD_BEEF; 4], false, &[]);
        let float_bits = [1.25f32, -2.5f32, 0.5f32, 1.0f32].map(f32::to_bits);
        state.clear_unordered(&list, h_tex, float_bits, true, &[]);
        list.close();
        host.execute(&[&list]);
        // Wait for any deferred copy-back / GPU execution to finish (execute is synchronous).
        // SAFETY: plain device query after execute.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // Check title buffer received the uint clear write-back.
        // SAFETY: `buf_ptr` covers 256 bytes of committed test buffer.
        let cleared_words = unsafe { std::slice::from_raw_parts(buf_ptr.cast::<u32>(), 64) };
        assert!(
            cleared_words.iter().all(|&w| w == 0xDEAD_BEEF),
            "expected buffer UAV uint clear 0xdeadbeef, got {:#x}",
            cleared_words[0]
        );

        // Read back the host texture copy to verify the float clear values.
        let host_tex = crate::resource::host_resource(tex).expect("host texture copy");
        let readback = host.read_back_buffer(1024).expect("texture readback");
        let rb_list = host.new_list().expect("readback list");
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(Some(host_tex.clone())),
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                }),
            },
        };
        // SAFETY: open list; `host_tex` was transitioned to UNORDERED_ACCESS by `clear_unordered`.
        unsafe {
            rb_list.list.ResourceBarrier(&[barrier]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(host_tex.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            rb_list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        rb_list.close();
        host.execute(&[&rb_list]);
        // SAFETY: `host.execute` completed; map first texel row.
        unsafe {
            let mut mapped = std::ptr::null_mut();
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 64 }), Some(&mut mapped))
                .expect("map texture readback");
            let rgba = std::slice::from_raw_parts(mapped.cast::<f32>(), 4);
            assert_eq!(rgba, [1.25f32, -2.5f32, 0.5f32, 1.0f32]);
            readback.Unmap(0, None);
        }

        state.tables_done();
        drop(list);
        drop(rb_list);
        crate::resource::test_release_resource(buf);
        crate::resource::test_release_resource(tex);
        crate::descriptor::test_release_heap(vh);
    }

    /// A bake draw names the indices in its constants, and those in the
    /// records its constants give and in the one after them; not those of
    /// records past the buffer, nor of one that cannot be read.
    #[test]
    fn a_bake_draw_names_the_indices_of_its_constants_and_records() {
        let mut constants = [0u8; 0x80];
        let put = |bytes: &mut [u8], at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        for (n, at) in BAKE_CONSTANT_INDICES.into_iter().enumerate() {
            put(&mut constants, at, 100 + n as u32);
        }
        put(&mut constants, 0, 9);
        put(&mut constants, 0x78, 2);
        put(&mut constants, 0x7c, 4);
        let record = |i: u32| {
            let mut record = [0xffu8; 0x44];
            for (n, at) in BAKE_RECORD_INDICES.into_iter().enumerate() {
                put(&mut record, at, 1000 + 10 * i + n as u32);
            }
            if i == 3 {
                put(&mut record, 0, 100);
            }
            Some(record)
        };
        let (named, records) = bake_named(&constants, 9, record);
        assert_eq!(records, (2, 3), "two records walked, and the one after them looked at");
        let mut expected: Vec<u32> = (100..105).collect();
        expected.extend((1020..1025).chain(1031..1035).chain(1040..1045));
        assert_eq!(named, expected);
        assert_eq!(bake_named(&constants, 4, record).1, (2, 2));
        let (named, records) = bake_named(&constants, 9, |i| if i == 3 { None } else { record(i) });
        assert_eq!(records, (2, 1));
        assert!(named.contains(&1024) && !named.contains(&1040));
        put(&mut constants, 0x7c, 2);
        assert_eq!(bake_named(&constants, 0, record), ((100..105).collect(), (0, 0)));
    }

    #[test]
    fn clear_unordered_skips_when_bind_heaps_fails_and_clears_placed_uav() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS;

        let Some(host) = crate::host::test_host() else {
            return;
        };
        crate::host::verify_test_adapter(
            host,
            "clear_unordered_skips_when_bind_heaps_fails_and_clears_placed_uav",
        );

        let vh = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let h_placed = heap.handle(0).expect("placed UAV handle");

        let buf = crate::resource::test_uav_buffer(256);
        let (buf_ptr, buf_len) = crate::resource::buffer_bytes(buf).expect("title buffer bytes");
        assert_eq!(buf_len, 256);
        // SAFETY: committed 256-byte test buffer exclusively ours in this test.
        unsafe { std::ptr::write_bytes(buf_ptr, 0x22, 256) };

        let mut res_words = [0u32; 14];
        res_words[0] = 1; // D3D12_RESOURCE_DIMENSION_BUFFER
        res_words[4] = 256;
        let addr = buf_ptr as u64;
        let mut desc_words = [0u32; 16];
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: 64,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        const _: () = assert!(size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>() == size_of::<[u32; 10]>());
        // SAFETY: layout-identical 40-byte UAV description.
        let words10: [u32; 10] = unsafe { std::ptr::from_ref(&uav_desc).cast::<[u32; 10]>().read_unaligned() };
        desc_words[..10].copy_from_slice(&words10);
        desc_words[10] = addr as u32;
        desc_words[11] = (addr >> 32) as u32;
        crate::descriptor::create_placed_uav(std::ptr::null(), &res_words, &desc_words, h_placed);

        // Simulated bind_heaps failure (missing fallback sampler heap bit) leaves buffer untouched.
        let list_fail = host.new_list().expect("fail list");
        let mut state_fail = State::default();
        state_fail.set_heaps(&[vh]);
        FAIL_BIND_HEAPS.set(1 << 3);
        state_fail.clear_unordered(&list_fail, h_placed, [0xCAFE_BABE; 4], false, &[]);
        FAIL_BIND_HEAPS.set(0);
        list_fail.close();
        host.execute(&[&list_fail]);
        // SAFETY: committed 256-byte buffer.
        assert!(
            unsafe { std::slice::from_raw_parts(buf_ptr.cast::<u32>(), 64) }
                .iter()
                .all(|&w| w == 0x2222_2222),
            "clear_unordered must not clear when bind_heaps fails"
        );

        // Normal bind succeeds for placed buffer UAVs and writes cleared uint values back.
        let list_ok = host.new_list().expect("placed clear list");
        let mut state_ok = State::default();
        state_ok.set_heaps(&[vh]);
        state_ok.clear_unordered(&list_ok, h_placed, [0xCAFE_BABE; 4], false, &[]);
        list_ok.close();
        host.execute(&[&list_ok]);
        // SAFETY: committed 256-byte buffer.
        assert!(
            unsafe { std::slice::from_raw_parts(buf_ptr.cast::<u32>(), 64) }
                .iter()
                .all(|&w| w == 0xCAFE_BABE),
            "placed buffer UAV clear must reach title memory"
        );

        state_fail.tables_done();
        state_ok.tables_done();
        drop(list_fail);
        drop(list_ok);
        crate::resource::test_release_resource(buf);
        crate::descriptor::test_release_heap(vh);
    }
}
