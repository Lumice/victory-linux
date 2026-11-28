//! What the card's time goes to, by kind of list, in every run.
//!
//! The card's clock (`crate::host`) says how long the card had work of
//! ours, not which work. The timing run (`VICTORY_GPU_TIMING`) names every
//! title command but sends each list on its own, which changes the frame,
//! and it never timed the lists the layer adds for itself: the one that
//! brings copies in the card's memory up to date and hashes their pieces
//! again, and the one that compares pieces after a submission's lists.
//! Run 187's table left 64 ms a frame of card time unexplained beside
//! them (40 ms by the count outside timing runs); with draw windows off
//! the card is the frame's limit (run 225: 85 to 98 % busy), so that sum
//! decides what is worth changing.
//!
//! Here a list gets one timestamp where it begins and one where it ends,
//! resolved into one read-back buffer by the list itself (sub-spans inside
//! a title list defer their resolve to `HostList::close`, coalesced into
//! contiguous ranges, so resolving never breaks an active render pass or
//! stalls mid-list). The card writes them when it gets there; a pair is
//! read a second after it was recorded, when every flight of that time has
//! long landed, and its length goes to the frame log's totals by kind and
//! the 5-second queue breakdown (`gaps_line`).
//!
//! On by default in diagnostics builds; `VICTORY_CARD_METER=0` or `1` says
//! otherwise. Two queries and a resolve a list.

use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

/// Bitmask flags for [`Kind::Prelude`] describing non-barrier work inside the
/// prelude command list.
pub(crate) const PRELUDE_GATHERS: u8 = 1 << 0;
pub(crate) const PRELUDE_ALIASES: u8 = 1 << 1;
pub(crate) const PRELUDE_SYNCS: u8 = 1 << 2;

/// What a timed list or sub-span is.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Ours: changed bytes go up to copies in the card's memory and their
    /// pieces are hashed again (`Host::card_before`).
    Sync,
    /// Ours: the compare of the pieces a submission's shaders may have
    /// written, and the fetch of the flagged ones inside the flight.
    Check,
    /// Ours: a host list's state prelude (`HostList::prelude`): texture
    /// transitions, depth-twin copies, gathered indirect clamps, alias copies.
    Prelude(u8),
    /// Every other host list: the title's own, our present copies.
    Lists,
    /// Inside one of those: from where a pipeline is bound to where the
    /// next one is, or the list ends ([`begin_named`]).
    Pipeline,
    /// Inside one of those: the clamp of an indirect command, from before
    /// its first barrier to after its second ([`clamp_begin`]; a sample).
    Clamp,
    /// Inside one of those: `crate::ambient::after()` passes for one role.
    Ambient(crate::ambient::Role),
}

impl Kind {
    /// Whole command lists submitted on the direct queue (included in the
    /// queue-occupancy union / gaps sweep; sub-spans inside a list are not).
    fn is_whole_list(self) -> bool {
        matches!(self, Kind::Sync | Kind::Check | Kind::Prelude(_) | Kind::Lists)
    }
}

/// Pairs of timestamps in the ring (131,072 pairs = 2 MiB readback buffer;
/// holds >3 s at 10 fps with `VICTORY_CARD_METER_PIPELINES=1` at ~3,400
/// bindings/frame without clipping).
const PAIRS: u32 = 131_072;
/// A pair is read this long after it was recorded.
const AFTER: std::time::Duration = std::time::Duration::from_millis(1000);

/// A pair being recorded: its place in the ring, or none.
#[derive(Clone, Copy)]
pub(crate) struct Span(u32);

impl Span {
    pub(crate) const NONE: Span = Span(u32::MAX);
    /// For keeping in an atomic.
    pub(crate) fn raw(self) -> u32 {
        self.0
    }
    pub(crate) fn from_raw(raw: u32) -> Span {
        Span(raw)
    }
}

/// Immutable D3D12 query heap and mapped read-back buffer, kept outside
/// [`METER`] so `end`, `end_only`, and `resolve_spans` never lock.
struct Gpu {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer's bytes, mapped for good (CPU-cached READBACK heap).
    mapped: usize,
    /// Ticks a second of the queue's clock.
    frequency: u64,
}

// SAFETY: D3D12 query heaps and buffers are free-threaded; `mapped` stays live
// for the process lifetime and is only read from `collect()` under `METER`.
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

#[derive(Default)]
struct PreludeStats {
    total: (u64, u64),
    barriers_only: (u64, u64),
    gathers: (u64, u64),
    aliases: (u64, u64),
    syncs: (u64, u64),
}

struct Meter {
    next: u32,
    /// Pairs recorded and not read yet: place, kind, when recorded.
    pending: std::collections::VecDeque<(u32, Kind, std::time::Instant)>,
    /// Pairs skipped because the ring was full since the last 5 s report.
    dropped: u64,
    /// What the list of a pair mostly is ([`end_named_only`]), by place, until
    /// the pair is read.
    list_names: std::collections::HashMap<u32, String>,
    /// Since the last table: by list label, (lists, nanoseconds).
    by_name: std::collections::HashMap<String, (u64, u64)>,
    /// Interned pipeline names for `Kind::Pipeline` so `begin_named` and
    /// `collect` avoid per-binding `String` allocations and hashing.
    pipeline_ids: std::collections::HashMap<String, u32>,
    pipeline_names: Vec<String>,
    /// Ring slot -> interned pipeline id (`u32::MAX` if none). Allocated lazily
    /// only when `VICTORY_CARD_METER_PIPELINES=1` is used.
    pipeline_slot: Vec<u32>,
    /// Indexed by interned pipeline id: (bindings, nanoseconds) since the last
    /// 256-frame table.
    by_pipeline: Vec<(u64, u64)>,
    /// Frames since the last 256-frame table.
    frames: u64,
    /// What each place held when it was last read: a place the card has
    /// not written since (its list never ran) still holds that, and is
    /// not counted again.
    seen: Vec<(u64, u64)>,
    /// Since the last line "the card per frame": where each whole list
    /// began and ended, in ticks of the queue's clock ([`gaps_line`]).
    spans: Vec<(u64, u64)>,
    /// Frames since that line, and when it was last written.
    gap_frames: u64,
    gap_line: std::time::Instant,
    /// Since that line: clamps timed and their nanoseconds ([`clamp_begin`]).
    clamps: (u64, u64),
    /// Since that line: prelude lists timed and their nanoseconds.
    preludes: PreludeStats,
    /// Since that line: ambient passes timed and their nanoseconds, indexed by
    /// `[Radiance, Resolve, Air, Miss, History]`.
    ambient: [(u64, u64); 5],
}

static METER: Mutex<Option<Meter>> = Mutex::new(None);

/// Whether lists are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_CARD_METER") {
        Some(v) => v != "0",
        None => cfg!(feature = "diagnostics"),
    })
}

fn make_gpu() -> Option<Gpu> {
    let host = crate::host::host()?;
    let device = host.device();
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(PAIRS) * 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    // SAFETY: plain object creation; the buffer is mapped once and stays so.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: PAIRS * 2, NodeMask: 0 },
                &mut heap,
            )
            .ok()?;
        device
            .CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            .ok()?;
        let (heap, back) = (heap?, back?);
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).ok()?;
        let frequency = host.timestamp_frequency();
        if mapped.is_null() || frequency == 0 {
            return None;
        }
        tracing::info!(
            "the card's time is measured by kind of list, a timestamp where each list begins and ends (VICTORY_CARD_METER=0: not)"
        );
        Some(Gpu {
            heap,
            back,
            mapped: mapped as usize,
            frequency,
        })
    }
}

fn gpu() -> Option<&'static Gpu> {
    GPU.get_or_init(make_gpu).as_ref()
}

fn new_meter() -> Meter {
    Meter {
        next: 0,
        pending: Default::default(),
        dropped: 0,
        list_names: Default::default(),
        by_name: Default::default(),
        pipeline_ids: Default::default(),
        pipeline_names: Vec::new(),
        pipeline_slot: Vec::new(),
        by_pipeline: Vec::new(),
        frames: 0,
        seen: vec![(0, 0); PAIRS as usize],
        spans: Vec::new(),
        gap_frames: 0,
        gap_line: std::time::Instant::now(),
        clamps: (0, 0),
        preludes: PreludeStats::default(),
        ambient: [(0, 0); 5],
    }
}

fn alloc_pair(m: &mut Meter, kind: Kind) -> Option<u32> {
    // The ring must not come round to pairs that were not read yet.
    if m.pending.len() as u32 >= PAIRS - 64 {
        m.dropped += 1;
        return None;
    }
    let pair = m.next;
    m.next = (m.next + 1) % PAIRS;
    m.pending.push_back((pair, kind, std::time::Instant::now()));
    Some(pair)
}

/// A list or sub-span of `kind` begins here: the first timestamp of a pair.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList, kind: Kind) -> Span {
    if !on() {
        return Span::NONE;
    }
    let Some(g) = gpu() else {
        return Span::NONE;
    };
    let pair = {
        let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
        let m = meter.get_or_insert_with(new_meter);
        let Some(pair) = alloc_pair(m, kind) else {
            return Span::NONE;
        };
        pair
    };
    // SAFETY: an open list and our query heap.
    unsafe { list.EndQuery(&g.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

/// Writes the pair's closing timestamp without resolving it yet. Callers on a
/// `HostList` pair this with [`resolve_spans`] at `HostList::close` so
/// `ResolveQueryData` never interrupts an active render pass or stalls mid-list.
pub(crate) fn end_only(list: &ID3D12GraphicsCommandList, span: Span) {
    if span.0 == u32::MAX {
        return;
    }
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        return;
    };
    // SAFETY: an open list and our query heap.
    unsafe {
        list.EndQuery(&g.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
    }
}

/// The list ends here: the pair's second timestamp, and both go to the
/// read-back buffer when the card has run the list.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, span: Span) {
    if span.0 == u32::MAX {
        return;
    }
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        return;
    };
    // SAFETY: an open list, our heap and our read-back buffer, the pair's
    // own sixteen bytes of it.
    unsafe {
        list.EndQuery(&g.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2 + 1);
        list.ResolveQueryData(&g.heap, D3D12_QUERY_TYPE_TIMESTAMP, span.0 * 2, 2, &g.back, u64::from(span.0) * 16);
    }
}

/// Groups ring pair indices into sorted, deduplicated contiguous `(start, count)` runs.
fn for_each_pair_run(pairs: &mut Vec<u32>, mut f: impl FnMut(u32, u32)) {
    if pairs.is_empty() {
        return;
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mut start = pairs[0];
    let mut count = 1u32;
    for &p in &pairs[1..] {
        if p == start + count {
            count += 1;
        } else {
            f(start, count);
            start = p;
            count = 1;
        }
    }
    f(start, count);
}

/// Resolves all deferred pairs ended on `list`, coalescing contiguous ring
/// slots into single `ResolveQueryData` calls right before `list.Close()`.
pub(crate) fn resolve_spans(list: &ID3D12GraphicsCommandList, pairs: &mut Vec<u32>) {
    if pairs.is_empty() {
        return;
    }
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        pairs.clear();
        return;
    };
    for_each_pair_run(pairs, |start, count| {
        debug_assert!(start + count <= PAIRS);
        // SAFETY: an open list, our query heap and read-back buffer; every
        // pair in `[start, start + count)` was ended on this list.
        unsafe {
            list.ResolveQueryData(
                &g.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                start * 2,
                count * 2,
                &g.back,
                u64::from(start) * 16,
            );
        }
    });
    pairs.clear();
}

/// Whether the card's time is also measured pipeline by pipeline inside the
/// title's lists (`VICTORY_CARD_METER_PIPELINES=1`; off by default: two
/// more queries per change of pipeline, resolved in a batch at list close).
pub(crate) fn pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_CARD_METER_PIPELINES").is_some_and(|v| v == "1"))
}

/// The pipeline `name` is bound on `list` here: the first timestamp of a
/// pair that [`end_only`] closes where the next pipeline is bound or the list
/// ends. What the card does between the two (the draws or dispatches of
/// that pipeline, and what the layer records around them) is that
/// pipeline's time in the table.
pub(crate) fn begin_named(list: &ID3D12GraphicsCommandList, name: &str) -> Span {
    if !on() {
        return Span::NONE;
    }
    let Some(g) = gpu() else {
        return Span::NONE;
    };
    let pair = {
        let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
        let m = meter.get_or_insert_with(new_meter);
        let Some(pair) = alloc_pair(m, Kind::Pipeline) else {
            return Span::NONE;
        };
        let id = match m.pipeline_ids.get(name) {
            Some(&id) => id,
            None => {
                let id = m.pipeline_names.len() as u32;
                let owned = name.to_owned();
                m.pipeline_names.push(owned.clone());
                m.pipeline_ids.insert(owned, id);
                m.by_pipeline.push((0, 0));
                id
            }
        };
        if m.pipeline_slot.is_empty() {
            m.pipeline_slot.resize(PAIRS as usize, u32::MAX);
        }
        m.pipeline_slot[pair as usize] = id;
        pair
    };
    // SAFETY: an open list and our query heap.
    unsafe { list.EndQuery(&g.heap, D3D12_QUERY_TYPE_TIMESTAMP, pair * 2) };
    Span(pair)
}

/// [`end_only`] for one of the title's lists, with what it mostly is: the
/// pipelines it binds (`names`, with per-pipeline draw/dispatch counts). Every
/// 256 frames the card's time is logged by that name: which of the title's
/// passes the card's time goes to, in a run like any other. The caller
/// resolves `span` via [`resolve_spans`] right before `list.Close()`.
pub(crate) fn end_named_only(
    list: &ID3D12GraphicsCommandList,
    span: Span,
    names: &std::collections::BTreeMap<String, u32>,
) {
    if span.0 == u32::MAX {
        return;
    }
    end_only(list, span);
    let name = name_of(names);
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = meter.as_mut() {
        m.list_names.insert(span.0, name);
    }
}

#[derive(Clone, Copy)]
enum PipeKind {
    Compute = 0,
    Mesh = 1,
    Vertex = 2,
    Other = 3,
}

fn pipe_kind(name: &str) -> PipeKind {
    let s = name.strip_prefix('[').unwrap_or(name);
    if s.starts_with("compute ") {
        PipeKind::Compute
    } else if s.starts_with("mesh ") || s.starts_with("amplification ") {
        PipeKind::Mesh
    } else if s.starts_with("vertex ") {
        PipeKind::Vertex
    } else {
        PipeKind::Other
    }
}

/// A list's name in the table: how many pipelines it binds, their kind
/// breakdown (`c` compute, `m` mesh, `v` vertex, `o` other), and up to three
/// heaviest pipelines (ranked by draw/dispatch count, then dominant kind of
/// the list, then name, so compute hashes do not always crowd out mesh/vertex
/// passes).
fn name_of(names: &std::collections::BTreeMap<String, u32>) -> String {
    let short = |n: &str| n.chars().take(60).collect::<String>();
    if names.is_empty() {
        return "no pipeline (copies, clears, barriers)".to_string();
    }
    if names.len() == 1 {
        let (a, _) = names.iter().next().unwrap();
        return format!("1 pipeline: {}", short(a));
    }
    let mut kind_pipes = [0usize; 4];
    let mut kind_uses = [0u64; 4];
    let mut ranked: Vec<(&str, u32, usize)> = Vec::with_capacity(names.len());
    for (name, &uses) in names {
        let k = pipe_kind(name) as usize;
        kind_pipes[k] += 1;
        kind_uses[k] += u64::from(uses);
        ranked.push((name.as_str(), uses, k));
    }
    ranked.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| kind_uses[b.2].cmp(&kind_uses[a.2]))
            .then_with(|| kind_pipes[b.2].cmp(&kind_pipes[a.2]))
            .then_with(|| a.0.cmp(b.0))
    });
    let mut kinds = Vec::with_capacity(4);
    for (k, tag) in [(PipeKind::Compute, 'c'), (PipeKind::Mesh, 'm'), (PipeKind::Vertex, 'v'), (PipeKind::Other, 'o')] {
        let n = kind_pipes[k as usize];
        if n > 0 {
            kinds.push(format!("{n}{tag}"));
        }
    }
    let top: Vec<String> = ranked.into_iter().take(3).map(|(n, _, _)| short(n)).collect();
    format!("{} pipelines ({}): {}", names.len(), kinds.join(" "), top.join(" / "))
}

/// One clamp in how many is timed (`VICTORY_CARD_METER_CLAMPS=<n>`, 1 to
/// 4096; unset or 0: none). Each timed clamp adds two timestamps to the list
/// (resolved in batch at list close), which the card writes when it gets
/// there: they wait for nothing and change no command the title recorded.
/// Risk-free, but a timestamp is itself a small point of order on some cards,
/// so a sample.
fn clamp_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        if !on() {
            return 0;
        }
        std::env::var("VICTORY_CARD_METER_CLAMPS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(0, |n| n.min(4096))
    })
}

/// Every clamp recorded since the line "the card per frame" ([`clamp_begin`]).
static CLAMPS_ALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// An indirect command's clamp begins here (`crate::indirect`, before its
/// first barrier): the first timestamp of a pair if this clamp is one of
/// the sample, else none. Every clamp is counted, to scale the sample.
pub(crate) fn clamp_begin(list: &ID3D12GraphicsCommandList) -> Span {
    let every = clamp_every();
    if every == 0 {
        return Span::NONE;
    }
    let n = CLAMPS_ALL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if !n.is_multiple_of(every) {
        return Span::NONE;
    }
    begin(list, Kind::Clamp)
}

/// Nanoseconds between two timestamps of a clock of `frequency` ticks a
/// second; 0 if the second is not after the first (a pair the card has not
/// written, or a list that never ran). Capped at 10 s so a stale stamp from
/// a previous ring lap cannot add hours.
fn nanos(begin: u64, end: u64, frequency: u64) -> u64 {
    if end <= begin || frequency == 0 {
        return 0;
    }
    ((end - begin) as u128 * 1_000_000_000 / frequency as u128).min(10_000_000_000) as u64
}

/// Microseconds between two timestamps of a clock of `frequency` ticks a
/// second; 0 if the second is not after the first.
#[cfg_attr(not(test), allow(dead_code))]
fn micros(begin: u64, end: u64, frequency: u64) -> u64 {
    nanos(begin, end, frequency) / 1_000
}

#[derive(Debug, PartialEq, Eq)]
struct SpanSummary {
    /// Union of active whole-list intervals, in nanoseconds.
    running_ns: u64,
    /// Sum of individual whole-list durations, in nanoseconds.
    summed_ns: u64,
    /// Gaps between one list's end and the next list's begin: `(count, ns)`
    /// for `<0.1 ms`, `0.1..2 ms`, `2..20 ms`, and `>=20 ms`.
    gaps: [(u64, u64); 4],
}

fn analyze_spans(spans: &mut [(u64, u64)], frequency: u64) -> SpanSummary {
    spans.sort_unstable();
    let ns = |ticks: u64| (ticks as u128 * 1_000_000_000 / frequency as u128).min(10_000_000_000) as u64;
    let mut gaps = [(0u64, 0u64); 4];
    let (mut running_ns, mut summed_ns) = (0u64, 0u64);
    let mut reached = spans[0].0;
    for &(begin, end) in spans.iter() {
        summed_ns = summed_ns.saturating_add(ns(end - begin));
        if begin > reached {
            let gap = ns(begin - reached);
            let class = match gap {
                0..100_000 => 0,
                100_000..2_000_000 => 1,
                2_000_000..20_000_000 => 2,
                _ => 3,
            };
            gaps[class].0 += 1;
            gaps[class].1 = gaps[class].1.saturating_add(gap);
            reached = begin;
        }
        if end > reached {
            running_ns = running_ns.saturating_add(ns(end - reached));
            reached = end;
        }
    }
    SpanSummary { running_ns, summed_ns, gaps }
}

fn role_index(role: crate::ambient::Role) -> usize {
    match role {
        crate::ambient::Role::Radiance => 0,
        crate::ambient::Role::Resolve => 1,
        crate::ambient::Role::Air => 2,
        crate::ambient::Role::Miss => 3,
        crate::ambient::Role::History => 4,
    }
}

/// The 5-second queue breakdown lines:
/// - "the card per frame" (fxceless `gaps_line`): union active list time vs
///   summed list times vs gaps between lists by length bucket.
/// - "the card's preludes per frame": `Kind::Prelude` cost and composition.
/// - "the card's ambient passes per frame": `Kind::Ambient` cost by role.
/// - "the clamps of indirect commands per frame": sampled `Kind::Clamp` cost.
fn gaps_line(m: &mut Meter, frequency: u64) {
    let frames = std::mem::take(&mut m.gap_frames).max(1) as f64;
    let mut spans = std::mem::take(&mut m.spans);
    let dropped = std::mem::take(&mut m.dropped);
    let (timed_clamps, clamps_ns) = std::mem::take(&mut m.clamps);
    let all_clamps = CLAMPS_ALL.swap(0, std::sync::atomic::Ordering::Relaxed);
    let preludes = std::mem::take(&mut m.preludes);
    let ambient = std::mem::take(&mut m.ambient);
    if dropped > 0 {
        tracing::warn!(
            dropped,
            pairs = PAIRS,
            "card meter ring filled over the last {:.0} frames; {} timestamp pairs were skipped",
            frames,
            dropped
        );
    }
    if spans.len() < 2 || frequency == 0 {
        return;
    }
    let summary = analyze_spans(&mut spans, frequency);
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    if timed_clamps > 0 {
        let each_us = clamps_ns as f64 / 1e3 / timed_clamps as f64;
        tracing::info!(
            "the clamps of indirect commands per frame (one in {} timed, VICTORY_CARD_METER_CLAMPS): {:.0} clamps, {:.0} timed, \
             {:.1} us each from before the first barrier to after the second, so about {:.1} ms a frame for all of them",
            clamp_every(),
            all_clamps as f64 / frames,
            timed_clamps as f64 / frames,
            each_us,
            each_us * all_clamps as f64 / 1e3 / frames
        );
    }
    tracing::info!(
        "the card per frame ({frames:.0} frames, the direct queue by its own clock): a list of ours running {:.1} ms (the lists' \
         stamps add to {:.1} ms; {:.0} lists); no list running between one list's end and the next one's begin: {:.1} ms in \
         {:.0} gaps under 0.1 ms, {:.1} ms in {:.0} gaps of 0.1 to 2 ms, {:.1} ms in {:.0} gaps of 2 to 20 ms, {:.1} ms in \
         {:.0} gaps over 20 ms (of the gaps' time, the frame line's \"card: idle\" had nothing of ours queued; the rest is the \
         card standing with work of ours queued)",
        ms(summary.running_ns),
        ms(summary.summed_ns),
        spans.len() as f64 / frames,
        ms(summary.gaps[0].1),
        summary.gaps[0].0 as f64 / frames,
        ms(summary.gaps[1].1),
        summary.gaps[1].0 as f64 / frames,
        ms(summary.gaps[2].1),
        summary.gaps[2].0 as f64 / frames,
        ms(summary.gaps[3].1),
        summary.gaps[3].0 as f64 / frames,
    );
    if preludes.total.0 > 0 {
        let each_us = preludes.total.1 as f64 / 1e3 / preludes.total.0 as f64;
        tracing::info!(
            "the card's preludes per frame ({frames:.0} frames, included in \"the card per frame\"): {:.2} ms in {:.1} lists \
             ({:.1} us each; barriers-only {:.2} ms in {:.1}; containing gathers {:.2} ms in {:.1}, aliases {:.2} ms in {:.1}, \
             twin syncs {:.2} ms in {:.1})",
            ms(preludes.total.1),
            preludes.total.0 as f64 / frames,
            each_us,
            ms(preludes.barriers_only.1),
            preludes.barriers_only.0 as f64 / frames,
            ms(preludes.gathers.1),
            preludes.gathers.0 as f64 / frames,
            ms(preludes.aliases.1),
            preludes.aliases.0 as f64 / frames,
            ms(preludes.syncs.1),
            preludes.syncs.0 as f64 / frames,
        );
    }
    let ambient_n: u64 = ambient.iter().map(|&(n, _)| n).sum();
    if ambient_n > 0 {
        let ambient_ns: u64 = ambient.iter().map(|&(_, ns)| ns).sum();
        tracing::info!(
            "the card's ambient passes per frame ({frames:.0} frames, inside title lists): {:.2} ms in {:.1} passes \
             (radiance {:.2} ms in {:.1}, resolve {:.2} ms in {:.1}, air {:.2} ms in {:.1}, miss {:.2} ms in {:.1}, history {:.2} ms in {:.1})",
            ms(ambient_ns),
            ambient_n as f64 / frames,
            ms(ambient[0].1),
            ambient[0].0 as f64 / frames,
            ms(ambient[1].1),
            ambient[1].0 as f64 / frames,
            ms(ambient[2].1),
            ambient[2].0 as f64 / frames,
            ms(ambient[3].1),
            ambient[3].0 as f64 / frames,
            ms(ambient[4].1),
            ambient[4].0 as f64 / frames,
        );
    }
}

/// The pairs recorded long enough ago are read and added to the frame
/// log's totals. Called once a frame.
pub(crate) fn collect() {
    if !on() {
        return;
    }
    let Some(g) = GPU.get().and_then(Option::as_ref) else {
        return;
    };
    let mut meter = METER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = meter.as_mut() else {
        return;
    };
    let now = std::time::Instant::now();
    while let Some(&(pair, kind, at)) = m.pending.front() {
        if now.duration_since(at) < AFTER {
            break;
        }
        m.pending.pop_front();
        // Always release any per-slot name metadata so skipped/unrun lists
        // cannot leak into later laps of the ring.
        let list_name = matches!(kind, Kind::Lists).then(|| m.list_names.remove(&pair)).flatten();
        let pipe_id = if matches!(kind, Kind::Pipeline) {
            m.pipeline_slot.get_mut(pair as usize).map_or(u32::MAX, |s| std::mem::replace(s, u32::MAX))
        } else {
            u32::MAX
        };
        // SAFETY: the pair's sixteen bytes of the mapped read-back buffer;
        // the card wrote them long ago or never.
        let (begin, end) = unsafe {
            let p = (g.mapped as *const u64).add(pair as usize * 2);
            (p.read_volatile(), p.add(1).read_volatile())
        };
        if std::mem::replace(&mut m.seen[pair as usize], (begin, end)) == (begin, end) {
            continue;
        }
        let ns = nanos(begin, end, g.frequency);
        let us = (ns + 500) / 1_000;
        // A whole list (not a sub-span inside one), run by the card: for the
        // gaps between lists.
        if kind.is_whole_list() && begin != 0 && end > begin && ns < 10_000_000_000 {
            m.spans.push((begin, end));
            let code = match kind {
                Kind::Sync => 0,
                Kind::Check => 1,
                Kind::Prelude(_) => 2,
                _ => 3,
            };
            crate::timeline::card_list(code, begin, end);
        }
        use crate::framelog::{T, add};
        match kind {
            Kind::Sync => {
                add(T::CardSyncUs, us);
                add(T::CardSyncLists, 1);
            }
            Kind::Check => {
                add(T::CardCheckUs, us);
                add(T::CardCheckLists, 1);
            }
            Kind::Prelude(flags) => {
                if begin != 0 && end >= begin {
                    m.preludes.total.0 += 1;
                    m.preludes.total.1 += ns;
                    if flags == 0 {
                        m.preludes.barriers_only.0 += 1;
                        m.preludes.barriers_only.1 += ns;
                    } else {
                        if flags & PRELUDE_GATHERS != 0 {
                            m.preludes.gathers.0 += 1;
                            m.preludes.gathers.1 += ns;
                        }
                        if flags & PRELUDE_ALIASES != 0 {
                            m.preludes.aliases.0 += 1;
                            m.preludes.aliases.1 += ns;
                        }
                        if flags & PRELUDE_SYNCS != 0 {
                            m.preludes.syncs.0 += 1;
                            m.preludes.syncs.1 += ns;
                        }
                    }
                }
            }
            Kind::Lists => {
                add(T::CardListsUs, us);
                add(T::CardLists, 1);
                if let Some(name) = list_name {
                    let e = m.by_name.entry(name).or_insert((0, 0));
                    e.0 += 1;
                    e.1 += ns;
                }
            }
            Kind::Pipeline => {
                if let Some(e) = m.by_pipeline.get_mut(pipe_id as usize) {
                    e.0 += 1;
                    e.1 += ns;
                }
            }
            Kind::Clamp => {
                // Count every executed clamp (including sub-microsecond ones)
                // so fast clamps are not dropped from the sample denominator.
                if begin != 0 && end >= begin {
                    m.clamps.0 += 1;
                    m.clamps.1 += ns;
                }
            }
            Kind::Ambient(role) => {
                if begin != 0 && end >= begin {
                    let e = &mut m.ambient[role_index(role)];
                    e.0 += 1;
                    e.1 += ns;
                }
            }
        }
    }
    m.gap_frames += 1;
    if now.duration_since(m.gap_line) >= std::time::Duration::from_secs(5) {
        gaps_line(m, g.frequency);
        m.gap_line = now;
    }
    m.frames += 1;
    if m.frames >= 256 {
        let frames = m.frames as f64;
        let mut table: Vec<(String, (u64, u64))> = m.by_name.drain().collect();
        table.sort_by_key(|&(_, (_, ns))| std::cmp::Reverse(ns));
        let all: u64 = table.iter().map(|&(_, (_, ns))| ns).sum();
        tracing::info!(
            "card time of the title's lists by what they bind, per frame over {} frames: {:.1} ms in {:.0} lists of {} kinds; the largest follow",
            m.frames,
            all as f64 / 1e6 / frames,
            table.iter().map(|&(_, (n, _))| n).sum::<u64>() as f64 / frames,
            table.len()
        );
        for (name, (n, ns)) in table.into_iter().take(24) {
            tracing::info!("  card {:6.2} ms a frame in {:5.1} lists: {name}", ns as f64 / 1e6 / frames, n as f64 / frames);
        }
        if m.by_pipeline.iter().any(|&(n, _)| n > 0) {
            let mut table: Vec<(usize, (u64, u64))> = m
                .by_pipeline
                .iter_mut()
                .enumerate()
                .filter_map(|(i, e)| {
                    let v = std::mem::take(e);
                    (v.0 > 0).then_some((i, v))
                })
                .collect();
            table.sort_by_key(|&(_, (_, ns))| std::cmp::Reverse(ns));
            let all: u64 = table.iter().map(|&(_, (_, ns))| ns).sum();
            tracing::info!(
                "card time by pipeline (from where it is bound to where the next is), per frame over {} frames: {:.1} ms in {:.0} bindings of {} pipelines; the largest follow",
                m.frames,
                all as f64 / 1e6 / frames,
                table.iter().map(|&(_, (n, _))| n).sum::<u64>() as f64 / frames,
                table.len()
            );
            for (id, (n, ns)) in table.into_iter().take(48) {
                let name = &m.pipeline_names[id];
                tracing::info!(
                    "  pipeline {:6.2} ms a frame in {:6.1} bindings ({:7.1} us each): {name}",
                    ns as f64 / 1e6 / frames,
                    n as f64 / frames,
                    ns as f64 / 1e3 / n.max(1) as f64
                );
            }
        }
        m.frames = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_is_named_by_the_pipelines_it_binds() {
        let mut names = std::collections::BTreeMap::new();
        assert_eq!(name_of(&names), "no pipeline (copies, clears, barriers)");
        names.insert("compute CS_Blur".to_string(), 1);
        assert_eq!(name_of(&names), "1 pipeline: compute CS_Blur");
        names.insert("[mesh 1111, pixel 2222]".to_string(), 40);
        names.insert("[vertex 3333, pixel 4444]".to_string(), 10);
        names.insert("a".repeat(100), 2);
        assert_eq!(
            name_of(&names),
            format!("4 pipelines (1c 1m 1v 1o): [mesh 1111, pixel 2222] / [vertex 3333, pixel 4444] / {}", "a".repeat(60))
        );
    }

    #[test]
    fn tied_counts_prefer_dominant_pipeline_kind_over_compute_lex_order() {
        let mut names = std::collections::BTreeMap::new();
        names.insert("[compute 0000000000000001]".to_string(), 1);
        names.insert("[mesh 1111111111111111, pixel aaaaaaaaaaaaaaaa]".to_string(), 1);
        names.insert("[mesh 2222222222222222, pixel bbbbbbbbbbbbbbbb]".to_string(), 1);
        names.insert("[mesh 3333333333333333, pixel cccccccccccccccc]".to_string(), 1);
        names.insert("[mesh 4444444444444444, pixel dddddddddddddddd]".to_string(), 1);
        assert_eq!(
            name_of(&names),
            "5 pipelines (1c 4m): [mesh 1111111111111111, pixel aaaaaaaaaaaaaaaa] / [mesh 2222222222222222, pixel bbbbbbbbbbbbbbbb] / [mesh 3333333333333333, pixel cccccccccccccccc]"
        );
    }

    #[test]
    fn a_pairs_length_is_in_microseconds_of_the_queues_clock() {
        assert_eq!(micros(1_000, 11_000, 10_000_000), 1_000);
        assert_eq!(micros(0, 25_000_000, 25_000_000), 1_000_000);
        // Not written, or the wrong way round: nothing.
        assert_eq!(micros(5, 5, 1_000), 0);
        assert_eq!(micros(9, 5, 1_000), 0);
        assert_eq!(micros(1, 2, 0), 0);
        // A stale second stamp from the ring's last round cannot add hours.
        assert_eq!(micros(1, u64::MAX, 1), 10_000_000);
        // Sub-microsecond resolution is preserved in nanoseconds.
        assert_eq!(nanos(1_000, 1_500, 1_000_000_000), 500);
    }

    #[test]
    fn spans_union_and_gap_buckets() {
        // 1 GHz clock: 1 tick = 1 ns.
        let freq = 1_000_000_000;
        let mut spans = vec![
            (100_000, 300_000),       // 200 us
            (250_000, 400_000),       // overlaps 50 us; extends to 400 us (+100 us union, +150 us summed)
            (450_000, 500_000),       // gap 50 us (<0.1 ms, bucket 0); runs 50 us
            (1_000_000, 1_200_000),   // gap 500 us (0.1..2 ms, bucket 1); runs 200 us
            (6_200_000, 6_300_000),   // gap 5 ms (2..20 ms, bucket 2); runs 100 us
            (31_300_000, 31_400_000), // gap 25 ms (>=20 ms, bucket 3); runs 100 us
        ];
        spans.reverse(); // unsorted input
        let s = analyze_spans(&mut spans, freq);
        assert_eq!(s.running_ns, 750_000);
        assert_eq!(s.summed_ns, 800_000);
        assert_eq!(s.gaps[0], (1, 50_000));
        assert_eq!(s.gaps[1], (1, 500_000));
        assert_eq!(s.gaps[2], (1, 5_000_000));
        assert_eq!(s.gaps[3], (1, 25_000_000));
    }

    #[test]
    fn deferred_pair_runs_coalesce_and_split_at_wrap() {
        let mut pairs = vec![PAIRS - 1, 3, 1, 2, 10, 11, 2, 0];
        let mut runs = Vec::new();
        for_each_pair_run(&mut pairs, |start, count| runs.push((start, count)));
        assert_eq!(runs, vec![(0, 4), (10, 2), (PAIRS - 1, 1)]);
    }
}
