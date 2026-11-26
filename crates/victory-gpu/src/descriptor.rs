//! Descriptor heaps: zeroed memory, with handles that are plain addresses
//! (CPU and GPU alike, as on the console).
//!
//! Descriptor sizes: views 32 bytes and samplers 16, the size of RDNA 2's
//! image and sampler descriptors, so a title that copies descriptors itself
//! moves whole ones. Render target and depth views are ours alone; 128 bytes
//! leaves room for whatever stride a title assumes.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, DESCRIPTOR_HEAP, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::{Memory, PAGEABLE_IIDS};

#[cfg(windows)]
pub(crate) mod host;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    nodes: u32,
}

/// Newer titles (the title) pass the description followed by
/// memory of their own for the descriptors: an address and its size in
/// bytes, or a null address to have the heap allocate (inferred from the
/// title's call sites; older titles pass the plain description).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Placement {
    address: u64,
    size: u64,
}

#[repr(C)]
pub(crate) struct Heap {
    object: Object,
    desc: HeapDesc,
    /// The first descriptor: in `memory`, or in the title's own memory.
    pub(crate) start: u64,
    memory: Option<Memory>,
    /// Shader-visible view and sampler heaps get a host heap with the same
    /// descriptor order when a draw first uses them (decision 0007, step
    /// 3); slots written before wait in `pending`.
    #[cfg(windows)]
    host: std::sync::OnceLock<Option<host::HostHeap>>,
    #[cfg(windows)]
    pending: std::sync::Mutex<Vec<u32>>,
    /// Changed pages of a placed shader-visible heap. Some titles copy
    /// descriptor records into it as bytes, without a descriptor API call.
    #[cfg(windows)]
    written: Option<crate::watch::Tracked>,
}

pub(crate) fn heap<'a>(this: This) -> &'a Heap {
    // SAFETY: called from descriptor heap methods only.
    unsafe { &*this.cast::<Heap>() }
}

impl Heap {
    /// Whether this is a sampler heap.
    pub(crate) fn samplers(&self) -> bool {
        self.desc.kind == SAMPLERS
    }

    /// The host heap, made on first use from what the title wrote so far.
    /// Made late because a host view heap the size of the title's
    /// costs over 100 MB of commit, which its boot needs for its page pool.
    #[cfg(windows)]
    pub(crate) fn host(&self) -> Option<&host::HostHeap> {
        if let Some(h) = self.host.get() {
            return h.as_ref();
        }
        if self.desc.flags & SHADER_VISIBLE == 0 || !matches!(self.desc.kind, VIEWS_KIND | SAMPLERS)
        {
            return None;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // A recorder can take the fast path as soon as the OnceLock is
        // initialized. Publish only after replaying the queued writes.
        self.host
            .get_or_init(|| {
                let step = u64::from(increment(self.desc.kind)?);
                let h = host::HostHeap::new(self.samplers(), self.desc.count)?;
                for i in pending.drain(..) {
                    h.mirror(i, self.start + u64::from(i) * step, false);
                }
                Some(h)
            })
            .as_ref()
    }

    /// The handle of descriptor `index` of this heap.
    #[cfg(windows)]
    pub(crate) fn handle(&self, index: u32) -> Option<u64> {
        let step = u64::from(increment(self.desc.kind)?);
        (index < self.desc.count).then(|| self.start + u64::from(index) * step)
    }

    /// The descriptor index of `handle` in this heap, if it lies in it.
    pub(crate) fn index(&self, handle: u64) -> Option<u32> {
        let step = u64::from(increment(self.desc.kind)?);
        let at = handle.checked_sub(self.start)?;
        let index = at / step;
        (index < u64::from(self.desc.count)).then_some(index as u32)
    }
}

const VIEWS_KIND: u32 = 0;
const SAMPLERS: u32 = 1;
const SHADER_VISIBLE: u32 = 1;

/// Shader-visible heaps by address range, for mirroring descriptor writes:
/// start, end, heap.
///
/// Read by every lookup and by [`sync_heaps`], written only when a heap is
/// made or dropped. It was a mutex, and [`sync_heaps`] holds it for its
/// whole pass (15 ms a frame on the submitting thread): the profile of run
/// 225 has the title's six recording threads waiting 48.5 ms a frame in
/// [`shader_slot`] for it, each lookup itself a few nanoseconds. Readers no
/// longer wait for each other. Nothing a holder calls takes it again.
#[cfg(windows)]
static SHADER_HEAPS: std::sync::RwLock<Vec<(u64, u64, usize)>> = std::sync::RwLock::new(Vec::new());

/// One [`sync_heaps`] at a time, as when the list above was a mutex.
#[cfg(windows)]
static SYNCING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shader-visible heap holding `handle`, and the descriptor's index.
#[cfg(windows)]
fn shader_slot<'a>(handle: u64) -> Option<(&'a Heap, u32)> {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let &(_, _, at) = heaps
        .iter()
        .find(|&&(start, end, _)| (start..end).contains(&handle))?;
    // SAFETY: registered heaps are live (removed when dropped).
    let heap = unsafe { &*(at as *const Heap) };
    Some((heap, heap.index(handle)?))
}

/// Makes the host descriptor for what the title wrote at `handle`, if it
/// is in a shader-visible heap.
#[cfg(windows)]
fn mirror(handle: u64) {
    let Some((heap, index)) = shader_slot(handle) else {
        return;
    };
    let mut pending = heap.pending.lock().unwrap_or_else(|e| e.into_inner());
    match heap.host.get() {
        None => pending.push(index),
        Some(host) => {
            drop(pending);
            if let Some(host) = host {
                host.mirror(index, handle, false);
            }
        }
    }
}

/// Mirrors records copied directly into placed shader-visible heaps. Calls
/// to `Create*View` are already mirrored by [`mirror`]; raw CPU copies leave
/// only write-watch pages to reveal which slots changed.
///
/// Upstream VIctory 86a5ed6 does the same and counts 1,300 to 14,400 such
/// slots a frame in the world of the title this fork works on, against a
/// few hundred views made by calls; without it those host slots stayed
/// null, or went on showing what they showed before.
/// `VICTORY_HEAP_SYNC=0`: not done, as before. [`SYNCED`] counts.
#[cfg(windows)]
pub(crate) fn sync_heaps() {
    use std::sync::atomic::Ordering::Relaxed;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC").is_none_or(|v| v != "0")) {
        return;
    }
    let started = std::time::Instant::now();
    let (mut pages, mut looked, mut mirrored) = (0u64, 0u64, 0u64);
    // One page of bytes for every page looked at, and one list of the
    // slots to mirror for every page: neither is allocated per page.
    let mut page_bytes = vec![0u8; crate::watch::PAGE];
    let mut due: Vec<(u32, u64, [u32; 3])> = Vec::new();
    let _one = SYNCING.lock().unwrap_or_else(|e| e.into_inner());
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    for &(start, end, at) in heaps.iter() {
        // SAFETY: registered heaps are live (removed when dropped).
        let heap = unsafe { &*(at as *const Heap) };
        let (Some(Some(host)), Some(written), Some(step)) =
            (heap.host.get(), &heap.written, increment(heap.desc.kind))
        else {
            continue;
        };
        let step = u64::from(step);
        // Capped host heaps have no counterparts for the title slots reserved
        // for per-draw tables; raw writes there must not be mirrored.
        let mirrored_count = heap.desc.count.min(host.count());
        for (range_from, range_end) in written.take(start as usize, end as usize) {
            let mut page = range_from & !(crate::watch::PAGE - 1);
            while page < range_end {
                let from = page.max(range_from);
                let to = (page + crate::watch::PAGE).min(range_end);
                // The page's records are read through the kernel, into a
                // copy: a page the title unmaps meanwhile fails the read
                // where 2,048 reads in place would fault.
                let slice = &mut page_bytes[..to - from];
                if crate::host::read_into(from as *const u8, slice) {
                    pages += 1;
                    let slots = changed_slots(from, to, start as usize, step, mirrored_count);
                    // The page's records in one go, under one lock
                    // (`HostHeap::mirror_copied_page`); one by one below
                    // with `VICTORY_HEAP_SYNC_PAGE=0`.
                    let slots = if page_at_once() {
                        let (seen, made) = host.mirror_copied_page(slots, (start, step), from, slice, &mut due);
                        looked += seen;
                        mirrored += made;
                        0..0
                    } else {
                        slots
                    };
                    for index in slots {
                        let handle = start + index * step;
                        // A record that straddles the range's ends is left
                        // to the range that holds its first byte.
                        let Some(at) = (handle as usize).checked_sub(from) else {
                            continue;
                        };
                        let Some(record) = slice.get(at..at + step as usize) else {
                            continue;
                        };
                        looked += 1;
                        // Only a record that is not the one last seen there
                        // (`HostHeap::mirror_copied`).
                        if host.mirror_copied(index as u32, handle, record) {
                            mirrored += 1;
                        }
                    }
                }
                page += crate::watch::PAGE;
            }
        }
    }
    drop(heaps);
    for (count, n) in SYNCED.iter().zip([pages, looked, mirrored, started.elapsed().as_micros() as u64]) {
        count.fetch_add(n, Relaxed);
    }
}

/// Since the last frame line, of [`sync_heaps`]: changed pages of placed
/// shader-visible heaps looked at, slots on them, slots whose record was
/// not the one last seen (mirrored), and the microseconds it took.
#[cfg(windows)]
pub(crate) static SYNCED: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// With the frame line: what [`sync_heaps`] did per frame over `frames`.
/// Nothing while no heap page changed.
#[cfg(windows)]
pub(crate) fn sync_line(frames: f64) {
    let [pages, looked, mirrored, micros] = [0, 1, 2, 3].map(|i| SYNCED[i].swap(0, std::sync::atomic::Ordering::Relaxed));
    if pages == 0 {
        return;
    }
    tracing::info!(
        "descriptor records the title copied into its heap as bytes (VICTORY_HEAP_SYNC=0: not looked for): per frame \
         {:.1} changed heap pages, {:.0} slots looked at, {:.1} whose record was new and was mirrored, {:.0} left to the \n         draws that read them through tables (VICTORY_HEAP_SYNC_TABLES=1 mirrors those too), {:.2} ms",
        pages as f64 / frames,
        looked as f64 / frames,
        mirrored as f64 / frames,
        host::COPIED_TABLED.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames,
        micros as f64 / 1000.0 / frames
    );
}

/// Whether [`sync_heaps`] hands a changed page's records to the host heap
/// in one go (`host::HostHeap::mirror_copied_page`). On by default: the
/// same records are mirrored either way. `VICTORY_HEAP_SYNC_PAGE=0`: one
/// by one, as before.
#[cfg(windows)]
fn page_at_once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_PAGE").is_none_or(|v| v != "0"))
}

/// Title descriptor slots in a changed byte range that have host counterparts.
/// `range_end` is exclusive.
#[cfg(windows)]
fn changed_slots(
    range_from: usize,
    range_end: usize,
    heap_start: usize,
    step: u64,
    mirrored_count: u32,
) -> std::ops::Range<u64> {
    let from = (range_from - heap_start) as u64;
    let to = (range_end - heap_start) as u64;
    let first = from / step;
    let last = to.div_ceil(step).min(u64::from(mirrored_count));
    first.min(last)..last
}

/// Gives back dynamic slots of the host heap behind the title heap at
/// `heap`, if that heap still exists.
#[cfg(windows)]
pub(crate) fn release_dynamic(heap: usize, first: u32, n: u32) {
    let heaps = SHADER_HEAPS.read().unwrap_or_else(|e| e.into_inner());
    if heaps.iter().any(|&(_, _, h)| h == heap)
        // SAFETY: registered heaps are live (removed when dropped).
        && let Some(Some(host)) = unsafe { &*(heap as *const Heap) }.host.get()
    {
        host.release(first, n);
    }
}

#[cfg(windows)]
impl Drop for Heap {
    fn drop(&mut self) {
        let at = std::ptr::from_ref::<Heap>(self) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.retain(|&(_, _, h)| h != at);
    }
}

/// Bytes per descriptor, by heap type (views, samplers, render targets,
/// depth).
fn increment(kind: u32) -> Option<u32> {
    [32, 16, 128, 128].get(kind as usize).copied()
}

/// Device method.
pub(crate) extern "system" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

/// What our render target views hold: the resource and the view
/// description, turned into a host view when a command uses them.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RtvRecord {
    tag: u32,
    described: u32,
    pub(crate) resource: This,
    desc: [u32; 6],
}
const RTV_TAG: u32 = u32::from_le_bytes(*b"vRTV");
const _: () = assert!(size_of::<RtvRecord>() <= 112);

impl RtvRecord {
    /// The view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC> {
        const TEXTURE_2D: u32 = 4;
        self.host_desc(TEXTURE_2D)
    }

    /// The depth view description in the host's type (the same layout).
    #[cfg(windows)]
    pub(crate) fn depth_desc(
        &self,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_VIEW_DESC> {
        const TEXTURE_2D: u32 = 3;
        self.host_desc(TEXTURE_2D)
    }

    /// The description words as a host type, the format as the host has it.
    /// Without one, a typeless host copy gets a 2D view (`dimension`) in
    /// the title's format, which the host needs spelled out.
    #[cfg(windows)]
    fn host_desc<T>(&self, dimension: u32) -> Option<T> {
        assert!(size_of::<T>() <= size_of::<[u32; 6]>());
        let mut words = if self.described != 0 {
            self.desc
        } else {
            [
                crate::resource::view_format(self.resource)?,
                dimension,
                0,
                0,
                0,
                0,
            ]
        };
        // A target or depth view: of a target, in its stand-in format.
        words[0] = crate::resource::target_format(crate::resource::pc_format(words[0]));
        // SAFETY: both host view descriptions are 24 bytes in this layout.
        Some(unsafe { (&raw const words).cast::<T>().read_unaligned() })
    }
}

/// Device method: records the view at `handle` (descriptor memory).
pub(crate) extern "system" fn create_rtv(
    _: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    if handle == 0 {
        return;
    }
    // SAFETY: the title passes a description or null.
    let described = unsafe { desc.as_ref() };
    let record = RtvRecord {
        tag: RTV_TAG,
        described: u32::from(described.is_some()),
        resource,
        desc: described.copied().unwrap_or_default(),
    };
    // SAFETY: the handle is a descriptor slot, at least 112 bytes.
    unsafe { (handle as *mut RtvRecord).write_unaligned(record) };
}

/// Device method: a depth view, recorded as render target views are.
pub(crate) extern "system" fn create_dsv(
    this: This,
    resource: This,
    desc: *const [u32; 6],
    handle: u64,
) {
    create_rtv(this, resource, desc, handle);
    if handle != 0 {
        // SAFETY: just written by `create_rtv`.
        unsafe { (handle as *mut u32).write_unaligned(DSV_TAG) };
    }
}
const DSV_TAG: u32 = u32::from_le_bytes(*b"vDSV");

/// A shader view or sampler as the title described it (descriptions in the
/// host's layout, kept as words), for the host to build its own from.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum View {
    /// Constant buffer: GPU address and size.
    Constant(u64, u32),
    /// Shader resource: resource, description (none: the resource's own).
    Shader(usize, Option<[u32; 10]>),
    /// Unordered access: resource, counter resource, description.
    Unordered(usize, usize, Option<[u32; 10]>),
    Sampler([u32; 13]),
    /// The console's own sampler description: flags, filters per axis,
    /// addressing, LOD and anisotropy settings, border color, then
    /// console-only tuning words.
    ConsoleSampler([u32; 27]),
    /// A view of memory without a resource object: whether it is unordered
    /// access, the resource description, then the view's (the plain one
    /// followed by the memory address and console fields).
    Placed(bool, [u32; 14], [u32; 16]),
}

impl View {
    /// Whether the view reads buffer memory (constant buffers, buffer views
    /// of resources or of memory) or memory the title placed a texture in:
    /// such views get host slots only for draws.
    #[cfg(windows)]
    fn is_buffer(&self) -> bool {
        match self {
            View::Constant(..) | View::Placed(..) => true,
            View::Shader(r, _) | View::Unordered(r, _, _) => {
                crate::resource::buffer_bytes(*r as This).is_some()
            }
            View::Sampler(_) | View::ConsoleSampler(_) => false,
        }
    }
}

/// Every distinct view in use; a descriptor holds a tag, an index into it
/// and the entry's generation, which survive titles copying descriptors as
/// bytes. A view of a resource lives as long as the resource: when the
/// title releases it, its entries are freed for reuse under a new
/// generation, so descriptors (and host slots made from them) naming the
/// old one go stale instead of naming whatever is made at the same address
/// next.
///
/// Views without a resource object have nothing that releases them, and a
/// title copies descriptors as bytes, so nothing says when the last
/// descriptor naming an entry is gone: such entries were kept for the run.
/// The title writes some 14,000 constant buffer views a frame,
/// each at the address its constants have that frame: 2,450,139 entries
/// after four minutes of play, 1,047 MB with the index, and 11,000 more
/// every second (run 65). So the two kinds that carry an address are not
/// entries any more: their records name them whole ([`constant_words`],
/// [`placed_words`]), and the table holds only what is bounded: views of
/// resource objects (freed with the resource), samplers (as many as there
/// are sampler states), and the shapes of placed views (their descriptions
/// without the address: as many as the title has kinds of textures and
/// buffers, however often it moves them).
/// `VICTORY_VIEW_INLINE=0`: every view is an entry, as before.
struct Views {
    /// Each entry's view and generation.
    list: Vec<(View, u32)>,
    index: std::collections::BTreeMap<View, u32>,
    /// Entries naming each resource.
    by_resource: std::collections::BTreeMap<usize, Vec<u32>>,
    free: Vec<u32>,
    /// The shapes of views of placed memory, and where each is.
    shapes: Vec<Shape>,
    shape_index: std::collections::BTreeMap<Shape, u32>,
}

/// Read far more often than written: every slot a draw reads through a
/// table is looked up here, on several recording threads at once in the
/// world. Readers share it; only a view not seen before (a new table entry
/// or shape) and a released resource take it alone.
static VIEWS: std::sync::RwLock<Views> = std::sync::RwLock::new(Views {
    list: Vec::new(),
    index: std::collections::BTreeMap::new(),
    by_resource: std::collections::BTreeMap::new(),
    free: Vec::new(),
    shapes: Vec::new(),
    shape_index: std::collections::BTreeMap::new(),
});
const VIEW_TAG: u32 = u32::from_le_bytes(*b"vVIE");

/// A record is the tag and two words, `i` and `generation` (the host keeps
/// them as one 64-bit key per slot). The top two bits of `generation` say
/// what the other 62 bits are: 0, entry `i` of the table at that
/// generation; [`CONSTANT`], a constant buffer view, whole; [`PLACED`], a
/// view of placed memory: its address and the number of its shape.
const KIND_SHIFT: u32 = 30;
/// Table generations stay below the kind bits (and above 0).
const GENERATIONS: u32 = (1 << KIND_SHIFT) - 1;
const CONSTANT: u32 = 1;
const PLACED: u32 = 2;
/// Bits of a constant buffer view's address in its record: any address a
/// program can have. The 15 bits above them are its size.
const CONSTANT_ADDRESS_BITS: u32 = 47;
/// Bits of a placed view's address in its record: placed memory is title
/// memory, which lies below 1 TiB. The 22 bits above them number its shape.
const PLACED_ADDRESS_BITS: u32 = 40;
const SHAPES: usize = 1 << (62 - PLACED_ADDRESS_BITS);

/// A view of placed memory without its address: whether it is unordered
/// access, the resource description, and the view's words but the two that
/// hold the address (10 and 11).
type Shape = (bool, [u32; 14], [u32; 14]);

/// Whether constant buffer views and views of placed memory are named whole
/// in their records ([`Views`]). On by default; `VICTORY_VIEW_INLINE=0`
/// makes every view a table entry, as before.
fn inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_INLINE").is_none_or(|v| v != "0"))
}

/// Views named whole in their records since the start: constant buffer
/// views, views of placed memory (for the memory line).
static NAMED_WHOLE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The two record words of the 62 bits `payload` of kind `kind`.
fn kind_words(kind: u32, payload: u64) -> [u32; 2] {
    [payload as u32, kind << KIND_SHIFT | (payload >> 32) as u32]
}

/// The 62 bits two record words carry beside their kind.
fn payload(i: u32, generation: u32) -> u64 {
    u64::from(generation & GENERATIONS) << 32 | u64::from(i)
}

/// The record words that name the constant buffer view of `size` bytes at
/// `address` whole; `None` if they cannot: an address past 47 bits, or a
/// size of 16 KiB or more that is no multiple of 256 or reaches 4 MiB (the
/// size has 15 bits: bytes below 16 KiB, else units of 256 bytes). Such a
/// view is a table entry.
fn constant_words(address: u64, size: u32) -> Option<[u32; 2]> {
    if address >> CONSTANT_ADDRESS_BITS != 0 {
        return None;
    }
    let code = if size < 1 << 14 {
        u64::from(size)
    } else if size.is_multiple_of(256) && size >> 8 < 1 << 14 {
        1 << 14 | u64::from(size >> 8)
    } else {
        return None;
    };
    Some(kind_words(CONSTANT, code << CONSTANT_ADDRESS_BITS | address))
}

/// The constant buffer view [`constant_words`] named.
fn constant_of(i: u32, generation: u32) -> View {
    let payload = payload(i, generation);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 { code } else { (code & 0x3fff) << 8 };
    View::Constant(payload & ((1 << CONSTANT_ADDRESS_BITS) - 1), size)
}

/// A placed view's shape and its address.
fn shape_of(unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> (Shape, u64) {
    let mut rest = [0u32; 14];
    rest[..10].copy_from_slice(&desc[..10]);
    rest[10..].copy_from_slice(&desc[12..]);
    (
        (unordered, *resource, rest),
        u64::from(desc[10]) | u64::from(desc[11]) << 32,
    )
}

/// The record words that name the view of placed memory at `address` with
/// shape number `shape`.
fn placed_words(shape: u32, address: u64) -> [u32; 2] {
    kind_words(PLACED, u64::from(shape) << PLACED_ADDRESS_BITS | address)
}

impl Views {
    /// The number of `shape`, a new one if it is not there yet; `None` when
    /// the shapes are full (the view is then a table entry).
    fn shape(&mut self, shape: Shape) -> Option<u32> {
        if let Some(&at) = self.shape_index.get(&shape) {
            return Some(at);
        }
        if self.shapes.len() >= SHAPES {
            return None;
        }
        let at = self.shapes.len() as u32;
        self.shapes.push(shape);
        self.shape_index.insert(shape, at);
        Some(at)
    }

    /// The view of placed memory [`placed_words`] named.
    fn placed_of(&self, i: u32, generation: u32) -> Option<View> {
        let payload = payload(i, generation);
        let address = payload & ((1 << PLACED_ADDRESS_BITS) - 1);
        let &(unordered, resource, rest) = self.shapes.get((payload >> PLACED_ADDRESS_BITS) as usize)?;
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&rest[..10]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        desc[12..].copy_from_slice(&rest[10..]);
        Some(View::Placed(unordered, resource, desc))
    }

    /// The record words of `view` as a table entry, if it has one.
    fn entry_of(&self, view: &View) -> Option<[u32; 2]> {
        let &i = self.index.get(view)?;
        Some([i, self.list[i as usize].1])
    }

    /// The record words of `view` as a table entry: its entry (a new or a
    /// freed one if the view is not there yet) and that entry's generation.
    fn entry(&mut self, view: View) -> [u32; 2] {
        let i = match self.index.get(&view) {
            Some(&i) => i,
            None => {
                let i = match self.free.pop() {
                    Some(i) => {
                        self.list[i as usize].0 = view.clone();
                        i
                    }
                    None => {
                        self.list.push((view.clone(), 1));
                        self.list.len() as u32 - 1
                    }
                };
                for r in view.resources().into_iter().filter(|&r| r != 0) {
                    self.by_resource.entry(r).or_default().push(i);
                }
                self.index.insert(view, i);
                i
            }
        };
        [i, self.list[i as usize].1]
    }
}

/// The two words that name `view` in a record: the view itself where its
/// kind allows ([`Views`]), else its table entry.
fn words_for(view: View) -> [u32; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    if inline() {
        match &view {
            View::Constant(address, size) => {
                if let Some(words) = constant_words(*address, *size) {
                    NAMED_WHOLE[0].fetch_add(1, Relaxed);
                    return words;
                }
            }
            View::Placed(unordered, resource, desc) => {
                let (shape, address) = shape_of(*unordered, resource, desc);
                if address >> PLACED_ADDRESS_BITS == 0 {
                    // Nearly every placed view has a shape seen before.
                    let known = views_read().shape_index.get(&shape).copied();
                    let shape = known.or_else(|| views_write().shape(shape));
                    if let Some(shape) = shape {
                        NAMED_WHOLE[1].fetch_add(1, Relaxed);
                        return placed_words(shape, address);
                    }
                }
            }
            _ => {}
        }
    }
    // A view written before keeps its entry and generation.
    if let Some(words) = views_read().entry_of(&view) {
        return words;
    }
    views_write().entry(view)
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// For the memory line: the distinct views kept ([`Views`]), those of them
/// free for reuse, and the bytes the table and its index hold for them (an
/// estimate: an entry of the table, and one of the index with its share of
/// a tree node; the shapes likewise); then the entries that are constant
/// buffer views and views of placed memory (those that did not fit a
/// record, or all of them with `VICTORY_VIEW_INLINE=0`), the shapes of
/// placed views kept, and the views named whole in their records since the
/// start: constant buffer views, views of placed memory.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn views_kept() -> [u64; 8] {
    use std::sync::atomic::Ordering::Relaxed;
    let views = views_read();
    let each = size_of::<(View, u32)>() as u64;
    let shape = size_of::<Shape>() as u64;
    let (mut constants, mut placed) = (0, 0);
    for (view, _) in &views.list {
        match view {
            View::Constant(..) => constants += 1,
            View::Placed(..) => placed += 1,
            _ => {}
        }
    }
    [
        views.list.len() as u64,
        views.free.len() as u64,
        views.list.capacity() as u64 * each
            + views.index.len() as u64 * each * 3 / 2
            + views.shapes.capacity() as u64 * shape
            + views.shape_index.len() as u64 * shape * 3 / 2,
        constants,
        placed,
        views.shapes.len() as u64,
        NAMED_WHOLE[0].load(Relaxed),
        NAMED_WHOLE[1].load(Relaxed),
    ]
}

impl View {
    /// The resource objects the view names.
    fn resources(&self) -> [usize; 2] {
        match *self {
            View::Shader(r, _) => [r, 0],
            View::Unordered(r, counter, _) => [r, counter],
            _ => [0, 0],
        }
    }

    /// The texture object the view is of, if that texture has no host copy
    /// yet (`crate::resource::host_waits`): a slot written with such a
    /// view is left null until the texture is first used.
    #[cfg(windows)]
    fn waiting_texture(&self) -> Option<usize> {
        match *self {
            View::Shader(r, _) | View::Unordered(r, _, _)
                if crate::resource::host_waits(r as This) =>
            {
                Some(r)
            }
            _ => None,
        }
    }
}

/// Title slots (their handles) written with a view of a texture object
/// that had no host copy then, by texture. A title texture gets its host
/// copy on first use (`resource.rs` `Hosted`), and the title
/// writes each texture's views into its view heap when it creates the
/// texture: making those host slots would make every host copy at once.
/// They are made when the texture is: translated shaders index the heap
/// directly, so a slot is not always made again by the draw that reads it.
#[cfg(windows)]
static WAITING: std::sync::Mutex<std::collections::BTreeMap<usize, Vec<u64>>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Textures given their host copy since [`make_waiting`] last ran.
#[cfg(windows)]
static MADE_LATE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Title texture `resource` was given its host copy (called under that
/// texture's own lock: nothing else is locked here).
#[cfg(windows)]
pub(crate) fn texture_made(resource: usize) {
    MADE_LATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(resource);
}

/// The slot at `handle` was written with a view of texture `resource`,
/// which has no host copy: it waits for one.
#[cfg(windows)]
fn wait_for(resource: usize, handle: u64) {
    /// A texture with more slots waiting than this is in use for all we
    /// know (its views are being copied about): its host copy is made.
    const MOST: usize = 64;
    let many = {
        let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
        let slots = waiting.entry(resource).or_default();
        if !slots.contains(&handle) {
            slots.push(handle);
        }
        slots.len() > MOST
    };
    if many {
        // Makes it, and notes it made.
        let _ = crate::resource::host_copy(resource as This);
    } else if !crate::resource::host_waits(resource as This) {
        // Made by another thread since the slot was looked at: that making
        // may have been taken by `make_waiting` before this slot was noted.
        texture_made(resource);
    }
}

/// Makes the host slots that waited for a texture's host copy, for the
/// textures made since the last call. Called before a submission runs, by
/// the thread that submits: a slot is read when a list runs.
#[cfg(windows)]
pub(crate) fn make_waiting() {
    let made = std::mem::take(&mut *MADE_LATE.lock().unwrap_or_else(|e| e.into_inner()));
    for resource in made {
        let handles = WAITING
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&resource);
        for handle in handles.into_iter().flatten() {
            // Only if the slot still holds a view of that texture: the
            // title may have written it since (and a view of another
            // texture without a host copy must go on waiting).
            // (Looked up first: the handle is read only while its heap is
            // there.)
            let Some((heap, index)) = shader_slot(handle) else {
                continue;
            };
            let same = match view(handle) {
                Some(View::Shader(r, _) | View::Unordered(r, _, _)) => r == resource,
                _ => false,
            };
            if same && let Some(Some(host)) = heap.host.get() {
                host.mirror(index, handle, true);
            }
        }
    }
}

fn record(handle: u64, view: View) {
    if handle == 0 {
        return;
    }
    let [i, generation] = words_for(view);
    // SAFETY: the handle is a descriptor slot, at least 16 bytes.
    unsafe { (handle as *mut [u32; 3]).write_unaligned([VIEW_TAG, i, generation]) };
    #[cfg(windows)]
    mirror(handle);
}

/// The title released `resource`: the views naming it go stale.
pub(crate) fn forget(resource: usize) {
    #[cfg(windows)]
    WAITING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&resource);
    let mut views = views_write();
    let Some(entries) = views.by_resource.remove(&resource) else {
        return;
    };
    for i in entries {
        let (view, generation) = views.list[i as usize].clone();
        // Entries freed through a view's other resource may hold another
        // view by now.
        if views.index.get(&view) != Some(&i) || !view.resources().contains(&resource) {
            continue;
        }
        views.index.remove(&view);
        // (Below the bits that say a record is no table entry.)
        views.list[i as usize].1 = ((generation + 1) & GENERATIONS).max(1);
        // The view's other resource (a counter) keeps a stale entry, which
        // `forget` of that resource skips.
        views.free.push(i);
    }
}

/// The view the record words `i` and `generation` name: the one they hold
/// whole, or the view of entry `i` if `generation` is still its own.
fn view_at(i: u32, generation: u32) -> Option<View> {
    match generation >> KIND_SHIFT {
        0 => {
            let views = views_read();
            let (view, current) = views.list.get(i as usize)?;
            (*current == generation).then(|| view.clone())
        }
        CONSTANT => Some(constant_of(i, generation)),
        PLACED => views_read().placed_of(i, generation),
        _ => None,
    }
}

/// The view recorded at `handle`, if one is (and its resource is alive).
pub(crate) fn view(handle: u64) -> Option<View> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
    if tag != VIEW_TAG {
        return None;
    }
    view_at(i, generation)
}

/// A description of `N` words, if the title passes one.
fn words<const N: usize>(desc: *const [u32; N]) -> Option<[u32; N]> {
    // SAFETY: the title passes a description or null.
    (!desc.is_null()).then(|| unsafe { desc.read_unaligned() })
}

/// Device method.
pub(crate) extern "system" fn create_cbv(_: This, desc: *const [u32; 4], handle: u64) {
    if let Some([lo, hi, size, _]) = words(desc) {
        let address = u64::from(lo) | u64::from(hi) << 32;
        record(handle, View::Constant(address, size));
    }
}

/// Device method.
pub(crate) extern "system" fn create_srv(
    _: This,
    resource: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    record(handle, View::Shader(resource as usize, words(desc)));
}

/// Device method.
pub(crate) extern "system" fn create_uav(
    _: This,
    resource: This,
    counter: This,
    desc: *const [u32; 10],
    handle: u64,
) {
    let view = View::Unordered(resource as usize, counter as usize, words(desc));
    record(handle, view);
}

/// Device methods 0x230 and 0x238: shader resource and unordered access
/// views of memory the title placed itself, `(resource desc, view desc,
/// handle)`.
pub(crate) extern "system" fn create_placed_srv(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(false, resource, desc));
    }
}

pub(crate) extern "system" fn create_placed_uav(
    _: This,
    resource: *const [u32; 14],
    desc: *const [u32; 16],
    handle: u64,
) {
    if let (Some(resource), Some(desc)) = (words(resource), words(desc)) {
        record(handle, View::Placed(true, resource, desc));
    }
}

/// Device method.
pub(crate) extern "system" fn create_sampler(_: This, desc: *const [u32; 13], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::Sampler(desc));
    }
}

/// Device method 0x1e8.
pub(crate) extern "system" fn create_sampler_x(_: This, desc: *const [u32; 27], handle: u64) {
    if let Some(desc) = words(desc) {
        record(handle, View::ConsoleSampler(desc));
    }
}

/// Device method: `count` descriptors of `kind` from `src` to `dst`.
pub(crate) extern "system" fn copy_simple(_: This, count: u32, dst: u64, src: u64, kind: u32) {
    let step = u64::from(increment(kind).unwrap_or(0));
    let len = u64::from(count) * step;
    if dst != 0 && src != 0 {
        // SAFETY: both ranges are descriptor slots the title owns.
        unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len as usize) };
        #[cfg(windows)]
        for i in 0..u64::from(count) {
            mirror(dst + i * step);
        }
    }
}

/// Device method: ranges of descriptors (start and count each) gathered
/// from the sources and scattered to the destinations, in order.
#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(crate) extern "system" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    let Some(step) = increment(kind) else {
        return;
    };
    // Each range as (start, count); a null size array means one descriptor
    // per range.
    let ranges = |n: u32, starts: *const u64, sizes: *const u32| -> Vec<(u64, u32)> {
        (0..n as usize)
            .map(|i| {
                // SAFETY: the title passes `n` starts and sizes (or null sizes).
                unsafe {
                    (
                        *starts.add(i),
                        if sizes.is_null() { 1 } else { *sizes.add(i) },
                    )
                }
            })
            .collect()
    };
    if dst_starts.is_null() || src_starts.is_null() {
        return;
    }
    let src = ranges(src_ranges, src_starts, src_sizes);
    let mut dst = ranges(dst_ranges, dst_starts, dst_sizes).into_iter();
    let (mut to, mut room) = dst.next().unwrap_or((0, 0));
    for (mut from, mut left) in src {
        while left > 0 {
            while room == 0 {
                let Some(next) = dst.next() else { return };
                (to, room) = next;
            }
            let n = left.min(room);
            copy_simple(std::ptr::null(), n, to, from, kind);
            let bytes = u64::from(n) * u64::from(step);
            (to, from, room, left) = (to + bytes, from + bytes, room - n, left - n);
        }
    }
}

/// The view recorded at `handle`, if one is.
pub(crate) fn rtv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, RTV_TAG)
}

/// The depth view recorded at `handle`, if one is.
pub(crate) fn dsv_record(handle: u64) -> Option<RtvRecord> {
    tagged_record(handle, DSV_TAG)
}

fn tagged_record(handle: u64, tag: u32) -> Option<RtvRecord> {
    if handle == 0 {
        return None;
    }
    // SAFETY: the handle is a descriptor slot the title passes back.
    let record = unsafe { (handle as *const RtvRecord).read_unaligned() };
    (record.tag == tag).then_some(record)
}

/// Device method.
pub(crate) extern "system" fn create_heap(
    _: This,
    desc_ptr: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(size) = increment(desc.kind).map(|i| u64::from(i) * u64::from(desc.count.max(1)))
    else {
        return E_INVALIDARG;
    };
    // SAFETY: read only as a hint: a title that passes the plain
    // description has its own stack or data after it.
    let placement = unsafe { desc_ptr.add(1).cast::<Placement>().read_unaligned() };
    // shortcut: a placement is recognised by its size matching the count,
    // since the plain and extended descriptions share the slot and the
    // interface version; find the flag that tells them apart if a title
    // trips over this.
    let placed = placement.address != 0 && placement.size == size;
    tracing::debug!(?desc, placed, "descriptor heap");
    let (start, memory) = if placed {
        (placement.address, None)
    } else {
        match Memory::zeroed(size, 64) {
            Ok(memory) => (memory.address(), Some(memory)),
            Err(hr) => return hr,
        }
    };
    let visible = desc.flags & SHADER_VISIBLE != 0 && matches!(desc.kind, VIEWS_KIND | SAMPLERS);
    let heap = Box::new(Heap {
        object: Object::new(&FUNCTIONS),
        desc,
        start,
        memory,
        #[cfg(windows)]
        host: std::sync::OnceLock::new(),
        #[cfg(windows)]
        pending: Default::default(),
        #[cfg(windows)]
        written: (placed && visible)
            .then(|| crate::watch::track(start as usize, size as usize, true))
            .flatten(),
    });
    #[cfg(windows)]
    if visible {
        let at = std::ptr::from_ref::<Heap>(&heap) as usize;
        let mut heaps = SHADER_HEAPS.write().unwrap_or_else(|e| e.into_inner());
        heaps.push((start, start + size, at));
    }
    #[cfg(not(windows))]
    let _ = visible;
    object::hand_out(DESCRIPTOR_HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &HEAP_IIDS).then_some(this);
    object::answer(DESCRIPTOR_HEAP, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(heap(this).desc) };
    }
}
/// The same address for the CPU and the GPU start.
extern "system" fn start(this: This) -> u64 {
    heap(this).start
}

/// IUnknown 3, object 4, device child 1, heap 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = desc as *const (); // 0x40
    f[9] = start as *const (); // 0x48 CPU
    f[10] = start as *const (); // 0x50 GPU
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    /// What newer titles pass; tests use it throughout, so that reading the
    /// placement stays inside the value.
    #[repr(C)]
    struct Extended(HeapDesc, Placement);

    fn create(desc: HeapDesc, placement: Placement, out: &mut This) -> HRESULT {
        let extended = Extended(desc, placement);
        create_heap(std::ptr::null(), &extended.0, &HEAP_IIDS[0], out)
    }

    #[cfg(windows)]
    #[test]
    fn raw_heap_sync_stops_before_dynamic_host_slots() {
        let start = 0x1000usize;
        let step = 32;
        let capped = 5;
        assert_eq!(
            changed_slots(
                start + 3 * step + 4,
                start + 4 * step + 8,
                start,
                step as u64,
                capped
            ),
            3..5
        );
        assert_eq!(
            changed_slots(
                start + 6 * step,
                start + 9 * step,
                start,
                step as u64,
                capped
            ),
            5..5
        );
    }

    #[test]
    fn heaps_hold_count_descriptors_from_their_start() {
        let null = std::ptr::null();
        let desc = HeapDesc {
            kind: 0,
            count: 1000,
            flags: 1,
            nodes: 0,
        };
        let none = Placement {
            address: 0,
            size: 0,
        };
        let mut h = null;
        assert_eq!(create(desc, none, &mut h), S_OK);
        let cpu = slot::<extern "system" fn(This) -> u64>(h, 0x48)(h);
        assert_eq!(cpu % 64, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), cpu);
        assert_eq!(increment_size(null, 0), 32);
        // SAFETY: the heap holds 1000 descriptors of 32 bytes.
        unsafe { (cpu as *mut u8).add(999 * 32 + 31).write(1) };
        assert_eq!(increment_size(null, 9), 0);
        let bad = HeapDesc { kind: 9, ..desc };
        assert_eq!(create(bad, none, &mut h), E_INVALIDARG);
    }

    /// A descriptor copied into a placed heap as bytes is mirrored before
    /// the next submission, even though no descriptor method saw the copy.
    #[cfg(windows)]
    #[test]
    fn records_copied_as_bytes_are_made_at_the_next_sync() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: SAMPLERS,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 16,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        if let Some(host) = heap(h).host() {
            let mut elsewhere = [0u64; 2];
            let source = elsewhere.as_mut_ptr() as u64;
            let sampler = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
            create_sampler(std::ptr::null(), &sampler, source);
            // SAFETY: the heap slot and source both hold 16 descriptor bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source as *const u8,
                    memory.cast::<u8>().add(5 * 16),
                    16,
                )
            };
            assert!(!host.made(5));
            sync_heaps();
            assert!(host.made(5));
        }
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: this allocation belongs to the test.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    /// Raw descriptor records copied into a shader-visible placed heap for
    /// deferred views (buffers, 3D UAVs, CBVs) must retype the heap's initial
    /// 2D null SRVs to matching null descriptors on `sync_heaps()` so shaders
    /// reading them before deferred make do not hit a descriptor-type mismatch.
    #[cfg(windows)]
    #[test]
    fn copied_deferred_records_retype_null_descriptors_and_survive_gpu_reads() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host_dev) = crate::host::host() else {
            return;
        };
        crate::host::verify_test_adapter(
            &host_dev,
            "copied_deferred_records_retype_null_descriptors_and_survive_gpu_reads",
        );
        // SAFETY: private write-watched page released at the end of the test.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let desc = HeapDesc {
            kind: VIEWS_KIND,
            count: 64,
            flags: SHADER_VISIBLE,
            nodes: 1,
        };
        let placement = Placement {
            address: memory as u64,
            size: 64 * 32,
        };
        let mut h: This = std::ptr::null();
        assert_eq!(create(desc, placement, &mut h), S_OK);
        let Some(host_heap) = heap(h).host() else {
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
            return;
        };
        for s in 0..9u32 {
            assert_eq!(host_heap.null_spec(s), host::NULL_SRV_2D);
        }

        let mut tmp = [0u64; 4];
        let tmp_ptr = tmp.as_mut_ptr() as u64;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let copy_slot = |idx: usize, src: *const u8| {
            // SAFETY: destination is inside the 64-slot placed heap page.
            unsafe {
                std::ptr::copy_nonoverlapping(src, memory.cast::<u8>().add(idx * 32), 32);
            }
        };
        let srv_words = |desc: D3D12_SHADER_RESOURCE_VIEW_DESC| -> [u32; 16] {
            let mut out = [0u32; 16];
            // SAFETY: 40-byte POD view description.
            let w: [u32; 10] = unsafe { std::mem::transmute(desc) };
            out[..10].copy_from_slice(&w);
            (out[10], out[11]) = (0x0000_0000, 0x7fec);
            out
        };
        let uav_words = |desc: D3D12_UNORDERED_ACCESS_VIEW_DESC| -> [u32; 16] {
            let mut out = [0u32; 16];
            // SAFETY: 40-byte POD view description.
            let w: [u32; 10] = unsafe { std::mem::transmute(desc) };
            out[..10].copy_from_slice(&w);
            (out[10], out[11]) = (0x0000_0000, 0x7fec);
            out
        };

        let mut buf_res = [0u32; 14];
        buf_res[0] = 1;
        buf_res[4] = 256;

        let buf_struct_srv = srv_words(D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 4,
                    StructureByteStride: 16,
                    ..Default::default()
                },
            },
        });
        let buf_typed_srv = srv_words(D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { NumElements: 4, ..Default::default() },
            },
        });
        let buf_raw_srv = srv_words(D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 4,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                    ..Default::default()
                },
            },
        });
        let buf_struct_uav = uav_words(D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 4,
                    StructureByteStride: 24,
                    ..Default::default()
                },
            },
        });
        let buf_typed_uav = uav_words(D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { NumElements: 4, ..Default::default() },
            },
        });
        let buf_raw_uav = uav_words(D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 4,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        });

        let tex3d_res = [4u32, 0, 0, 0, 4, 0, 4, 0x1_0004, 42, 1, 0, 0x105, 0, 0];
        let mut tex3d_desc = [0u32; 16];
        tex3d_desc[0] = 42; // DXGI_FORMAT_R32_UINT
        tex3d_desc[1] = 8; // DIMENSION_TEXTURE3D
        (tex3d_desc[10], tex3d_desc[11]) = (0x0010_0000, 0x7fec);

        // Slots 0..=8: Structured SRV, Typed SRV, Raw SRV, Structured UAV, Typed UAV,
        // Raw UAV, 3D UAV, CBV, and an extra deferred Raw SRV to test P2-B clearing.
        create_placed_srv(std::ptr::null(), &buf_res, &buf_struct_srv, tmp_ptr);
        copy_slot(0, tmp_ptr as *const u8);
        create_placed_srv(std::ptr::null(), &buf_res, &buf_typed_srv, tmp_ptr);
        copy_slot(1, tmp_ptr as *const u8);
        create_placed_srv(std::ptr::null(), &buf_res, &buf_raw_srv, tmp_ptr);
        copy_slot(2, tmp_ptr as *const u8);
        create_placed_uav(std::ptr::null(), &buf_res, &buf_struct_uav, tmp_ptr);
        copy_slot(3, tmp_ptr as *const u8);
        create_placed_uav(std::ptr::null(), &buf_res, &buf_typed_uav, tmp_ptr);
        copy_slot(4, tmp_ptr as *const u8);
        create_placed_uav(std::ptr::null(), &buf_res, &buf_raw_uav, tmp_ptr);
        copy_slot(5, tmp_ptr as *const u8);
        create_placed_uav(std::ptr::null(), &tex3d_res, &tex3d_desc, tmp_ptr);
        copy_slot(6, tmp_ptr as *const u8);
        create_cbv(std::ptr::null(), &[0x1000, 7, 256, 0], tmp_ptr);
        copy_slot(7, tmp_ptr as *const u8);
        create_placed_srv(std::ptr::null(), &buf_res, &buf_raw_srv, tmp_ptr);
        copy_slot(8, tmp_ptr as *const u8);

        sync_heaps();
        for s in 0..=8 {
            assert!(!host_heap.made(s));
        }
        assert_eq!(host_heap.null_spec(0), host::NULL_SRV_BUFFER);
        assert_eq!(host_heap.null_spec(1), host::null_srv_typed(2));
        assert_eq!(host_heap.null_spec(2), host::NULL_SRV_BUFFER);
        assert_eq!(host_heap.null_spec(3), host::NULL_UAV_BUFFER);
        assert_eq!(host_heap.null_spec(4), host::null_uav_typed(42));
        assert_eq!(host_heap.null_spec(5), host::NULL_UAV_BUFFER);
        assert_eq!(host_heap.null_spec(6), host::NULL_UAV_3D);
        assert_eq!(host_heap.null_spec(7), host::NULL_CBV);
        assert_eq!(host_heap.null_spec(8), host::NULL_SRV_BUFFER);
        assert!(host_heap.buffer_slots().contains(&8));

        // Transition between distinct non-2D null specs (while made == 0), and
        // confirm zeroing a deferred record clears both `null_spec` and `buffer_slots`.
        create_placed_uav(std::ptr::null(), &buf_res, &buf_raw_uav, tmp_ptr);
        copy_slot(0, tmp_ptr as *const u8);
        copy_slot(7, [0u8; 32].as_ptr());
        copy_slot(8, [0u8; 32].as_ptr());
        sync_heaps();
        assert_eq!(host_heap.null_spec(0), host::NULL_UAV_BUFFER);
        assert_eq!(host_heap.null_spec(7), host::NULL_SRV_2D);
        assert_eq!(host_heap.null_spec(8), host::NULL_SRV_2D);
        assert!(!host_heap.buffer_slots().contains(&8));

        // Restore Slot 0 (Structured SRV -> Raw null) and Slot 7 (CBV) so slots 0..=7 match `RS`.
        create_placed_srv(std::ptr::null(), &buf_res, &buf_struct_srv, tmp_ptr);
        copy_slot(0, tmp_ptr as *const u8);
        create_cbv(std::ptr::null(), &[0x1000, 7, 256, 0], tmp_ptr);
        copy_slot(7, tmp_ptr as *const u8);
        sync_heaps();
        assert_eq!(host_heap.null_spec(0), host::NULL_SRV_BUFFER);
        assert_eq!(host_heap.null_spec(7), host::NULL_CBV);

        // Execute a compute shader on the GPU reading directly from all eight
        // null-retyped deferred slots (0..=7) to verify hardware survival and semantics.
        const SHADER: &str = r#"
#define RS "UAV(u4), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0, numDescriptors=4), CBV(b0))"
RWByteAddressBuffer out_buf : register(u4);
ByteAddressBuffer null_struct_srv : register(t0);
Buffer<float4> null_typed_srv : register(t1);
ByteAddressBuffer null_raw_srv : register(t2);
RWByteAddressBuffer null_struct_uav : register(u0);
RWBuffer<uint> null_typed_uav : register(u1);
RWByteAddressBuffer null_raw_uav : register(u2);
RWTexture3D<uint> null_uav3d : register(u3);
cbuffer NullCbv : register(b0) { uint4 cval; };
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    uint v0 = null_struct_srv.Load(0) + asuint(null_typed_srv[0].x) + null_raw_srv.Load(0);
    null_struct_uav.Store(0, 0x11111111u);
    null_typed_uav[0] = 0x22222222u;
    uint v1 = null_struct_uav.Load(0) + null_typed_uav[0];
    null_raw_uav.Store(0, 0x12345678u);
    null_uav3d[uint3(0, 0, 0)] = 0x87654321u;
    uint v2 = null_raw_uav.Load(0) + null_uav3d[uint3(0, 0, 0)] + cval.x;
    out_buf.Store4(0, uint4(v0, v1, v2, 0xA5A5A5A5u));
}
"#;
        let code = crate::host::compile_hlsl(SHADER, "null descriptor check", "main", "cs_5_1")
            .expect("compile null descriptor test shader");
        // SAFETY: plain D3D12 root signature and compute PSO creation.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let root: ID3D12RootSignature = host_dev
                .device
                .CreateRootSignature(0, &code)
                .expect("root signature");
            let pso = host_dev
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("pso");
            (root, pso)
        };
        let (out_buf, out_data) = host_dev.shared_buffer(256).expect("readback buffer");
        // SAFETY: `out_data` points to 256 writable bytes before GPU use.
        unsafe { std::ptr::write_bytes(out_data, 0x55, 16) };
        let list = host_dev.new_list().expect("host list");
        // SAFETY: open list, live heap, root signature, PSO, and shared buffer.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootUnorderedAccessView(0, out_buf.GetGPUVirtualAddress());
            list.list.SetComputeRootDescriptorTable(1, host_heap.gpu_handle(0));
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host_dev.execute(&[&list]);
        // SAFETY: `host_dev.execute` waited on the fence; device query is safe.
        assert!(unsafe { host_dev.device.GetDeviceRemovedReason() }.is_ok());
        // SAFETY: `out_data` holds the four u32 values stored by the shader.
        let result = unsafe { std::slice::from_raw_parts(out_data.cast::<u32>(), 4) };
        assert_eq!(result, &[0, 0, 0, 0xA5A5_A5A5]);

        drop(list);
        drop(out_buf);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: allocation belongs to this test and the placed heap was released above.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[test]
    fn views_survive_copies() {
        let null = std::ptr::null();
        let mut heap = vec![0u64; 4 * 8]; // four 32-byte slots
        let at = |i: usize| heap.as_ptr() as u64 + 32 * i as u64;
        let (s0, s1, s2, s3) = (at(0), at(1), at(2), at(3));
        create_cbv(null, &[0x1000, 1, 256, 0], s0);
        assert_eq!(view(s0), Some(View::Constant(0x1_0000_1000, 256)));
        create_srv(null, null, std::ptr::null(), s1);
        assert_eq!(view(s1), Some(View::Shader(0, None)));
        // The same view twice is one entry.
        create_srv(null, null, std::ptr::null(), s2);
        // SAFETY: both slots are in `heap`.
        assert_eq!(unsafe { *(s1 as *const [u32; 3]) }, unsafe {
            *(s2 as *const [u32; 3])
        });
        // Two ranges of one into one range of two.
        let (dst, dst_n, src, src_n) = ([s2], [2u32], [s0, s1], [1u32, 1]);
        copy(
            null,
            1,
            dst.as_ptr(),
            dst_n.as_ptr(),
            2,
            src.as_ptr(),
            src_n.as_ptr(),
            0,
        );
        assert_eq!(view(s2), view(s0));
        assert_eq!(view(s3), view(s1));
        assert_eq!(view(at(0) + 8), None);
        heap[0] = 0;
    }

    /// Constant buffer views are named whole in their records: any address
    /// a program can have, any size below 16 KiB, multiples of 256 bytes
    /// up to 4 MiB; what does not fit says so.
    #[test]
    fn constant_views_fit_their_records() {
        let top = (1u64 << CONSTANT_ADDRESS_BITS) - 1;
        for address in [0u64, 0x100, 0x2602_0000, 0xd_6b60_0000, 0x7ffd_a34f_0000, top] {
            for size in [0u32, 1, 255, 256, 4000, (1 << 14) - 1, 1 << 14, 65536, (1 << 22) - 256] {
                let [i, generation] = constant_words(address, size).expect("fits");
                assert_eq!(generation >> KIND_SHIFT, CONSTANT);
                assert_eq!(view_at(i, generation), Some(View::Constant(address, size)), "{address:#x} {size}");
            }
        }
        assert_eq!(constant_words(top + 1, 256), None, "an address past 47 bits");
        assert_eq!(constant_words(0x1000, (1 << 14) + 1), None, "16 KiB or more, no multiple of 256");
        assert_eq!(constant_words(0x1000, 1 << 22), None, "4 MiB");
        // Different views never share their words.
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1000, 512));
        assert_ne!(constant_words(0x1000, 256), constant_words(0x1100, 256));
        assert_ne!(constant_words(0x1000, 1 << 14), constant_words(0x1000, 64));
    }

    /// The leak of run 65: a title that writes constant buffer views and
    /// views of placed memory at ever new addresses adds nothing to the
    /// table; one shape stands for all the placed views alike.
    #[test]
    fn views_at_new_addresses_add_no_entries() {
        if !inline() {
            return;
        }
        let null = std::ptr::null();
        let slots = [0u64; 4];
        let at = slots.as_ptr() as u64;
        // A resource description and a view no other test uses.
        let resource: [u32; 14] = std::array::from_fn(|k| 0x5ee0_0000 + k as u32);
        let mut desc: [u32; 16] = std::array::from_fn(|k| 0x7a70_0000 + k as u32);
        let mine = |v: &View| match v {
            View::Constant(address, _) => (0x6_0000_0000..0x6_1000_0000).contains(address),
            View::Placed(_, r, _) => *r == resource,
            _ => false,
        };
        let entries = || VIEWS.read().unwrap().list.iter().filter(|(v, _)| mine(v)).count();
        let shapes = || VIEWS.read().unwrap().shapes.iter().filter(|s| s.1 == resource).count();
        for n in 0..20_000u64 {
            let address = 0x6_0000_0000 + n * 0x100;
            create_cbv(null, &[address as u32, (address >> 32) as u32, 512, 0], at);
            assert_eq!(view(at), Some(View::Constant(address, 512)));
            let placed = 0xd_4940_0000 + n * 0x1_0000;
            (desc[10], desc[11]) = (placed as u32, (placed >> 32) as u32);
            create_placed_srv(null, &resource, &desc, at);
            assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        }
        assert_eq!(entries(), 0, "no table entries");
        assert_eq!(shapes(), 1, "one shape for 20,000 placed views");
        // The same shape, unordered: another shape.
        create_placed_uav(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(true, resource, desc)));
        assert_eq!(shapes(), 2);
        // Placed memory past 1 TiB (not title memory) is a table entry.
        (desc[10], desc[11]) = (0, 0x100);
        create_placed_srv(null, &resource, &desc, at);
        assert_eq!(view(at), Some(View::Placed(false, resource, desc)));
        assert_eq!(entries(), 1);
        // A record's words are the same for the same view (the host knows
        // a slot's view by them), and differ with the address.
        // SAFETY: both handles are slots of 32 bytes above.
        let words = |handle: u64| unsafe { *(handle as *const [u32; 3]) };
        let other = [0u64; 4];
        create_cbv(null, &[0x40, 6, 512, 0], at);
        create_cbv(null, &[0x40, 6, 512, 0], other.as_ptr() as u64);
        assert_eq!(words(at), words(other.as_ptr() as u64));
        create_cbv(null, &[0x140, 6, 512, 0], other.as_ptr() as u64);
        assert_ne!(words(at), words(other.as_ptr() as u64));
    }

    /// A released resource's views go stale; the same view of a new
    /// resource at the same address is a new record.
    #[test]
    fn views_die_with_their_resource() {
        let null = std::ptr::null();
        let slots = [0u64; 2 * 4];
        let (a, b) = (slots.as_ptr() as u64, slots.as_ptr() as u64 + 32);
        let resource = 0x7777_0000usize as This;
        create_srv(null, resource, std::ptr::null(), a);
        assert_eq!(view(a), Some(View::Shader(0x7777_0000, None)));
        forget(0x7777_0000);
        assert_eq!(view(a), None, "stale after release");
        create_srv(null, resource, std::ptr::null(), b);
        assert_eq!(view(b), Some(View::Shader(0x7777_0000, None)));
        // SAFETY: both slots are in `slots`.
        let (old, new) = unsafe { (*(a as *const [u32; 3]), *(b as *const [u32; 3])) };
        assert_ne!(old, new, "a new generation");
    }

    /// The title places its shader-visible heap in its own memory
    /// and checks that the heap starts there.
    #[test]
    fn placed_heaps_start_at_the_title_memory() {
        let mut memory = vec![0u8; 64 * 32];
        let address = memory.as_mut_ptr() as u64;
        let desc = HeapDesc {
            kind: 0,
            count: 64,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 64 * 32
                },
                &mut h
            ),
            S_OK
        );
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
        assert_eq!(slot::<extern "system" fn(This) -> u64>(h, 0x50)(h), address);
        // A size that does not match the count is not a placement.
        assert_eq!(create(desc, Placement { address, size: 7 }, &mut h), S_OK);
        assert_ne!(slot::<extern "system" fn(This) -> u64>(h, 0x48)(h), address);
    }

    #[cfg(windows)]
    #[test]
    fn direct_mirror_then_zeroing_title_memory_resets_slot_on_sync_heaps() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let Some(host_dev) = crate::host::host() else {
            return;
        };
        crate::host::verify_test_adapter(
            &host_dev,
            "direct_mirror_then_zeroing_title_memory_resets_slot_on_sync_heaps",
        );
        // SAFETY: private write-watched page released at the end of the test.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let address = memory as u64;

        let desc = HeapDesc {
            kind: 0,
            count: 8,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 8 * 32,
                },
                &mut h
            ),
            S_OK
        );
        let Some(host_heap) = heap(h).host() else {
            slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
            // SAFETY: owned allocation released after heap teardown.
            unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
            return;
        };

        let reg_base = 0x7fe4_0000_0000u64;
        let buf = crate::resource::test_address_resource(reg_base, 1, 256, 0);
        let buf_res = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut srv_desc = [0u32; 16];
        srv_desc[0] = 0; // DXGI_FORMAT_UNKNOWN
        srv_desc[1] = 1; // D3D12_SRV_DIMENSION_BUFFER
        srv_desc[4] = 4; // NumElements
        srv_desc[5] = 16; // StructureByteStride
        srv_desc[10] = (reg_base & 0xffff_ffff) as u32;
        srv_desc[11] = (reg_base >> 32) as u32;

        let mut tmp = [0u64; 4];
        let tmp_ptr = tmp.as_mut_ptr() as u64;
        create_placed_srv(std::ptr::null(), &buf_res, &srv_desc, tmp_ptr);

        let write_slot = |slot_idx: usize, src: *const u8| {
            // SAFETY: slots 0..8 lie inside the 4096-byte write-watched allocation.
            unsafe { std::ptr::copy_nonoverlapping(src, memory.cast::<u8>().add(slot_idx * 32), 32) };
        };

        // Case A: unseen slot (`copied[0] == 0`) populated via direct `mirror()`, then zeroed before `sync_heaps()`.
        write_slot(0, tmp_ptr as *const u8);
        assert!(host_heap.mirror(0, address, false).is_some());
        assert_eq!(host_heap.null_spec(0), host::NULL_SRV_BUFFER);
        assert!(host_heap.buffer_slots().contains(&0));

        write_slot(0, [0u8; 32].as_ptr());
        sync_heaps();
        assert!(!host_heap.made(0));
        assert_eq!(host_heap.null_spec(0), host::NULL_SRV_2D);
        assert!(!host_heap.buffer_slots().contains(&0));

        // Case B: previously zero-fingerprinted slot (`copied[1] == print(zeros)`) populated via direct `mirror()`, then zeroed.
        let one_rec = [1u8; 32];
        let zero_rec = [0u8; 32];
        assert!(host_heap.mirror_copied(1, address + 32, &one_rec));
        assert!(host_heap.mirror_copied(1, address + 32, &zero_rec));
        assert!(!host_heap.mirror_copied(1, address + 32, &zero_rec));

        write_slot(1, tmp_ptr as *const u8);
        assert!(host_heap.mirror(1, address + 32, false).is_some());
        assert_eq!(host_heap.null_spec(1), host::NULL_SRV_BUFFER);
        assert!(host_heap.buffer_slots().contains(&1));

        write_slot(1, zero_rec.as_ptr());
        assert!(
            host_heap.mirror_copied(1, address + 32, &zero_rec),
            "mirror_copied must not skip a slot dirtied by direct mirror() even if previously fingerprinted as zero"
        );
        assert!(!host_heap.made(1));
        assert_eq!(host_heap.null_spec(1), host::NULL_SRV_2D);
        assert!(!host_heap.buffer_slots().contains(&1));

        crate::resource::test_release_resource(buf);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: owned allocation released after heap teardown.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }

    #[cfg(windows)]
    #[test]
    fn translated_gfx10_structured_shader_reads_zero_and_drops_writes_on_null_slots() {
        use victory_shader::{FourCC, HwStage, RootType, emit::translate};
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        let Some(host_dev) = crate::host::host() else {
            return;
        };
        crate::host::verify_test_adapter(
            &host_dev,
            "translated_gfx10_structured_shader_reads_zero_and_drops_writes_on_null_slots",
        );

        // Build a native GFX10 wave32 compute shader reading a structured SRV (stride=16) at
        // descriptor table offset 0 dwords (slot 0) and writing `loaded.x + 1` to a structured
        // UAV (stride=24) at table offset 8 dwords (slot 1), then translate it through victory-shader.
        let container = {
            const XDAT_OFFSET: usize = 0x18;
            const KIND_NATIVE: u32 = 0x0d;
            const XBCH_VERSION: u32 = 3;
            const FSSM_VERSION: u32 = 0x101;
            const FSSM_HEADER: usize = 0x10;
            const GRAPHICS_SLOT_COUNT: u64 = 6;
            const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
            const RECORD_SIZE: u64 = 0x54;
            const STAGE_DATA: usize = 0x14c + 8 * (4 + 10 * 10 * 4);
            const CS_SLOT: usize = 0x60;
            const FLAG_WAVE32: u32 = 1 << 5;
            const CS_RSRC2: usize = 0x24;
            const CS_THREADS: usize = 0x28;

            let words: &[u32] = &[
                0xBE81_0380, // s_mov_b32 s1, 0
                0xF408_0200,
                0xFA00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0x0
                0xF408_0300,
                0xFA00_0020, // s_load_dwordx4 s[12:15], s[0:1], 0x20
                0x7E0E_0280, // v_mov_b32 v7, 0
                0xE034_1000,
                0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
                0x4A02_0281, // v_add_nc_u32 v1, 1, v1
                0xE070_1000,
                0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
                0xBF81_0000, // s_endpgm
            ];
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();

            let mut payload = GRAPHICS_SLOT_COUNT.to_le_bytes().to_vec();
            payload.resize(CS_SLOT + 8, 0);
            for slot_at in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, CS_SLOT] {
                payload[slot_at..slot_at + 8].copy_from_slice(&ABSENT.to_le_bytes());
            }
            let record = payload.len() as u64;
            payload[CS_SLOT..CS_SLOT + 8].copy_from_slice(&record.to_le_bytes());
            let code_at = record + RECORD_SIZE + STAGE_DATA as u64;
            payload.extend_from_slice(&code_at.to_le_bytes());
            payload.extend_from_slice(&(code.len() as u64).to_le_bytes());
            payload.extend_from_slice(&0u32.to_le_bytes());
            payload.extend_from_slice(&FLAG_WAVE32.to_le_bytes());
            payload.resize(record as usize + 0x50, 0);
            payload.extend_from_slice(&(28u32 | (31 << 20)).to_le_bytes());

            let stage_base = payload.len();
            payload.resize(stage_base + STAGE_DATA, 0);
            for mrt in 0..8usize {
                let at = stage_base + 0x14c + mrt * (4 + 10 * 10 * 4);
                payload[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            }
            payload[stage_base + CS_RSRC2..][..4].copy_from_slice(&2u32.to_le_bytes());
            for (k, v) in [1u32, 1, 1].into_iter().enumerate() {
                payload[stage_base + CS_THREADS + k * 4..][..4].copy_from_slice(&v.to_le_bytes());
            }
            payload.extend_from_slice(&code);

            let layout_at = payload.len() as u64;
            // RootParam::Table { offset=0, sgprs=1, base=0, user_data=0, slot=0 }
            for v in [3u32, 0, 1, 0] {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            payload.extend_from_slice(&[0u8, 0, 0, 0]);
            let used_at = payload.len() as u64;
            // SRV t0: structured stride=16 at offset 0 dwords
            payload.extend_from_slice(&[0u8, 3, 0, 0]);
            for v in [0u32, 0, 16] {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            payload.extend_from_slice(&[4u8, 0, 0, 0]);
            // UAV u0: structured stride=24 at offset 8 dwords
            payload.extend_from_slice(&[3u8, 3, 0, 0]);
            for v in [8u32, 0, 24] {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            payload.extend_from_slice(&[4u8, 0, 0, 0]);

            let r = record as usize;
            payload[r + 0x28..r + 0x30].copy_from_slice(&layout_at.to_le_bytes());
            payload[r + 0x30..r + 0x38].copy_from_slice(&used_at.to_le_bytes());
            payload[r + 0x38..r + 0x3c].copy_from_slice(&1u32.to_le_bytes());
            payload[r + 0x3c..r + 0x40].copy_from_slice(&2u32.to_le_bytes());

            let mut fssm = b"FSSM".to_vec();
            fssm.extend_from_slice(&FSSM_VERSION.to_le_bytes());
            fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            fssm.extend_from_slice(&payload);
            assert_eq!(fssm.len(), FSSM_HEADER + payload.len());

            let mut comp = vec![0u8; zlib_rs::compress_bound(fssm.len())];
            let (stream, rc) =
                zlib_rs::compress_slice(&mut comp, &fssm, zlib_rs::DeflateConfig::new(6));
            assert_eq!(rc, zlib_rs::ReturnCode::Ok);
            let mut xbch = b"XBCH".to_vec();
            xbch.extend_from_slice(&XBCH_VERSION.to_le_bytes());
            xbch.extend_from_slice(&(stream.len() as u64).to_le_bytes());
            xbch.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
            xbch.extend_from_slice(stream);

            let mut dxil_part = vec![0u8; XDAT_OFFSET];
            dxil_part.extend_from_slice(b"XDAT");
            dxil_part.extend_from_slice(&1u32.to_le_bytes());
            dxil_part.extend_from_slice(&0x24u32.to_le_bytes());
            let off = (dxil_part.len() + 12) as u32;
            for v in [KIND_NATIVE, off, xbch.len() as u32] {
                dxil_part.extend_from_slice(&v.to_le_bytes());
            }
            dxil_part.extend_from_slice(&xbch);
            let table = 32usize + 4;
            let total = table + 8 + dxil_part.len();
            let mut dxbc = Vec::with_capacity(total);
            dxbc.extend_from_slice(b"DXBC");
            dxbc.extend_from_slice(&[0u8; 16]);
            dxbc.extend_from_slice(&1u16.to_le_bytes());
            dxbc.extend_from_slice(&0u16.to_le_bytes());
            dxbc.extend_from_slice(&(total as u32).to_le_bytes());
            dxbc.extend_from_slice(&1u32.to_le_bytes());
            dxbc.extend_from_slice(&(table as u32).to_le_bytes());
            dxbc.extend_from_slice(&FourCC::DXIL.0);
            dxbc.extend_from_slice(&(dxil_part.len() as u32).to_le_bytes());
            dxbc.extend_from_slice(&dxil_part);
            dxbc
        };

        let host_shader =
            translate(&container).expect("translate GFX10 structured compute shader");
        assert_eq!(host_shader.stage, HwStage::Cs);

        // SAFETY: plain D3D12 root signature + compute PSO for the translated DXIL.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            let mut params = vec![D3D12_ROOT_PARAMETER1 {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: victory_shader::emit::USER_DATA_SPACE,
                        Num32BitValues: host_shader.user_data_dwords().max(1),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            }];
            let mut views: Vec<(u8, u8)> = host_shader
                .root_cbvs
                .iter()
                .map(|&r| (r, 0))
                .chain(host_shader.root_srvs.iter().map(|&r| (r, 1)))
                .chain(host_shader.root_uavs.iter().map(|&r| (r, 2)))
                .collect();
            views.sort_unstable();
            views.dedup();
            for (slot_idx, kind) in views {
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: match kind {
                        1 => D3D12_ROOT_PARAMETER_TYPE_SRV,
                        2 => D3D12_ROOT_PARAMETER_TYPE_UAV,
                        _ => D3D12_ROOT_PARAMETER_TYPE_CBV,
                    },
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: u32::from(slot_idx),
                            RegisterSpace: victory_shader::emit::ROOT_CBV_SPACE,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                });
            }
            let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
                Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
                Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                    Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                        NumParameters: params.len() as u32,
                        pParameters: params.as_ptr(),
                        NumStaticSamplers: 0,
                        pStaticSamplers: std::ptr::null(),
                        Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                            | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                    },
                },
            };
            let mut blob: Option<ID3DBlob> = None;
            let mut err: Option<ID3DBlob> = None;
            D3D12SerializeVersionedRootSignature(&rs_desc, &mut blob, Some(&mut err))
                .expect("serialize translated root signature");
            let blob = blob.expect("root signature blob");
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature =
                host_dev.device.CreateRootSignature(0, bytes).expect("root signature");
            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: host_shader.dxil.as_ptr().cast(),
                    BytecodeLength: host_shader.dxil.len(),
                },
                ..Default::default()
            };
            let pso = host_dev
                .device
                .CreateComputePipelineState(&pso_desc)
                .expect("translated compute PSO");
            (root, pso)
        };

        // Allocate placed heap + sync deferred structured SRV (slot 0) and structured UAV (slot 3).
        // SAFETY: private write-watched page released at the end of the test.
        let memory = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                crate::watch::PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!memory.is_null());
        let address = memory as u64;

        let desc = HeapDesc {
            kind: 0,
            count: 8,
            flags: 1,
            nodes: 1,
        };
        let mut h = std::ptr::null();
        assert_eq!(
            create(
                desc,
                Placement {
                    address,
                    size: 8 * 32,
                },
                &mut h
            ),
            S_OK
        );
        let host_heap = heap(h).host().expect("placed heap host");

        let buf_res = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut struct_srv = [0u32; 16];
        (struct_srv[0], struct_srv[1], struct_srv[4], struct_srv[5], struct_srv[10], struct_srv[11]) =
            (0, 1, 4, 16, 0x0000_0000, 0x100);
        let mut struct_uav = [0u32; 16];
        (struct_uav[0], struct_uav[1], struct_uav[4], struct_uav[5], struct_uav[10], struct_uav[11]) =
            (0, 1, 4, 24, 0x0001_0000, 0x100);
        let mut tmp = [0u64; 4];
        let tmp_ptr = tmp.as_mut_ptr() as u64;
        let write_slot = |slot_idx: usize, src: *const u8| {
            // SAFETY: slots 0..8 lie inside the 4096-byte write-watched allocation.
            unsafe { std::ptr::copy_nonoverlapping(src, memory.cast::<u8>().add(slot_idx * 32), 32) };
        };

        // Slot 0 = deferred structured SRV (NULL_SRV_BUFFER), Slot 3 = deferred structured UAV (NULL_UAV_BUFFER).
        create_placed_srv(std::ptr::null(), &buf_res, &struct_srv, tmp_ptr);
        write_slot(0, tmp_ptr as *const u8);
        create_placed_uav(std::ptr::null(), &buf_res, &struct_uav, tmp_ptr);
        write_slot(3, tmp_ptr as *const u8);
        sync_heaps();
        assert_eq!(host_heap.null_spec(0), host::NULL_SRV_BUFFER);
        assert_eq!(host_heap.null_spec(3), host::NULL_UAV_BUFFER);

        let make_buf = |heap_type: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let hp = D3D12_HEAP_PROPERTIES {
                Type: heap_type,
                ..Default::default()
            };
            let bd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 256,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: standard committed buffer creation.
            unsafe {
                host_dev
                    .device
                    .CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, state, None, &mut res)
                    .expect("committed buffer");
            }
            res.expect("buffer resource")
        };

        let init_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let in_buf = make_buf(
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let out_buf = make_buf(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let rb_buf = make_buf(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );

        // Initialize `out_buf` to sentinel `0xDEAD_BEEF`, and `in_buf` to `0x1111_0000`.
        // SAFETY: CPU upload buffers mapped only for initialization before GPU submission.
        unsafe {
            let mut p = std::ptr::null_mut();
            init_buf.Map(0, None, Some(&mut p)).expect("map init");
            p.cast::<[u32; 4]>().write([0xDEAD_BEEF, 0xCAFE_BABE, 0, 0]);
            init_buf.Unmap(0, None);
            in_buf.Map(0, None, Some(&mut p)).expect("map in");
            p.cast::<[u32; 4]>().write([0x1111_0000, 0, 0, 0]);
            in_buf.Unmap(0, None);

            // Slot 1 = live Raw UAV on `out_buf`; Slot 2 = live Raw SRV on `in_buf`.
            let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 4,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            host_dev
                .device
                .CreateUnorderedAccessView(Some(&out_buf), None::<&ID3D12Resource>, Some(&uav_desc), host_heap.cpu(1));
            let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: 4,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            host_dev
                .device
                .CreateShaderResourceView(Some(&in_buf), Some(&srv_desc), host_heap.cpu(2));
        }

        let user_data_for = |table_base_bytes: u32| -> Vec<u32> {
            let mut values = vec![0u32; host_shader.user_data_dwords().max(1) as usize];
            for u in &host_shader.user_data {
                if u.root == RootType::Table && u.slot == 0 {
                    values[u.index as usize] = table_base_bytes;
                }
            }
            values
        };
        let ud0 = user_data_for(0); // slot 0 (NULL_SRV_BUFFER), slot 1 (out_buf)
        let ud1 = user_data_for(2 * 32); // slot 2 (in_buf), slot 3 (NULL_UAV_BUFFER)

        let list = host_dev.new_list().expect("host list");
        // SAFETY: valid D3D12 resources, translated root signature, PSO, and barriers.
        unsafe {
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&out_buf),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            let to_copy = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&out_buf),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            list.list.CopyResource(&out_buf, &init_buf);
            list.list.ResourceBarrier(&[to_uav]);
            list.list.SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);

            // Dispatch 1: reads NULL_SRV_BUFFER (returns 0), adds 1, writes 1 into `out_buf`.
            list.list.SetComputeRoot32BitConstants(0, ud0.len() as u32, ud0.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);

            // Dispatch 2: reads live `in_buf` (0x1111_0000), drops write onto NULL_UAV_BUFFER cleanly.
            list.list.SetComputeRoot32BitConstants(0, ud1.len() as u32, ud1.as_ptr().cast(), 0);
            list.list.Dispatch(1, 1, 1);

            list.list.ResourceBarrier(&[to_copy]);
            list.list.CopyResource(&rb_buf, &out_buf);
        }
        list.close();
        host_dev.execute(&[&list]);

        // SAFETY: GPU work completed in `execute()`, readback is readable.
        let result = unsafe {
            let mut p = std::ptr::null_mut();
            rb_buf.Map(0, None, Some(&mut p)).expect("map readback");
            let vals = p.cast::<[u32; 4]>().read();
            rb_buf.Unmap(0, None);
            assert!(host_dev.device.GetDeviceRemovedReason().is_ok());
            vals
        };
        assert_eq!(result[0], 1, "expected 0 (from NULL_SRV_BUFFER) + 1 = 1, got {result:#x?}");
        assert_eq!(result[1], 0xCAFE_BABE);

        drop(rb_buf);
        drop(out_buf);
        drop(in_buf);
        drop(init_buf);
        drop(pso);
        drop(root);
        slot::<extern "system" fn(This) -> u32>(h, 0x10)(h);
        // SAFETY: allocation belongs to this test and the placed heap was released above.
        unsafe { VirtualFree(memory, 0, MEM_RELEASE) };
    }
}
