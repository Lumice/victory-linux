//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, view_at};
use crate::host::host;

/// The record each slot of a heap was last made from, with 512 striped locks so
/// concurrent `mirror` calls (from recording threads or `VICTORY_SYNC_HEAPS_MT`)
/// do not serialize on one heap-wide mutex (fxceless `6c17ce98`).
///
/// Invariant: while a slot's striped lock is held and its descriptor is being
/// created, its atomic key is cleared to `0` and published (`Release`) only
/// after `make`/`null_for` and `keep` finish, so lock-free `Acquire` readers
/// never observe a key before the host descriptor is ready.
struct Made {
    keys: Box<[std::sync::atomic::AtomicU64]>,
    /// Packed [`crate::partial_minlod::MipClamp`] last applied to each slot (`0` = none).
    clamps: Box<[std::sync::atomic::AtomicU32]>,
    locks: [Mutex<()>; Self::LOCKS],
}

impl Made {
    const LOCKS: usize = 512;

    fn new(count: usize) -> Self {
        Made {
            keys: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            clamps: (0..count).map(|_| std::sync::atomic::AtomicU32::new(0)).collect(),
            locks: [const { Mutex::new(()) }; Self::LOCKS],
        }
    }

    /// The striped lock for slot `index`. Neighbouring slots map to distinct locks.
    fn lock(&self, index: u32) -> std::sync::MutexGuard<'_, ()> {
        self.locks[index as usize % Self::LOCKS]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn get(&self, index: u32) -> Option<u64> {
        Some(
            self.keys
                .get(index as usize)?
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    /// Updates slot `index`'s published record key (caller holds `self.lock(index)`).
    fn set(&self, index: u32, key: u64) {
        if let Some(k) = self.keys.get(index as usize) {
            k.store(key, std::sync::atomic::Ordering::Release);
        }
    }

    fn get_clamp(&self, index: u32) -> u32 {
        self.clamps
            .get(index as usize)
            .map_or(0, |c| c.load(std::sync::atomic::Ordering::Acquire))
    }

    /// Updates slot `index`'s published mip clamp (caller holds `self.lock(index)`).
    fn set_clamp(&self, index: u32, clamp: u32) {
        if let Some(c) = self.clamps.get(index as usize) {
            c.store(clamp, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Striped retention table for the host resource each slot views (512 shards,
/// matching [`Made::LOCKS`]), avoiding a single heap-wide `kept` mutex and
/// retiring replaced resources outside the lock.
struct KeptSlots {
    shards: [Mutex<Vec<Option<ID3D12Resource>>>; Self::SHARDS],
}

impl KeptSlots {
    const SHARDS: usize = 512;

    fn new(total: usize) -> Self {
        KeptSlots {
            shards: std::array::from_fn(|s| {
                let len = if total > s {
                    (total - s - 1) / Self::SHARDS + 1
                } else {
                    0
                };
                Mutex::new(vec![None; len])
            }),
        }
    }

    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        use windows::core::Interface;
        let idx = index as usize;
        let old = {
            let mut shard = self.shards[idx % Self::SHARDS]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let Some(slot) = shard.get_mut(idx / Self::SHARDS) else {
                return;
            };
            if slot.as_ref().map(Interface::as_raw) == resource.as_ref().map(Interface::as_raw) {
                return;
            }
            std::mem::replace(slot, resource)
        };
        // Retire outside the shard lock: a running submission may still read the old resource.
        if let Some(old) = old {
            crate::host::retire(old);
        }
    }

    fn has(&self, index: u32) -> bool {
        let idx = index as usize;
        self.shards[idx % Self::SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(idx / Self::SHARDS)
            .is_some_and(Option::is_some)
    }

    #[cfg(feature = "diagnostics")]
    fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let idx = index as usize;
        let shard = self.shards[idx % Self::SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let shown = shard.get(idx / Self::SHARDS)?.as_ref()?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }
}

/// Sharded table of slots whose last placement attempt failed under
/// `VICTORY_KEEP_SHOWN > 0` (`VICTORY_PLACE_RETRY_FRAMES`), avoiding per-frame
/// neutral stand-in rewrites until VRAM headroom changes or `N` frames elapse.
struct FailedPlaceSlots {
    count: std::sync::atomic::AtomicU32,
    shards: [Mutex<std::collections::HashMap<u32, crate::descriptor_fence::FailedPlacement>>; Self::SHARDS],
}

impl FailedPlaceSlots {
    const SHARDS: usize = 512;

    fn new() -> Self {
        FailedPlaceSlots {
            count: std::sync::atomic::AtomicU32::new(0),
            shards: std::array::from_fn(|_| Mutex::new(std::collections::HashMap::new())),
        }
    }

    fn has_any(&self) -> bool {
        self.count.load(std::sync::atomic::Ordering::Acquire) > 0
    }

    fn get(&self, index: u32) -> Option<crate::descriptor_fence::FailedPlacement> {
        if !self.has_any() {
            return None;
        }
        self.shards[index as usize % Self::SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&index)
            .copied()
    }

    fn set(&self, index: u32, entry: crate::descriptor_fence::FailedPlacement) {
        let mut shard = self.shards[index as usize % Self::SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if shard.insert(index, entry).is_none() {
            self.count.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
    }

    fn clear(&self, index: u32) {
        if !self.has_any() {
            return;
        }
        let mut shard = self.shards[index as usize % Self::SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if shard.remove(&index).is_some() {
            self.count.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

pub(crate) struct HostHeap {
    /// Unique monotonic identifier for this host heap (avoids raw-pointer ABA
    /// in deferred descriptor queues).
    id: u64,
    /// Cleared in `Heap::drop` before title heap memory is freed so deferred
    /// descriptor workers skip slots of a dying heap.
    alive: std::sync::atomic::AtomicBool,
    /// Weak self-handle for scheduling fence-deferred slot operations without
    /// extending heap lifetime.
    self_weak: std::sync::Weak<HostHeap>,
    /// Title descriptor heap base address and stride (`0` in standalone tests),
    /// used to schedule fenced residency clamp updates for live slots.
    title_start: u64,
    title_step: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count`: [`DYNAMIC`] in view heaps, none in
    /// sampler heaps. (Upstream falls back to 2^16 on a capped host heap;
    /// ours keeps 2^18 there: 2^16 and 2^17 both ran out in this title.)
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from,
    /// with lock-free reads and striped locks per slot.
    made: Made,
    /// A fingerprint of the record each slot held when the pass over
    /// records copied in as bytes last looked at it
    /// ([`HostHeap::mirror_copied`]; 0: never looked at). Made on first use.
    copied: Mutex<Vec<u64>>,
    /// Raw record bytes last seen by the multithreaded cached heap sync
    /// (`VICTORY_SYNC_HEAPS_MT`, [`HostHeap::copied_begin`]). Empty when unset.
    copied_bytes: Mutex<Vec<u8>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: KeptSlots,
    /// Placement-failure retry throttle per title slot (`VICTORY_PLACE_RETRY_FRAMES`).
    failed_place: FailedPlaceSlots,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a table needs, the search is not made. Once the world
    /// had taken them all, every later table of the frame searched every
    /// slot before it was refused.
    free: std::sync::atomic::AtomicU32,
    /// The shortest table that found no run of free slots since slots were
    /// last given back (changed under `next`'s lock; `u32::MAX`: none).
    /// Until something is given back the free runs only shrink, so a table
    /// of that length or longer is refused without the search. Enough
    /// slots were free, but in pieces, and every such table walked the
    /// whole ring before it was refused: 0.33 ms each with 131,072 slots,
    /// 1.0 s of the recording threads in a frame that refused 3,143 (run
    /// 45), under the lock all of them need.
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`victory_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Mutex<std::collections::HashSet<u32>>,
    /// Title slots holding a view of a texture the title may fill itself (a
    /// placed texture, a texture object), with the frame from which they
    /// are due: such a texture is uploaded when a draw reads it through a
    /// table; one a shader picks by a computed index is brought up to date
    /// from here ([`HostHeap::texture_slots_due`]).
    textures: Mutex<TextureQueue>,
    /// Per title slot, the frame (plus one; 0: never) in which a draw last
    /// read it through a table, or made a table it lies in (with
    /// [`TABLED_READ`] set if the draw read it). The draw that
    /// reads such a slot brings its texture up to date itself and the slot
    /// then leaves `textures`; a write of a slot that was a table's within
    /// the last [`TABLED_FRAMES`] frames is due only [`TABLED_GRACE`]
    /// frames later, by when its draw has read it. A title that builds a
    /// table per draw writes thousands of texture views a frame into slots
    /// only tables read (the title: some 2,500 a frame in its
    /// opening cutscene, a few hundred textures over and over), and every
    /// one of them stood in the queue of textures picked by index, ahead
    /// of or behind the ones shaders do pick by index.
    tabled: Vec<std::sync::atomic::AtomicU32>,
    /// The title memory each placed texture view of this heap describes,
    /// by slot and by address ([`Spans`]): which slots a newer view of
    /// other memory there makes stale, and which to look at again when the
    /// runtime maps, unmaps or writes memory ([`remapped`]).
    placed: std::sync::Arc<Mutex<Spans>>,
}

/// The spans of every view heap made ([`HostHeap::placed`]), for the
/// texture code, which has no heap at hand ([`next_start`],
/// [`first_viewed`]).
static PLACED_SPANS: Mutex<Vec<std::sync::Weak<Mutex<Spans>>>> = Mutex::new(Vec::new());

/// Where the next texture placed inside `[start, end)` starts, past the
/// first bytes of the one at `start` ([`HEAD`]): what is there of the
/// texture at `start` ends there, whatever its full size. `None`: no view
/// in a slot shaders pick by index describes memory in that range.
pub(crate) fn next_start(start: u64, end: u64) -> Option<u64> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).next_start(start, end))
        .min()
}

/// The lowest level that a view of the placed texture at `start` shows,
/// over the slots shaders pick by index that hold one now. The title
/// views a texture from the first level it holds. `None`: no such slot.
pub(crate) fn first_viewed(start: u64) -> Option<u32> {
    let heaps = PLACED_SPANS.lock().unwrap_or_else(|e| e.into_inner());
    heaps
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter_map(|spans| spans.lock().unwrap_or_else(|e| e.into_inner()).first_viewed(start))
        .min()
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose first level with memory changed since a texture pass last took
/// them ([`HostHeap::texture_views_remade`]).
static RESHOWN: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// The first level with memory of the placed texture at `start` changed:
/// its slots are made again at the next texture pass.
pub(crate) fn levels_changed(start: u64) {
    RESHOWN.lock().unwrap_or_else(|e| e.into_inner()).push(start);
}

/// Levels on demand (`crate::tiles`): where the placed textures start
/// whose last upload left a held level without tiles (the card had no
/// room, or no heap could be had), and when (`crate::host::moment`). A
/// texture pass makes their slots due again once the card has room
/// ([`HostHeap::texture_slots_waiting`]).
static WAITING: Mutex<std::collections::BTreeMap<u64, u64>> = Mutex::new(std::collections::BTreeMap::new());

/// The last upload of the placed texture at `start` left a held level
/// without tiles. A texture picked by index is uploaded once and then
/// only when its memory is found changed, and its staging buffer goes
/// with the upload: without this the level stayed empty (the texture
/// blurred, or black if no level had tiles) for as long as the title left
/// its memory alone, where a texture refused for want of room is tried
/// again.
pub(crate) fn levels_waiting(start: u64) {
    WAITING.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::host::moment());
}

/// Title memory by the placed texture views that describe it: per span of
/// memory (its start, its end at full size) the title slots holding a
/// view of a texture that takes exactly that span. A console title need
/// not clear a descriptor when it streams a texture out, so a newer view
/// that cannot be there together with an older one is all that says the
/// older one is stale ([`Rule`] says when that is). Views of one span with
/// different descriptions (the formats of one family, say) are one
/// texture's.
///
/// Spans may overlap: a texture's smallest levels lie at the start of its
/// memory, and a title that holds only those puts the next texture where
/// the larger ones would be (the title: three 512x256 textures
/// of 0x2c000 bytes each whose starts are 0x2000 and 0x4000 apart, all
/// three read by the same frame's draws, run 188). What is there of a
/// texture ends where the next one starts.
/// No host heap is needed, so it is tested without one.
#[derive(Default)]
pub(crate) struct Spans {
    /// When a newer view makes an older one stale.
    rule: Rule,
    by_start: std::collections::BTreeMap<u64, (u64, std::collections::BTreeSet<u32>)>,
    by_slot: std::collections::HashMap<u32, u64>,
    /// The level each slot's view starts at ([`Spans::shows`]).
    first: std::collections::HashMap<u32, u32>,
    /// The bytes a placed texture takes, by resource description: worked
    /// out once for each (a title writes the views of a few thousand
    /// descriptions, thousands of times a frame).
    sizes: std::collections::HashMap<[u32; 14], Option<u64>>,
}

/// When a view the title writes makes an older view of other memory stale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Rule {
    /// When it starts where the older one starts: at the same address
    /// with another length, or within the older one's first [`HEAD`]
    /// bytes (or the older within its own). No two textures share the
    /// block of their smallest levels. A view that only reaches into the
    /// address range of an older texture's larger levels says nothing.
    #[default]
    Start,
    /// Whenever their spans at full size overlap (the rule until run
    /// 188, where it made null the slots of textures packed as above:
    /// each view written took its neighbours out of the queue and off the
    /// card, for good). `VICTORY_STALE_TEXTURES=overlap`.
    Overlap,
    /// Never; a view that would be stale under [`Rule::Overlap`] is left
    /// out of the spans instead. `VICTORY_STALE_TEXTURES=0`, as before.
    Never,
}

/// The first bytes of a placed texture that are its own under
/// [`Rule::Start`]: the 4 KiB block its smallest levels share. (Of 129
/// pairs of overlapping neighbours in the listings of runs 188 and 189,
/// none starts closer than 0x2000 to the one before it.)
const HEAD: u64 = 4096;

impl Spans {
    /// The bytes of title memory a placed texture with the resource
    /// description `desc` takes (`crate::resource::placed_bytes`).
    fn bytes(&mut self, desc: &[u32; 14]) -> Option<u64> {
        if let Some(&known) = self.sizes.get(desc) {
            return known;
        }
        let bytes = crate::resource::placed_bytes(desc);
        self.sizes.insert(*desc, bytes);
        bytes
    }

    /// The starts of the spans that overlap `[start, end)`, each taken to
    /// end where the next one starts: the last span that starts before
    /// `start`, if it reaches past it at full size, and every span that
    /// starts inside.
    fn overlapping(&self, start: u64, end: u64) -> Vec<u64> {
        let before = self
            .by_start
            .range(..start)
            .next_back()
            .filter(|(_, span)| span.0 > start)
            .map(|(at, _)| *at);
        before.into_iter().chain(self.by_start.range(start..end).map(|(at, _)| *at)).collect()
    }

    /// Slot `index` holds a view of a texture in `[start, end)`. `newer`:
    /// the title wrote it now, so the slots whose views cannot be there
    /// with it ([`Rule`]) are stale: they are returned, and forgotten.
    /// Otherwise (a draw made the slot from what it held), and under
    /// [`Rule::Never`], a view that clashes with other spans is left out.
    fn note(&mut self, index: u32, start: u64, end: u64, newer: bool) -> Vec<u32> {
        let same = |span: Option<&(u64, std::collections::BTreeSet<u32>)>| span.is_some_and(|s| s.0 == end);
        if self.by_slot.get(&index) == Some(&start) && same(self.by_start.get(&start)) {
            return Vec::new();
        }
        self.forget(index);
        if end <= start {
            return Vec::new();
        }
        let rule = self.rule;
        // The spans the view cannot be there with.
        let clashing: Vec<u64> = match rule {
            Rule::Start => self
                .by_start
                .range(start.saturating_sub(HEAD - 1)..start.saturating_add(HEAD))
                .map(|(at, _)| *at)
                .collect(),
            Rule::Overlap | Rule::Never => self.overlapping(start, end),
        };
        let mut stale = Vec::new();
        for at in clashing {
            if at == start && same(self.by_start.get(&at)) {
                continue;
            }
            if !newer || rule == Rule::Never {
                return stale;
            }
            if let Some((old_end, slots)) = self.by_start.remove(&at) {
                // The first of them are said with both spans, to tell a
                // replacement from a neighbour in one launch's log.
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48 {
                    tracing::info!(
                        slot = index,
                        start = format_args!("{start:#x}"),
                        end = format_args!("{end:#x}"),
                        stale_start = format_args!("{at:#x}"),
                        stale_end = format_args!("{old_end:#x}"),
                        stale_slots = slots.len(),
                        rule = ?rule,
                        "a placed texture view makes older views of other memory stale"
                    );
                }
                for slot in slots {
                    self.by_slot.remove(&slot);
                    stale.push(slot);
                }
            }
        }
        self.by_start.entry(start).or_insert_with(|| (end, Default::default())).1.insert(index);
        self.by_slot.insert(index, start);
        stale
    }

    /// The view in slot `index` starts at level `first` of its texture.
    fn shows(&mut self, index: u32, first: u32) {
        self.first.insert(index, first);
    }

    /// The lowest level a view of the texture at `start` starts at.
    fn first_viewed(&self, start: u64) -> Option<u32> {
        self.by_start.get(&start)?.1.iter().filter_map(|slot| self.first.get(slot)).min().copied()
    }

    /// The first span that starts inside `[start, end)` past the first
    /// [`HEAD`] bytes of it.
    fn next_start(&self, start: u64, end: u64) -> Option<u64> {
        self.by_start.range(start.saturating_add(HEAD)..end).next().map(|(at, _)| *at)
    }

    /// The slots that hold a view of the texture at `start`.
    fn slots_at(&self, start: u64) -> Vec<u32> {
        self.by_start.get(&start).map(|span| span.1.iter().copied().collect()).unwrap_or_default()
    }

    /// Slot `index` holds no placed texture view any more.
    fn forget(&mut self, index: u32) {
        self.first.remove(&index);
        let Some(start) = self.by_slot.remove(&index) else {
            return;
        };
        if let Some(span) = self.by_start.get_mut(&start) {
            span.1.remove(&index);
            if span.1.is_empty() {
                self.by_start.remove(&start);
            }
        }
    }

    /// The slots whose texture's memory overlaps `[start, end)`.
    fn slots_in(&self, start: u64, end: u64) -> Vec<u32> {
        self.overlapping(start, end)
            .iter()
            .filter_map(|at| self.by_start.get(at))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }

    /// The slots of the textures that hold bytes of `[start, end)`, for a
    /// write there: as [`Spans::slots_in`], but when a texture starts at
    /// `start` itself the one before it is left out (it ends where that
    /// one starts, and a request that fills a texture begins at its first
    /// byte: `slots_in` would name its neighbour with every such write).
    fn slots_holding(&self, start: u64, end: u64) -> Vec<u32> {
        if end <= start {
            return Vec::new();
        }
        let before = if self.by_start.contains_key(&start) {
            None
        } else {
            self.by_start.range(..start).next_back().filter(|(_, span)| span.0 > start).map(|(_, span)| span)
        };
        before
            .into_iter()
            .chain(self.by_start.range(start..end).map(|(_, span)| span))
            .flat_map(|span| span.1.iter().copied())
            .collect()
    }
}

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The most ranges kept between texture passes.
const MOST_TEXTURE_CHANGES: usize = 1 << 15;
/// Leave room for a burst of new ranges after compacting under the queue lock.
const TEXTURE_CHANGE_HEADROOM: usize = MOST_TEXTURE_CHANGES / 8;

/// Keeps a pending texture change. Returns the number of gaps included to
/// stay within the limit after merging overlaps.
fn keep_texture_change(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) -> usize {
    if start >= end {
        return 0;
    }
    if let Some(last) = ranges.last_mut()
        && start <= last.1
        && last.0 <= end
    {
        *last = (last.0.min(start), last.1.max(end));
        return 0;
    }
    let mut gaps = 0;
    if ranges.len() == MOST_TEXTURE_CHANGES {
        coalesce_texture_changes(ranges);
        let len = ranges.len();
        gaps = len.saturating_sub(MOST_TEXTURE_CHANGES - TEXTURE_CHANGE_HEADROOM);
        if gaps != 0 {
            // Join enough disjoint pairs to leave headroom. The next pass
            // may check a texture in a gap, but every change is retained.
            for i in 0..gaps {
                ranges[i] = (ranges[2 * i].0, ranges[2 * i + 1].1);
            }
            ranges.copy_within(2 * gaps.., gaps);
            ranges.truncate(len - gaps);
        }
    }
    ranges.push((start, end));
    gaps
}

/// Sort and replace each run of touching or overlapping ranges with its
/// union. Texture lookups then visit each changed area together.
fn coalesce_texture_changes(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 0..ranges.len() {
        let (start, end) = ranges[i];
        if kept != 0 && start <= ranges[kept - 1].1 {
            ranges[kept - 1].1 = ranges[kept - 1].1.max(end);
        } else {
            ranges[kept] = (start, end);
            kept += 1;
        }
    }
    ranges.truncate(kept);
}

fn take_texture_changes(pending: &Mutex<Vec<(u64, u64)>>) -> Vec<(u64, u64)> {
    let mut ranges = std::mem::take(&mut *pending.lock().unwrap_or_else(|e| e.into_inner()));
    coalesce_texture_changes(&mut ranges);
    ranges
}

/// Since the start: notification ranges; gaps included at capacity;
/// slots of placed textures that held bytes of those ranges when a pass
/// took them; and slots whose texture was already uploaded before the
/// write. The last group is made due when `VICTORY_PAGE_WRITES` asks.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    let gaps = keep_texture_change(&mut ranges, start, end);
    if gaps != 0 {
        PAGE_WRITES[1].fetch_add(gaps as u64, Relaxed);
    }
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
static REMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// gaps included at capacity; slots made due by the ranges; and made
/// slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `VICTORY_STALE_TEXTURES=0`: never, as before;
/// `VICTORY_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(|| match std::env::var("VICTORY_STALE_TEXTURES").as_deref() {
        Ok("0") => Rule::Never,
        Ok("overlap") => Rule::Overlap,
        _ => Rule::Start,
    })
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = REMAPPED.lock().unwrap_or_else(|e| e.into_inner());
    STALE[1].fetch_add(1, Relaxed);
    let gaps = keep_texture_change(&mut ranges, start, end);
    if gaps != 0 {
        STALE[2].fetch_add(gaps as u64, Relaxed);
    }
}

/// Frames for which a slot a draw read through a table counts as a table's
/// slot ([`HostHeap::tabled`]).
const TABLED_FRAMES: u64 = 240;

/// Frames a write of a table's slot waits in the queue for the draw that
/// reads it, before the slot is taken for one shaders pick by index.
/// Frames as `crate::frame::current` counts them: in its opening cutscene
/// The title begins two or three of them per frame it presents
/// (435 begun in the 353 s of run 52's, for some 140 presented).
const TABLED_GRACE: u64 = 8;

/// In [`HostHeap::tabled`]: a draw read the slot in that frame.
const TABLED_READ: u32 = 1 << 31;

/// Since the start: writes of texture views into slots that count as a
/// table's (due later), and slots that left the queue because a draw read
/// them through a table.
pub(crate) static TABLED_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether slots draws read through tables leave the queue of textures
/// picked by index; `VICTORY_TABLED_TEXTURES=1` keeps them in it as
/// before.
fn tabled_out() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TABLED_TEXTURES").is_none_or(|v| v != "1"))
}

/// What the queue of textures picked by index knows of a title slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Waiting {
    /// The frame from which the slot is due.
    due: u64,
    /// The frame it was written in.
    written: u64,
    /// Which write of the queue put it here: the pass hands it back with
    /// what it did, so a slot written again meanwhile stays as written.
    write: u64,
    /// Looks in a row that found nothing to upload (its memory not mapped,
    /// or no more of it than at the last upload).
    looks: u8,
    /// Bytes of its memory that were mapped when it was last uploaded
    /// without all of it there; 0: not uploaded yet.
    mapped: u64,
    /// For a slot uploaded whole and looked at again
    /// ([`TextureQueue::recheck`]): where its memory is (address, bytes),
    /// the fingerprint it had at the upload, how many looks found it
    /// unchanged, and the frame of the upload. A fingerprint of 0: none.
    checked: (u64, u64, u64, u8, u64),
    /// Content fingerprint taken at the last partial upload (0 = none), and
    /// how many same-mapped content-change reuploads have occurred since
    /// `mapped` last grew (`VICTORY_TEXTURE_PARTIAL_RETRY > 0`).
    part_print: u64,
    part_reuploads: u8,
    /// Hash of which 64 KiB blocks were mapped at the last partial upload
    /// (`texture_retry::ResidencySig::set`; 0: compared by `mapped` alone).
    part_set: u64,
    /// `!whole` texture-object uploads in a row since the slot was written
    /// (`texture_retry::object_partial_retry_backoff`).
    obj_tries: u8,
}

/// What a pass did at a slot it uploaded without all of its memory there
/// ([`HostHeap::texture_slot_done_printed`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartUpload {
    /// Looked at again from this frame.
    pub(crate) due: u64,
    /// Bytes mapped at this upload (0 for a texture object: recorded as 1).
    pub(crate) mapped: u64,
    /// Which blocks were mapped (`texture_retry::ResidencySig::set`; 0: none taken).
    pub(crate) set: u64,
    /// Content fingerprint of the mapped part (0: none).
    pub(crate) print: u64,
    /// A same-mapped content-change reupload (bounded per residency).
    pub(crate) same_mapped: bool,
    /// A `!whole` texture object (not a placed texture): counts a try.
    pub(crate) object: bool,
}

/// What the queue knows of a partly-uploaded slot ([`HostHeap::texture_slot_part`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartState {
    pub(crate) looks: u8,
    pub(crate) mapped: u64,
    pub(crate) set: u64,
    pub(crate) print: u64,
    pub(crate) reuploads: u8,
    pub(crate) obj_tries: u8,
}

thread_local! {
    /// This thread is inside [`HostHeap::publish`].
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The queue of title slots whose texture view waits to be brought up to
/// date for shaders that pick textures by index: which are due, and in
/// which order (no host heap needed, so it is tested without one).
#[derive(Default)]
pub(crate) struct TextureQueue {
    slots: std::collections::BTreeMap<u32, Waiting>,
    writes: u64,
    /// Slots held back because the card had no room for the host copy
    /// they need ([`TextureQueue::hold`]), each with the write it was
    /// held as.
    held: std::collections::BTreeMap<u32, u64>,
}

impl TextureQueue {
    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.slots.contains_key(&index) {
            return;
        }
        self.writes += 1;
        let write = self.writes;
        self.slots.insert(
            index,
            Waiting {
                due,
                written: frame,
                write,
                looks: 0,
                mapped: 0,
                checked: (0, 0, 0, 0, 0),
                part_print: 0,
                part_reuploads: 0,
                part_set: 0,
                obj_tries: 0,
            },
        );
    }

    fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        let mut again: Vec<(u64, u32, u64)> = Vec::new();
        let mut fresh: Vec<(u64, u32, u64)> = Vec::new();
        for (&index, w) in self.slots.iter().filter(|(_, w)| w.due <= frame) {
            let class = if w.looks > 0 || w.mapped > 0 { &mut again } else { &mut fresh };
            class.push((w.written, index, w.write));
        }
        // By the number of the write, counted over the run.
        let newest_first = |a: &(u64, u32, u64), b: &(u64, u32, u64)| b.2.cmp(&a.2);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);
        let mut order: Vec<(u32, u64)> = again.iter().map(|&(_, index, write)| (index, write)).collect();
        let (mut new, mut old) = (0, fresh.len());
        while new < old && order.len() < max {
            order.push((fresh[new].1, fresh[new].2));
            new += 1;
            if new < old && order.len() < max {
                old -= 1;
                order.push((fresh[old].1, fresh[old].2));
            }
        }
        order.truncate(max);
        order
    }

    /// The entry of `index` if it is still the write the pass was handed.
    fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        self.slots.get_mut(&index).filter(|w| w.write == write)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    fn done(&mut self, index: u32, write: u64) {
        if self.same(index, write).is_some() {
            self.slots.remove(&index);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// Nothing to upload at slot `index` now: looked at again at `due`,
    /// advancing `looks` by one (`VICTORY_TEXTURE_PARTIAL_RETRY > 0`).
    fn later_at(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = due;
            w.looks = w.looks.saturating_add(1);
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    #[cfg_attr(not(test), allow(dead_code))]
    fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        self.partly_printed(index, write, PartUpload { due, mapped, ..PartUpload::default() });
    }

    /// Like [`Self::partly`], also recording the residency signature
    /// (`part_set`), a content fingerprint (`part_print`), the bounded
    /// same-mapped reupload counter and the texture-object try counter.
    fn partly_printed(&mut self, index: u32, write: u64, up: PartUpload) {
        if let Some(w) = self.same(index, write) {
            let new_mapped = up.mapped.max(1);
            if up.same_mapped {
                w.part_reuploads = w.part_reuploads.saturating_add(1);
            } else if new_mapped > w.mapped || (up.set != 0 && up.set != w.part_set) {
                w.part_reuploads = 0;
            }
            w.obj_tries = if up.object { w.obj_tries.saturating_add(1) } else { 0 };
            (w.due, w.looks, w.mapped, w.part_print, w.part_set) =
                (up.due, 0, new_mapped, up.print, up.set);
        }
    }

    /// What the queue knows of partial slot `index`.
    fn part(&self, index: u32) -> PartState {
        self.slots.get(&index).map_or_else(PartState::default, |w| PartState {
            looks: w.looks,
            mapped: w.mapped,
            set: w.part_set,
            print: w.part_print,
            reuploads: w.part_reuploads,
            obj_tries: w.obj_tries,
        })
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    fn recheck(&mut self, index: u32, write: u64, due: u64, at: (u64, u64), print: u64, looks: u8, uploaded: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.mapped, w.part_print, w.part_reuploads, w.part_set, w.obj_tries) =
                (due, 1, 0, 0, 0, 0, 0);
            w.checked = (at.0, at.1, print, looks, uploaded);
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    fn checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.slots.get(&index).map(|w| w.checked).filter(|c| c.2 != 0)
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    fn changed(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let write = self.writes;
        let due = self.slots.get(&index).map_or(due, |w| w.due.min(due));
        self.slots.insert(
            index,
            Waiting {
                due,
                written: frame,
                write,
                looks: 0,
                mapped: 0,
                checked: (0, 0, 0, 0, 0),
                part_print: 0,
                part_reuploads: 0,
                part_set: 0,
                obj_tries: 0,
            },
        );
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    #[cfg_attr(not(test), allow(dead_code))]
    fn mapped(&self, index: u32) -> u64 {
        self.slots.get(&index).map_or(0, |w| w.mapped)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    fn census(&self, frame: u64) -> [u64; 5] {
        let mut c = [self.slots.len() as u64, 0, 0, 0, 0];
        for w in self.slots.values() {
            if w.mapped > 0 {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
            }
        }
        c
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus [`DYNAMIC`] fits with room to spare, and
/// the last slot is the null slot every view index at or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps hold {views} views; view indices are clamped to the null slot at the end from the first shader on"
        );
        victory_shader::emit::set_view_heap_limit(views - 1);
    });
}

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out in the world ("no free dynamic descriptor slots", run 11;
/// upstream PR #336 takes 2^18). On a host heap capped at 1,000,000 views
/// (NVIDIA) these come out of the title's slots, whose highest seen is
/// about 720,000: 2^17 left 868,000 of them, and ran out in the opening
/// cutscene (a frame asks for up to 16,000 tables while the frame before
/// still holds its own; a draw refused its table read slots never made
/// for it, and the card stopped within frames). 2^18 leaves 737,000; a
/// table past them is made afresh in these slots like any other.
pub(crate) const DYNAMIC: u32 = 1 << 18;

/// Parses `VICTORY_DYNAMIC_SLOTS`: unset, empty, `0`, or invalid -> `None`
/// (keep the default [`DYNAMIC`] pool unchanged).
fn parse_dynamic_slots(val: Option<&str>) -> Option<u32> {
    val.and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| n > 0)
}

/// Release-visible dynamic descriptor slot headroom across non-sampler view
/// heaps: `[used_now, peak_used, cap, refused]`.
static DYN_SLOT_HEADROOM: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Returns `(used, peak_used, cap, refused)` dynamic descriptor slot headroom
/// for release diagnostics.
pub(crate) fn dynamic_slot_headroom() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        DYN_SLOT_HEADROOM[0].load(Relaxed),
        DYN_SLOT_HEADROOM[1].load(Relaxed),
        DYN_SLOT_HEADROOM[2].load(Relaxed),
        DYN_SLOT_HEADROOM[3].load(Relaxed),
    )
}

/// Requested dynamic descriptor slot count from `VICTORY_DYNAMIC_SLOTS`
/// (opt-in; `None` when unset).
fn dynamic_slots_asked() -> Option<u32> {
    static ASKED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| parse_dynamic_slots(std::env::var("VICTORY_DYNAMIC_SLOTS").ok().as_deref()))
}

/// Dynamic descriptor slot count for a view heap of `count` title slots whose
/// clamped null slot is `null` (0: no probed cap). Unset (`asked == None`)
/// keeps [`DYNAMIC`] unchanged. On a capped host heap (`null < PORTABLE_VIEWS`,
/// e.g. NVIDIA's 1,000,000 view cap where `null == 999_999`), `asked` may take
/// up to half the heap (`null / 2`) out of the title's in-place mirrored range
/// (victory-nvidia `a9632bc8`), keeping `mirrored + dynamic + 1 == size`. On an
/// uncapped heap (`null >= PORTABLE_VIEWS`), `asked` uses room past `count`.
fn dynamic_slots_for(count: u32, null: u32, asked: Option<u32>) -> u32 {
    let Some(asked) = asked else {
        return DYNAMIC;
    };
    if null == 0 {
        return asked.max(DYNAMIC);
    }
    if null < PORTABLE_VIEWS {
        let cap = (null / 2).max(DYNAMIC).min(null);
        return asked.clamp(DYNAMIC.min(cap), cap);
    }
    null.saturating_sub(count).min(asked).max(DYNAMIC)
}

/// Find the first contiguous run in next-fit order. A run that starts
/// before the cursor can finish after it, up to `n - 1` slots beyond.
fn find_dynamic_run(taken: &[bool], cursor: usize, n: usize) -> Option<usize> {
    let prefix_end = if cursor == 0 {
        0
    } else {
        (cursor + n - 1).min(taken.len())
    };
    for (base, slots) in [(cursor, &taken[cursor..]), (0, &taken[..prefix_end])] {
        let mut run = 0;
        for (offset, &used) in slots.iter().enumerate() {
            run = if used { 0 } else { run + 1 };
            if run == n {
                return Some(base + offset + 1 - n);
            }
        }
    }
    None
}

static NEXT_HEAP_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Weak handle to a [`HostHeap`] paired with an optional [`HeldHeap`] pin so
/// `heap_worker` batches keep their title heap alive until their upload fence
/// completes while mirror/unmake ops never leak dead heaps.
struct DeferredHeapRef {
    weak: std::sync::Weak<HostHeap>,
    _held: Option<std::sync::Arc<crate::heap_worker::HeldHeap>>,
}

/// Global fence-ordered queue for deferred descriptor publishes and unmakes
/// (`VICTORY_SHOW_NEW_LATER=1`).
static DEFERRED_SLOTS: std::sync::LazyLock<
    Mutex<crate::descriptor_fence::DeferredQueue<DeferredHeapRef>>,
> = std::sync::LazyLock::new(Default::default);

/// Title-slot publication recorded onto a command list (`draw.rs`) and
/// scheduled behind that list's direct-queue GPU fence upon submission.
pub(crate) struct ListPublish {
    heap_id: u64,
    heap: std::sync::Weak<HostHeap>,
    index: u32,
    handle: u64,
    key: u64,
}

/// Schedules deferred title-slot publications recorded into a submitted
/// command list behind `ready_fence`.
pub(crate) fn schedule_list_publishes(publishes: Vec<ListPublish>, ready_fence: u64) {
    use crate::descriptor_fence::{PublishSource, SHOW_LATER, ScheduleOutcome};
    use std::sync::atomic::Ordering::Relaxed;
    if publishes.is_empty() {
        return;
    }
    let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let mut queued = 0u64;
    let mut superseded = 0u64;
    let mut cancelled_unmake = 0u64;
    for p in publishes {
        let outcome = q.schedule_publish(
            p.heap_id,
            DeferredHeapRef {
                weak: p.heap,
                _held: None,
            },
            p.index,
            p.handle,
            p.key,
            ready_fence,
            PublishSource::DrawList,
        );
        match outcome {
            ScheduleOutcome::Queued => queued += 1,
            ScheduleOutcome::SupersededPublish => {
                queued += 1;
                superseded += 1;
            }
            ScheduleOutcome::CancelledUnmake => {
                queued += 1;
                cancelled_unmake += 1;
            }
            _ => {}
        }
    }
    SHOW_LATER[1].fetch_add(queued, Relaxed);
    if superseded > 0 {
        SHOW_LATER[4].fetch_add(superseded, Relaxed);
    }
    if cancelled_unmake > 0 {
        SHOW_LATER[7].fetch_add(cancelled_unmake, Relaxed);
    }
}

/// Live non-sampler view heaps, for scheduling fence-gated residency mip-clamp
/// view updates from submission time (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`).
static VIEW_HEAPS: Mutex<Vec<std::sync::Weak<HostHeap>>> = Mutex::new(Vec::new());

/// Commits the residency clamps backed by the upload copies of the submission
/// just signalled at `ready_fence` ([`crate::texture::take_copied_clamps`])
/// and schedules fenced `PublishSource::Residency` slot updates in
/// `DEFERRED_SLOTS` for every live placed slot viewing an affected texture.
pub(crate) fn commit_partial_clamps(ready_fence: u64) {
    use crate::descriptor_fence::{PublishSource, SHOW_LATER, ScheduleOutcome};
    use crate::partial_minlod::{ClampUpdate, STATS};
    use std::sync::atomic::Ordering::Relaxed;

    let pending = crate::texture::take_copied_clamps();
    if pending.is_empty() {
        return;
    }

    // Collapse multiple refreshes of the same HostTexture within one batch,
    // keeping its final residency clamp.
    let mut collapsed: Vec<(
        std::sync::Arc<crate::resource::HostTexture>,
        u64,
        crate::partial_minlod::MipClamp,
    )> = Vec::with_capacity(pending.len());
    let mut by_ptr: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::with_capacity(pending.len());
    for (copy, start, clamp) in pending {
        let ptr = std::sync::Arc::as_ptr(&copy) as usize;
        if let Some(&idx) = by_ptr.get(&ptr) {
            collapsed[idx].1 = start;
            collapsed[idx].2 = clamp;
        } else {
            by_ptr.insert(ptr, collapsed.len());
            collapsed.push((copy, start, clamp));
        }
    }

    let completed = crate::host::fence_completed();
    let mut changed_starts: Vec<u64> = Vec::new();
    for (copy, start, clamp) in collapsed {
        match copy.update_partial_clamp(clamp, ready_fence, completed) {
            ClampUpdate::Unchanged => continue,
            ClampUpdate::Narrowed => {
                STATS[3].fetch_add(1, Relaxed);
            }
            ClampUpdate::Widened => {
                STATS[4].fetch_add(1, Relaxed);
                crate::partial_minlod::log_widened_sample(start, clamp, ready_fence);
            }
        }
        changed_starts.push(start);
    }
    if changed_starts.is_empty() {
        return;
    }
    changed_starts.sort_unstable();
    changed_starts.dedup();

    let heaps: Vec<std::sync::Arc<HostHeap>> = {
        let mut all = VIEW_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::with_capacity(all.len());
        all.retain(|w| {
            if let Some(h) = w.upgrade()
                && h.is_alive()
            {
                live.push(h);
                return true;
            }
            false
        });
        live
    };

    let mut queued = 0u64;
    let mut superseded = 0u64;
    let mut cancelled_unmake = 0u64;
    let mut skipped_busy = 0u64;
    for heap in heaps {
        if heap.title_step == 0 {
            continue;
        }
        let mut slots: Vec<u32> = {
            let placed = heap.placed.lock().unwrap_or_else(|e| e.into_inner());
            changed_starts
                .iter()
                .flat_map(|&start| placed.slots_at(start))
                .collect()
        };
        if slots.is_empty() {
            continue;
        }
        slots.sort_unstable();
        slots.dedup();
        let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        for slot in slots {
            let Some(key) = heap.made.get(slot).filter(|&k| k != 0) else {
                continue;
            };
            let Some(handle) = heap.title_handle(slot) else {
                continue;
            };
            // A pending publish of another key or a pending unmake already
            // remakes (with the current clamp) or retires the slot: never
            // supersede or cancel it with a republish of the old key.
            if !q.publish_would_coalesce_or_queue(heap.id, slot, key) {
                skipped_busy += 1;
                continue;
            }
            let outcome = q.schedule_publish(
                heap.id,
                DeferredHeapRef {
                    weak: heap.self_weak.clone(),
                    _held: None,
                },
                slot,
                handle,
                key,
                ready_fence,
                PublishSource::Residency,
            );
            match outcome {
                ScheduleOutcome::Queued => queued += 1,
                ScheduleOutcome::SupersededPublish => {
                    queued += 1;
                    superseded += 1;
                }
                ScheduleOutcome::CancelledUnmake => {
                    queued += 1;
                    cancelled_unmake += 1;
                }
                _ => {}
            }
        }
    }
    if queued > 0 {
        SHOW_LATER[8].fetch_add(queued, Relaxed);
        STATS[5].fetch_add(queued, Relaxed);
    }
    if skipped_busy > 0 {
        STATS[9].fetch_add(skipped_busy, Relaxed);
    }
    if superseded > 0 {
        SHOW_LATER[4].fetch_add(superseded, Relaxed);
    }
    if cancelled_unmake > 0 {
        SHOW_LATER[7].fetch_add(cancelled_unmake, Relaxed);
    }
}

/// Drains and applies all deferred descriptor publishes and unmakes whose
/// GPU direct-queue fence has reached `completed_fence`.
pub(crate) fn drain_deferred_slots(completed_fence: u64) {
    use crate::descriptor_fence::{PendingSlotKind, PublishSource, SHOW_LATER};
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::descriptor_fence::show_new_later() && !crate::partial_minlod::enabled() {
        return;
    }
    let ready = {
        let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        if completed_fence < q.min_fence() {
            return;
        }
        q.drain_ready(completed_fence)
    };
    if ready.is_empty() {
        return;
    }
    let mut published = 0u64;
    let mut pub_skipped = 0u64;
    let mut unmade = 0u64;
    let mut unmake_skipped = 0u64;
    for op in ready {
        let Some(host) = op.heap.weak.upgrade().filter(|h| h.is_alive()) else {
            match op.kind {
                PendingSlotKind::Publish { source, .. } => {
                    pub_skipped += 1;
                    if source == PublishSource::HeapWorker {
                        crate::heap_worker::STATS[4].fetch_add(1, Relaxed);
                    }
                }
                PendingSlotKind::Unmake { .. } => unmake_skipped += 1,
            }
            continue;
        };
        match op.kind {
            PendingSlotKind::Publish {
                handle,
                key,
                source,
            } => {
                let shown = host.publish_deferred(op.index, handle, key);
                if shown {
                    published += 1;
                } else {
                    pub_skipped += 1;
                }
                if source == PublishSource::HeapWorker {
                    crate::heap_worker::STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
                }
            }
            PendingSlotKind::Unmake {
                expected_key,
                check_unmapped,
            } => {
                if host.unmake_deferred(op.index, expected_key, check_unmapped) {
                    unmade += 1;
                } else {
                    unmake_skipped += 1;
                }
            }
        }
    }
    if published > 0 {
        SHOW_LATER[3].fetch_add(published, Relaxed);
    }
    if pub_skipped > 0 {
        SHOW_LATER[4].fetch_add(pub_skipped, Relaxed);
    }
    if unmade > 0 {
        SHOW_LATER[6].fetch_add(unmade, Relaxed);
    }
    if unmake_skipped > 0 {
        SHOW_LATER[7].fetch_add(unmake_skipped, Relaxed);
    }
}

/// Cancels all pending deferred descriptor operations for `heap_id`.
fn cancel_heap(heap_id: u64) {
    let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let _ = q.cancel_heap(heap_id);
}

impl HostHeap {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn new(sampler: bool, count: u32) -> Option<std::sync::Arc<Self>> {
        Self::new_for_title(sampler, count, 0, 0)
    }

    pub(crate) fn new_for_title(
        sampler: bool,
        count: u32,
        title_start: u64,
        title_step: u64,
    ) -> Option<std::sync::Arc<Self>> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            victory_shader::emit::view_heap_limit()
        };
        let asked = if sampler { None } else { dynamic_slots_asked() };
        let extra = if sampler {
            0
        } else {
            dynamic_slots_for(count, null, asked)
        };
        let (heap, count, size) = if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            let fitted = if count + extra <= null {
                count
            } else {
                // shortcut: descriptors past the host's limit are left out; a title that reaches
                // them needs remapping. They read the null slot instead.
                tracing::warn!(count, "host view heap capped at {size}; views past it read a null slot");
                null - extra
            };
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "no host view heap");
                    return None;
                }
            }
        };
        if let Some(asked) = asked {
            tracing::info!(
                asked,
                dynamic = extra,
                mirrored = count,
                total = size,
                "dynamic descriptor slots configured (VICTORY_DYNAMIC_SLOTS): {extra} dynamic, {count} mirrored title slots, {size} total"
            );
        }
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        if !sampler {
            DYN_SLOT_HEADROOM[2].fetch_max(u64::from(extra), std::sync::atomic::Ordering::Relaxed);
        }
        let id = NEXT_HEAP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let h = std::sync::Arc::new_cyclic(|self_weak| HostHeap {
            id,
            alive: std::sync::atomic::AtomicBool::new(true),
            self_weak: self_weak.clone(),
            title_start,
            title_step,
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: Made::new(count as usize),
            copied: Mutex::new(Vec::new()),
            copied_bytes: Mutex::new(Vec::new()),
            kept: KeptSlots::new((count + extra) as usize),
            failed_place: FailedPlaceSlots::new(),
            next: Mutex::new((0, vec![false; extra as usize])),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            buffers: Mutex::default(),
            changed: Mutex::default(),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
        });
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap made null");
        if !sampler && title_step > 0 {
            let mut all = VIEW_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
            all.retain(|w| w.strong_count() > 0);
            all.push(std::sync::Arc::downgrade(&h));
        }
        Some(h)
    }

    fn title_handle(&self, index: u32) -> Option<u64> {
        (self.title_step > 0 && index < self.count)
            .then(|| self.title_start + u64::from(index) * self.title_step)
    }

    /// Marks this heap dead during `Heap::drop` and removes any pending
    /// deferred slot operations targeting it.
    pub(crate) fn mark_dead(&self) {
        self.alive.store(false, std::sync::atomic::Ordering::Release);
        cancel_heap(self.id);
    }

    fn is_alive(&self) -> bool {
        self.alive.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Schedules a `heap_worker` slot publication behind `upload_fence`.
    pub(crate) fn schedule_heap_worker_publish(
        &self,
        index: u32,
        handle: u64,
        key: u64,
        upload_fence: u64,
        held: std::sync::Arc<crate::heap_worker::HeldHeap>,
    ) {
        use crate::descriptor_fence::{PublishSource, SHOW_LATER, ScheduleOutcome};
        use std::sync::atomic::Ordering::Relaxed;
        if index >= self.count {
            return;
        }
        let outcome = {
            let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            q.schedule_publish(
                self.id,
                DeferredHeapRef {
                    weak: self.self_weak.clone(),
                    _held: Some(held),
                },
                index,
                handle,
                key,
                upload_fence,
                PublishSource::HeapWorker,
            )
        };
        match outcome {
            ScheduleOutcome::Queued => {
                SHOW_LATER[0].fetch_add(1, Relaxed);
            }
            ScheduleOutcome::SupersededPublish => {
                SHOW_LATER[0].fetch_add(1, Relaxed);
                SHOW_LATER[4].fetch_add(1, Relaxed);
            }
            ScheduleOutcome::CancelledUnmake => {
                SHOW_LATER[0].fetch_add(1, Relaxed);
                SHOW_LATER[7].fetch_add(1, Relaxed);
            }
            _ => {}
        }
    }

    /// Records a title-slot publication onto `list` (`VICTORY_SHOW_NEW_LATER=1`)
    /// so it becomes visible in the live shader-visible heap only after `list`'s
    /// submission fence has completed on the GPU.
    pub(crate) fn schedule_list_publish(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
    ) {
        if index >= self.count {
            return;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG || key == 0 {
            return;
        }
        if self.texture_slot_made_from(index, handle) {
            let made_clamp = self.made.get_clamp(index);
            let needs_clamp_recheck = !self.sampler
                && crate::partial_minlod::enabled()
                && (made_clamp != 0 || crate::partial_minlod::any_active())
                && view_at(i, generation)
                    .is_some_and(|v| desired_view_clamp(&v).pack() != made_clamp);
            if !needs_clamp_recheck {
                return;
            }
        }
        let keep_level = crate::descriptor_fence::keep_shown();
        let retry_frames = if !self.sampler && keep_level > 0 {
            crate::descriptor_fence::place_retry_frames()
        } else {
            0
        };
        if retry_frames > 0
            && self.failed_place.has_any()
            && let Some(failed) = self.failed_place.get(index)
            && !crate::descriptor_fence::should_retry_placement(
                failed,
                key,
                crate::frame::current(),
                crate::descriptor_fence::room_epoch(),
                crate::resource::room_lately(),
                retry_frames,
            )
        {
            crate::descriptor_fence::PLACEMENT_RETRY_STATS[0]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        if keep_level > 0
            && !self.sampler
            && self.made.get(index) == Some(0)
            && let Some(view) = view_at(i, generation)
            && is_texture_view(&view)
        {
            let _held = self.made.lock(index);
            if self.made.get(index) == Some(0) && !self.kept.has(index) {
                let kept = neutral_for(&view, self.cpu(index));
                self.keep(index, kept);
            }
        }
        list.defer_publish(ListPublish {
            heap_id: self.id,
            heap: self.self_weak.clone(),
            index,
            handle,
            key,
        });
    }

    fn schedule_deferred_unmake(
        &self,
        index: u32,
        expected_key: u64,
        check_unmapped: bool,
        ready_fence: u64,
    ) {
        use crate::descriptor_fence::{SHOW_LATER, ScheduleOutcome};
        use std::sync::atomic::Ordering::Relaxed;
        let outcome = {
            let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            q.schedule_unmake(
                self.id,
                DeferredHeapRef {
                    weak: self.self_weak.clone(),
                    _held: None,
                },
                index,
                expected_key,
                check_unmapped,
                ready_fence,
            )
        };
        match outcome {
            ScheduleOutcome::Queued => {
                SHOW_LATER[5].fetch_add(1, Relaxed);
            }
            ScheduleOutcome::CancelledPublish => {
                SHOW_LATER[5].fetch_add(1, Relaxed);
                SHOW_LATER[4].fetch_add(1, Relaxed);
            }
            ScheduleOutcome::IgnoredStaleUnmake => {
                SHOW_LATER[7].fetch_add(1, Relaxed);
            }
            _ => {}
        }
    }

    /// Reads the current `(View, key)` of title slot `index` for synchronous
    /// decoration-bake source verification (`VICTORY_BAKE_SOURCES=1`) without
    /// mutating the live descriptor heap.
    pub(crate) fn prepare_bake_slot(&self, index: u32, handle: u64) -> Option<(View, u64)> {
        if index >= self.count {
            return None;
        }
        let mut raw = [0u8; 12];
        if !crate::host::read_into(handle as *const u8, &mut raw) {
            return None;
        }
        let tag = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let i = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let generation = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG || key == 0 {
            return None;
        }
        let view = view_at(i, generation)?;
        Some((view, key))
    }

    /// Exposes the real host descriptor for slot `index` after its synchronous
    /// bake upload (and prior GPU settlement) has finished on the GPU,
    /// cancelling any stale pending deferred operation for `(self.id, index)`.
    pub(crate) fn publish_uploaded_slot(&self, index: u32, handle: u64, key: u64) -> bool {
        if index >= self.count || key == 0 {
            return false;
        }
        let mut raw = [0u8; 12];
        if !crate::host::read_into(handle as *const u8, &mut raw) {
            return false;
        }
        let tag = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let i = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let generation = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return false;
        }
        if crate::descriptor_fence::show_new_later() || crate::partial_minlod::enabled() {
            let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let _ = q.cancel_slot(self.id, index);
        }
        PUBLISHING.set(true);
        let shown = self
            .mirror_inner(index, handle, true, true, Some([tag, i, generation]))
            .is_some();
        PUBLISHING.set(false);
        shown
    }

    /// Applies a fence-deferred publication after verifying the title slot
    /// still holds `key` (reading through the kernel so concurrent heap drop
    /// cannot fault).
    fn publish_deferred(&self, index: u32, handle: u64, key: u64) -> bool {
        let mut raw = [0u8; 12];
        if !crate::host::read_into(handle as *const u8, &mut raw) {
            return false;
        }
        let tag = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let i = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let generation = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return false;
        }
        PUBLISHING.set(true);
        let shown = self
            .mirror_inner(index, handle, true, false, Some([tag, i, generation]))
            .is_some();
        PUBLISHING.set(false);
        shown
    }

    /// Applies a fence-deferred unmake if slot `index` still holds
    /// `expected_key` (and, for `texture_slot_gone`, its placed memory is
    /// still unmapped).
    fn unmake_deferred(&self, index: u32, expected_key: u64, check_unmapped: bool) -> bool {
        let _made = self.made.lock(index);
        if self.made.get(index) != Some(expected_key) {
            return false;
        }
        if check_unmapped
            && let Some(View::Placed(false, resource, desc)) =
                view_at(expected_key as u32, (expected_key >> 32) as u32)
            && resource[0] != 1
        {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let len = crate::resource::placed_bytes(&resource).unwrap_or(1);
            if crate::texture::mapped_bytes(address as *const u8, len as usize) > 0 {
                return false;
            }
        }
        self.unmake(index);
        if check_unmapped {
            STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        true
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        let found = enough
            .then(|| find_dynamic_run(taken, *next as usize, n))
            .flatten();
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "no free dynamic descriptor slots: a table is not made"));
            DYN_SLOT_HEADROOM[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        let used = DYN_SLOT_HEADROOM[0].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed) + n as u64;
        DYN_SLOT_HEADROOM[1].fetch_max(used, std::sync::atomic::Ordering::Relaxed);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.count + first as u32)
    }

    /// Number of dynamic descriptor slots reserved past [`Self::count`].
    pub(crate) fn dynamic_count(&self) -> u32 {
        self.dynamic
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Up to `max` title slots whose texture view is due at `frame`, each
    /// with its write number, in the order to serve them
    /// ([`TextureQueue::due`]), and the queue's counts
    /// ([`TextureQueue::census`]).
    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> (Vec<(u32, u64)>, [u64; 5]) {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        (if max == 0 { Vec::new() } else { textures.due(frame, max) }, textures.census(frame))
    }

    /// Every title slot of the queue that is due at `frame`, and whether
    /// it was uploaded before (in part, or whole and waiting for another
    /// look): for the card accounting line
    /// (`crate::resource::card_accounting`).
    pub(crate) fn texture_slots_all_due(&self, frame: u64) -> Vec<(u32, bool)> {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures
            .slots
            .iter()
            .filter(|(_, w)| w.due <= frame)
            .map(|(&index, w)| (index, w.mapped > 0 || w.checked.2 != 0))
            .collect()
    }

    /// The texture view of title slot `index` (as handed out with `write`)
    /// was brought up to date: due again from frame `again` (uploaded with
    /// that many bytes of its memory there, not all), or not until the
    /// slot is written again.
    pub(crate) fn texture_slot_done(&self, index: u32, write: u64, again: Option<(u64, u64)>) {
        self.texture_slot_done_printed(
            index,
            write,
            again.map(|(due, mapped)| PartUpload { due, mapped, ..PartUpload::default() }),
        );
    }

    /// Like [`Self::texture_slot_done`], carrying what the partial upload
    /// saw ([`PartUpload`]).
    pub(crate) fn texture_slot_done_printed(&self, index: u32, write: u64, again: Option<PartUpload>) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match again {
            Some(up) => textures.partly_printed(index, write, up),
            None => textures.done(index, write),
        }
    }

    /// Title slot `index` was uploaded whole: see [`TextureQueue::recheck`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_slot_recheck(
        &self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.recheck(index, write, due, at, print, looks, uploaded);
    }

    /// See [`TextureQueue::checked`].
    pub(crate) fn texture_slot_checked(&self, index: u32) -> Option<(u64, u64, u64, u8, u64)> {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).checked(index)
    }

    /// Nothing to upload at title slot `index` now (its memory is not
    /// mapped, or no more of it than before): looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, most: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later(index, write, frame, most);
    }

    /// Nothing to upload at title slot `index` now: looked at again at `due`
    /// (`VICTORY_TEXTURE_PARTIAL_RETRY > 0`).
    pub(crate) fn texture_slot_later_at(&self, index: u32, write: u64, due: u64) {
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        textures.later_at(index, write, due);
    }

    /// What the queue knows of partial slot `index` ([`PartState`]).
    pub(crate) fn texture_slot_part(&self, index: u32) -> PartState {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).part(index)
    }

    /// See [`TextureQueue::hold`]. When `VICTORY_KEEP_SHOWN > 0` and the slot
    /// holds no live resource yet, installs a 1x1 neutral stand-in so a texture
    /// held back for lack of VRAM headroom never reads as null (solid black).
    pub(crate) fn texture_slot_held(
        &self,
        index: u32,
        write: u64,
        due: u64,
        view: Option<&View>,
    ) {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).hold(index, write, due);
        if let Some(view) = view
            && crate::descriptor_fence::keep_shown() > 0
            && !self.sampler
            && index < self.count
            && is_texture_view(view)
            && self.made.get(index) == Some(0)
        {
            let _held = self.made.lock(index);
            if self.made.get(index) == Some(0) && !self.kept.has(index) {
                let standin = neutral_for(view, self.cpu(index));
                self.keep(index, standin);
                crate::vram_sweep::STANDIN_STATS[1]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// See [`TextureQueue::room`].
    pub(crate) fn texture_slots_room(&self, frame: u64) -> usize {
        self.textures.lock().unwrap_or_else(|e| e.into_inner()).room(frame)
    }

    /// Takes the ranges of title memory the runtime mapped, unmapped or
    /// wrote since the last call ([`remapped`]) and makes the slots whose
    /// placed texture lies there due from the next frame (by when a write
    /// under way has landed): memory that arrived is uploaded, memory that
    /// went makes the slot null ([`HostHeap::texture_slot_gone`]), and a
    /// texture streamed into the place of another of the same description
    /// is uploaded although no descriptor says so. Slots tables read are
    /// left to their draws. Returns how many slots it made due.
    /// shortcut: the ranges are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    pub(crate) fn texture_slots_remapped(&self, frame: u64) -> usize {
        self.texture_slots_page_written(frame);
        self.slots_remapped_under(&take_texture_changes(&REMAPPED), frame)
    }

    fn slots_remapped_under(&self, ranges: &[(u64, u64)], frame: u64) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        if ranges.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_in(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        STALE[3].fetch_add(slots.len() as u64, Relaxed);
        slots.len()
    }

    /// Takes the ranges of title memory written behind the guards' back
    /// since the last call ([`page_written`]) and finds the slots whose
    /// placed texture holds bytes of them ([`Spans::slots_holding`]). A
    /// slot whose texture was uploaded before the write shows the bytes
    /// from before: with `VICTORY_PAGE_WRITES` (`crate::watch::page_writes`,
    /// bit 2) it is due again [`PAGE_WRITE_AFTER`] frames on, as memory
    /// mapped under it would make it ([`HostHeap::texture_slots_remapped`]);
    /// its host copy exists, so the upload needs no room on the card. A
    /// slot still waiting for its first upload is left as it is: that
    /// upload takes the bytes that are there by then. Slots tables read
    /// are left to their draws. Counted either way; returns how many slots
    /// it made due.
    fn texture_slots_page_written(&self, frame: u64) -> usize {
        let ranges = take_texture_changes(&PAGE_WRITTEN);
        if ranges.is_empty() {
            return 0;
        }
        self.slots_written_under(&ranges, frame, crate::watch::page_writes() & 2 != 0)[2]
    }

    /// [`HostHeap::texture_slots_page_written`] for `ranges` (start, end):
    /// the slots that held bytes of them, those of them uploaded before,
    /// and those made due (the latter, if `due`).
    fn slots_written_under(&self, ranges: &[(u64, u64)], frame: u64, due: bool) -> [usize; 3] {
        use std::sync::atomic::Ordering::Relaxed;
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            ranges.iter().flat_map(|&(start, end)| placed.slots_holding(start, end)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let held = slots.len();
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        // Uploaded before: out of the queue, or in it after an upload (in
        // part, or whole and being looked at again).
        slots.retain(|slot| textures.slots.get(slot).is_none_or(|w| w.mapped > 0 || w.checked.2 != 0));
        PAGE_WRITES[2].fetch_add(held as u64, Relaxed);
        PAGE_WRITES[3].fetch_add(slots.len() as u64, Relaxed);
        if !due {
            return [held, slots.len(), 0];
        }
        for &slot in &slots {
            textures.changed(slot, frame, frame + PAGE_WRITE_AFTER);
        }
        [held, slots.len(), slots.len()]
    }

    /// Whether host slot `index` is made from the very record the title
    /// has at `handle` now. Its host texture then exists (a slot keeps what
    /// it views), so bringing that texture up to date takes no memory of
    /// the card.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        if tag != VIEW_TAG {
            return false;
        }
        // And the slot holds a host resource: a slot is also noted as made
        // from a view the host could not make (`make` gave nothing, the
        // slot is null and keeps nothing). The host copy of such a
        // texture is held by no slot, may have been let go, and would be
        // made anew here, with the card full. `made` first, then `kept`,
        // as `mirror` takes them.
        if key == 0 || self.made.get(index) != Some(key) {
            return false;
        }
        let _made = self.made.lock(index);
        self.made.get(index) == Some(key) && self.kept.has(index)
    }

    /// Levels on demand (`crate::tiles`): makes again the host slots of the
    /// placed textures whose first level with memory changed since the
    /// last call ([`levels_changed`]), each from the view it was made
    /// from, so that it shows the texture from that level ([`make`]). Only
    /// slots that are made; a slot draws read through a table is made by
    /// its draw. Returns how many it made.
    /// shortcut: the starts are kept in one place for all heaps; the heap
    /// whose pass runs first takes them (a title has one view heap).
    /// Levels on demand (`crate::tiles`): the card has room, so the slots
    /// of up to [`Self::WAITING_A_PASS`] placed textures whose upload left
    /// a held level without tiles at least a second ago
    /// ([`levels_waiting`]) are due again from the next frame, as memory
    /// mapped under them would make them
    /// ([`HostHeap::texture_slots_remapped`]): the upload then gives the
    /// level its tiles. To be called only while the card has room: without
    /// it the upload would give nothing again. Slots tables read are left
    /// to their draws (`texture.rs` `upload` asks again for those). Returns
    /// how many slots it made due.
    /// shortcut: kept in one place for all heaps, as the starts below.
    pub(crate) fn texture_slots_waiting(&self, frame: u64) -> usize {
        if self.sampler {
            return 0;
        }
        let starts: Vec<u64> = {
            let mut waiting = WAITING.lock().unwrap_or_else(|e| e.into_inner());
            if waiting.is_empty() {
                return 0;
            }
            let starts: Vec<u64> = waiting
                .iter()
                .filter(|&(_, &since)| crate::host::long_ago(since, 1000, 2))
                .map(|(&start, _)| start)
                .take(Self::WAITING_A_PASS)
                .collect();
            for start in &starts {
                waiting.remove(start);
            }
            starts
        };
        if starts.is_empty() {
            return 0;
        }
        let mut slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        slots.sort_unstable();
        slots.dedup();
        slots.retain(|&slot| !self.tabled_lately(slot, frame));
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in &slots {
            textures.changed(slot, frame, frame + 1);
        }
        crate::tiles::STATS[10].fetch_add(slots.len() as u64, std::sync::atomic::Ordering::Relaxed);
        slots.len()
    }

    /// Textures a pass asks again for their levels
    /// ([`HostHeap::texture_slots_waiting`]): the first ones given tiles
    /// may take the room the others were asked for, and an upload that
    /// gives nothing is a whole texture staged and copied for nothing.
    const WAITING_A_PASS: usize = 128;

    pub(crate) fn texture_views_remade(&self) -> usize {
        if self.sampler {
            return 0;
        }
        let starts = std::mem::take(&mut *RESHOWN.lock().unwrap_or_else(|e| e.into_inner()));
        if starts.is_empty() {
            return 0;
        }
        let slots: Vec<u32> = {
            let placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            starts.iter().flat_map(|&start| placed.slots_at(start)).collect()
        };
        let mut remade = 0;
        for slot in slots {
            let _made = self.made.lock(slot);
            let Some(key) = self.made.get(slot).filter(|&key| key != 0) else {
                continue;
            };
            let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
                continue;
            };
            if let Some((kept, applied_clamp)) = make_with_clamp(&view, self.cpu(slot)) {
                self.keep(slot, kept);
                self.made.set_clamp(slot, applied_clamp.pack());
                remade += 1;
            }
        }
        remade
    }

    /// The memory of the texture title slot `index` views is not mapped
    /// (any more): a host slot made from it becomes null again, so that
    /// the host copy can be let go (`crate::resource::let_go_idle`; a slot
    /// keeps what it views). True if the slot was made.
    pub(crate) fn texture_slot_gone(&self, index: u32) -> bool {
        let key = {
            let _made = self.made.lock(index);
            self.made.get(index).unwrap_or(0)
        };
        if key == 0 {
            return false;
        }
        if crate::descriptor_fence::show_new_later() {
            let sig = crate::host::fence_signalled();
            if sig > crate::host::fence_completed() {
                self.schedule_deferred_unmake(index, key, true, sig);
                return true;
            }
        }
        let _made = self.made.lock(index);
        if self.made.get(index) != Some(key) {
            return false;
        }
        self.unmake(index);
        STALE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        true
    }

    /// Releases host slot `index`'s backing texture so `resource::let_go_idle`
    /// can reclaim its VRAM. When `VICTORY_KEEP_SHOWN > 0` and the slot held a
    /// non-integer 2D/2DArray texture view, writes a 1x1 neutral stand-in
    /// instead of null so no shader reading the slot ever flashes solid black.
    /// Caller holds `self.made.lock(index)`.
    fn unmake(&self, index: u32) {
        self.failed_place.clear(index);
        let Some(key) = self.made.get(index).filter(|&key| key != 0) else {
            return;
        };
        self.made.set_clamp(index, 0);
        self.made.set(index, 0);
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view)
                if crate::descriptor_fence::keep_shown() > 0
                    && !self.sampler
                    && is_texture_view(&view) =>
            {
                let standin = neutral_for(&view, self.cpu(index));
                self.keep(index, standin);
                crate::vram_sweep::STANDIN_STATS[0]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(view) => {
                null_for(&view, self.cpu(index));
                self.keep(index, None);
            }
            None => {
                null_view(self.cpu(index));
                self.keep(index, None);
            }
        }
    }

    /// Makes stale slots reported by [`Self::note_buffer`] null after releasing
    /// `index`'s striped lock, locking one slot at a time to avoid deadlock.
    fn unmake_stale(&self, index: u32, stale: Vec<(u32, u64)>) {
        let defer_fence = if crate::descriptor_fence::show_new_later() {
            let sig = crate::host::fence_signalled();
            (sig > crate::host::fence_completed()).then_some(sig)
        } else {
            None
        };
        for (slot, key) in stale {
            if slot == index || key == 0 {
                continue;
            }
            if let Some(fence) = defer_fence {
                if self.made.get(slot) == Some(key) {
                    self.schedule_deferred_unmake(slot, key, false, fence);
                }
                continue;
            }
            let _made = self.made.lock(slot);
            if self.made.get(slot) == Some(key) {
                self.unmake(slot);
            }
        }
    }

    /// Title slot `index` is a table's ([`HostHeap::tabled`]). `read`: a
    /// draw read it through the table and brought what it views up to
    /// date, so the slot leaves the queue of textures picked by index; the
    /// caller makes the host slot in place ([`HostHeap::mirror`]), as the
    /// pass would have, for a shader that picks it by index all the same.
    pub(crate) fn texture_slot_tabled(&self, index: u32, read: bool) {
        self.tabled_in(index, read, crate::frame::current());
    }

    /// [`HostHeap::texture_slot_tabled`] in frame `frame`.
    fn tabled_in(&self, index: u32, read: bool, frame: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(stamp) = self.tabled.get(index as usize) else {
            return;
        };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        let old = stamp.load(Relaxed);
        if !read {
            if old & !TABLED_READ != now {
                stamp.store(now, Relaxed);
            }
            return;
        }
        // Once per slot and frame: tables are read by every draw.
        if old != now | TABLED_READ {
            stamp.store(now | TABLED_READ, Relaxed);
            if tabled_out() {
                let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
                if textures.slots.remove(&index).is_some() {
                    TABLED_WRITES[1].fetch_add(1, Relaxed);
                }
            }
        }
    }

    /// Whether title slot `index` was a table's within the last
    /// [`TABLED_FRAMES`] frames before `frame` (never, if such slots are
    /// to be queued as any other).
    fn tabled_lately(&self, index: u32, frame: u64) -> bool {
        let stamp = self.tabled_stamp(index) & !TABLED_READ;
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        tabled_out() && stamp != 0 && u64::from(now.wrapping_sub(stamp)) <= TABLED_FRAMES
    }

    /// What `tabled` holds for title slot `index`; 0: never a table's.
    fn tabled_stamp(&self, index: u32) -> u32 {
        self.tabled
            .get(index as usize)
            .map_or(0, |s| s.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The queue's part of a write of title slot `index` in `frame`:
    /// `texture`, whether it now holds a view of a texture the title may
    /// fill; `seen` as for [`HostHeap::note_buffer`].
    fn queue_texture(&self, index: u32, texture: bool, seen: bool, frame: u64) {
        if PUBLISHING.get() {
            return;
        }
        let stamp = if tabled_out() { self.tabled_stamp(index) } else { 0 };
        let now = (frame as u32).wrapping_add(1) & !TABLED_READ;
        // A table's slot lately: the draw that reads it uploads its
        // texture, so its write waits for that draw.
        let lately = stamp != 0 && u64::from(now.wrapping_sub(stamp & !TABLED_READ)) <= TABLED_FRAMES;
        // Made now by a draw of this frame that read it through a table:
        // up to date.
        let read_now = seen && stamp == now | TABLED_READ;
        let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        if texture && !read_now {
            let due = if lately && !seen {
                TABLED_WRITES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                frame + TABLED_GRACE
            } else {
                0
            };
            textures.written(index, frame, due, seen);
        } else {
            textures.remove(index);
        }
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().collect()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *changed).into_iter().collect()
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    /// `seen`: the slot was not written now, a draw or a pass made its
    /// host slot from what it held.
    /// Returns the title slots whose placed texture view the write made
    /// stale ([`Spans`]), each paired with the record key its host slot held
    /// under `placed`: out of the queue of textures already, their host slots
    /// are nulled by [`Self::unmake_stale`] once the caller drops its own lock.
    fn note_buffer(&self, index: u32, view: Option<&View>, seen: bool) -> Vec<(u32, u64)> {
        if self.sampler {
            return Vec::new();
        }
        // Measured for the texture side of the same gap (textures a shader
        // picks by a computed index are neither made, if placed, nor
        // uploaded): slots written with a placed texture view, and with a
        // view of a texture object.
        let texture = match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            _ => false,
        };
        self.queue_texture(index, texture, seen, crate::frame::current());
        // The memory a placed texture view describes. Not for a slot
        // tables read (thousands of writes a frame, each read by its
        // draw): no pass looks at it, and the same texture's view in a
        // slot shaders pick by index says what it says.
        let placed_view = match view {
            Some(View::Placed(false, resource, desc))
                if resource[0] != 1 && !self.tabled_lately(index, crate::frame::current()) =>
            {
                // (And the level the view starts at: word 4 of a texture
                // view's description, after format, dimension, mapping
                // and a pad.)
                Some((resource, u64::from(desc[10]) | u64::from(desc[11]) << 32, desc[4]))
            }
            _ => None,
        };
        let stale = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            let span = placed_view.and_then(|(resource, start, first)| {
                Some((start, start.saturating_add(placed.bytes(resource)?), first))
            });
            match span {
                Some((start, end, first)) => {
                    SPANNED[0].fetch_min(start, Relaxed);
                    SPANNED[1].fetch_max(end, Relaxed);
                    placed.rule = stale_rule();
                    let stale = placed.note(index, start, end, !seen);
                    placed.shows(index, first);
                    stale
                        .into_iter()
                        .map(|slot| (slot, self.made.get(slot).unwrap_or(0)))
                        .collect()
                }
                None => {
                    placed.forget(index);
                    Vec::new()
                }
            }
        };
        if !stale.is_empty() {
            STALE[0].fetch_add(stale.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
            for &(slot, _) in &stale {
                textures.remove(slot);
            }
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride.unwrap_or(0)) };
        }
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let was = if stride.is_some() {
            buffers.insert(index);
            true
        } else {
            buffers.remove(&index)
        };
        if was {
            self.changed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index);
        }
        stale
    }

    /// The identity a list stores with the dynamic slots it took from this
    /// heap ([`HostHeap::release`]).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned) when they came from this heap: a title heap's address
    /// reused by another heap must not get slots it never handed out (from
    /// Vice-Tay #53, cwWwWwW 3fe4811 and TaynanGT 5307ba7).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            DYN_SLOT_HEADROOM[0].fetch_sub(u64::from(given), std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
        }
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        self.kept.keep(index, resource);
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_SRV_CUTS) else {
            self.null_raw_at(index);
            return;
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&desc), self.cpu(index))
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let Some(range) = raw_view_range(buffer, offset, len, &RAW_UAV_CUTS) else {
            self.null_raw_uav_at(index);
            return;
        };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: range.first,
                    NumElements: range.elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        self.keep(index, Some(buffer.clone()));
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart().ptr };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start + u64::from(index) * u64::from(self.step),
        }
    }

    /// Makes slot `index` (a dynamic one) a constant buffer view of host
    /// memory (the list's own, which it holds).
    pub(crate) fn constant_at(&self, index: u32, gpu: u64, size: u32) {
        self.keep(index, None);
        let Some(host) = host() else { return };
        let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: gpu,
            SizeInBytes: cbv_size(size),
        };
        // SAFETY: a slot of our heap; the memory is the caller's.
        unsafe {
            host.device
                .CreateConstantBufferView(Some(&desc), self.cpu(index))
        };
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// For a slot on a page of the title's heap that changed with no call
    /// (`super::sync_heaps`: the title copies records into its heap as
    /// bytes): [`HostHeap::mirror`], if the `bytes` bytes of the record at
    /// `handle` are not the ones this last saw there. True if it did.
    ///
    /// The page says only that something on it was written, and `mirror`
    /// by itself would take every buffer or placed-texture record on it for
    /// newly written each time (it leaves such a slot unmade until a draw
    /// or a pass uses it): the texture queue's entry for the slot would
    /// start again, and the buffer pass would look at 2,048 slots for one
    /// that changed.
    /// `record`: the record's bytes as the caller read them (through the
    /// kernel, which fails on a page the title unmapped meanwhile where a
    /// read in place would fault: the title unmaps heap pages too).
    pub(crate) fn mirror_copied(&self, index: u32, handle: u64, record: &[u8]) -> bool {
        if index >= self.count {
            return false;
        }
        // A slot draws read through a table lately is left to its draws,
        // as the passes over slots picked by index leave it
        // (`texture_slots_remapped`, `slots_written_under`): the title
        // writes its per-draw tables into the same heap every frame, and
        // each draw makes what its table shows in a slot of its own. Those
        // were most of the 26,000 to 43,000 records a frame this pass
        // mirrored in run 200 and in the play session after it, each then
        // made and brought up to date once more by the pass over buffer
        // views (some 50 ms a frame). `VICTORY_HEAP_SYNC_TABLES=1`: they
        // are mirrored too, as in run 200.
        if !sync_tables() && self.tabled_lately(index, crate::frame::current()) {
            COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        let n = record.len();
        // Never 0, which is "never looked at". (A multiply-and-fold over
        // the record's words: BLAKE3 here was most of the 35 to 42 ms a
        // frame this pass took over some 250,000 to 300,000 records, run
        // 200.)
        let print = record_print(record) | 1;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            let Some(last) = copied.get_mut(index as usize) else {
                return false;
            };
            // A slot never looked at that holds nothing: as it was.
            if *last == print || (*last == 0 && record[..n].iter().all(|&b| b == 0)) {
                return false;
            }
            *last = print;
        }
        self.mirror(index, handle, false);
        true
    }

    /// [`HostHeap::mirror_copied`] for every record of one changed page of
    /// the title's heap (`super::sync_heaps`): title slots `slots`, the
    /// record of slot `i` at title address `start + i * step`, and `page`
    /// the bytes read from title address `from` on. Returns the records
    /// looked at and those mirrored.
    ///
    /// The same records are mirrored as one by one. What differs is the
    /// work for the others, which are nearly all of them (some 330,000
    /// looked at a frame for 14,000 mirrored, 16 ms, run 225): the lock of
    /// the fingerprints is taken once for the page and not once for each
    /// record, and a record whose fingerprint is the one last seen is done
    /// with before the question whether its slot was a table's lately. So
    /// the count of slots "left to the draws" is now of records that
    /// changed, not of every record on the page. The slots to mirror are
    /// made after the page's walk, in slot order as before.
    pub(crate) fn mirror_copied_page(
        &self,
        slots: std::ops::Range<u64>,
        (start, step): (u64, u64),
        from: usize,
        page: &[u8],
    ) -> (u64, u64) {
        let (frame, tables) = (crate::frame::current(), sync_tables());
        let mut looked = 0u64;
        let mut due: Vec<(u32, u64)> = Vec::new();
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if copied.is_empty() {
                copied.resize(self.count as usize, 0);
            }
            for index in slots {
                let handle = start + index * step;
                // A record that straddles the range's ends is left to the
                // range that holds its first byte.
                let Some(at) = (handle as usize).checked_sub(from) else {
                    continue;
                };
                let Some(record) = page.get(at..at + step as usize) else {
                    continue;
                };
                looked += 1;
                // None past the host heap's slots, as `mirror_copied`.
                let Some(last) = copied.get_mut(index as usize) else {
                    continue;
                };
                // Never 0, which is "never looked at".
                let print = record_print(record) | 1;
                // The record last seen, or a slot never looked at that
                // holds nothing: as it was.
                if *last == print || (*last == 0 && record.iter().all(|&b| b == 0)) {
                    continue;
                }
                // A table's slot lately: left to its draws, and looked at
                // again next time.
                if !tables && self.tabled_lately(index as u32, frame) {
                    COPIED_TABLED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    continue;
                }
                *last = print;
                due.push((index as u32, handle));
            }
        }
        for &(index, handle) in &due {
            self.mirror(index, handle, false);
        }
        (looked, due.len() as u64)
    }

    /// Locks the raw last-seen record bytes for `VICTORY_SYNC_HEAPS_MT` so
    /// worker threads can compare disjoint page slices in parallel
    /// ([`Copied::changes`], fxceless `44629de2`).
    pub(crate) fn copied_begin(&self, step: usize) -> Copied<'_> {
        let mut copied = self.copied_bytes.lock().unwrap_or_else(|e| e.into_inner());
        let want = self.count as usize * step;
        if copied.len() != want {
            copied.resize(want, 0);
        }
        let (at, len) = (copied.as_mut_ptr(), copied.len());
        Copied {
            at,
            len,
            step,
            _held: copied,
        }
    }

    /// Whether slot `index` was read through a draw table lately and should be
    /// left to its draws by [`super::sync_heaps`] (unless `VICTORY_HEAP_SYNC_TABLES=1`).
    pub(crate) fn copied_tabled(&self, index: u32, frame: u64) -> bool {
        !sync_tables() && self.tabled_lately(index, frame)
    }

    /// Whether slot `index` currently shows no made view (`made == 0`): what
    /// [`HostHeap::mirror`] would find before doing nothing for an empty record
    /// (`for_draw == false`).
    pub(crate) fn shows_none(&self, index: u32) -> bool {
        self.made.get(index).unwrap_or(0) == 0
    }

    /// Makes host slot `index` from the record at `handle` if it is still
    /// the one with `key`, whose texture's upload is in the queue now
    /// (`crate::heap_worker`). The slot's place in the queue of textures
    /// picked by index was settled when that upload was recorded, and stays
    /// as it is. False if the title wrote the slot again.
    pub(crate) fn publish(&self, index: u32, handle: u64, key: u64) -> bool {
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG || u64::from(generation) << 32 | u64::from(i) != key {
            return false;
        }
        PUBLISHING.set(true);
        let shown = self
            .mirror_inner(index, handle, true, false, Some([tag, i, generation]))
            .is_some();
        PUBLISHING.set(false);
        shown
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws (`for_draw`), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_inner(index, handle, for_draw, false, None)
    }

    /// Like [`Self::mirror`] with `for_draw = true`, bypassing
    /// `VICTORY_SHOW_NEW_LATER` deferral (for synchronous decoration bake
    /// draws whose sources must be visible immediately in the bake's list).
    pub(crate) fn mirror_now(&self, index: u32, handle: u64) -> Option<View> {
        if crate::descriptor_fence::show_new_later() || crate::partial_minlod::enabled() {
            let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            let _ = q.cancel_slot(self.id, index);
        }
        self.mirror_inner(index, handle, true, true, None)
    }

    fn mirror_inner(
        &self,
        index: u32,
        handle: u64,
        for_draw: bool,
        force_now: bool,
        known_record: Option<[u32; 3]>,
    ) -> Option<View> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        let [tag, i, generation] = match known_record {
            Some(rec) => rec,
            // SAFETY: the handle is a descriptor slot in title memory.
            None => unsafe { (handle as *const [u32; 3]).read_unaligned() },
        };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let allow_clamp_remake =
            for_draw && (PUBLISHING.get() || force_now || !crate::descriptor_fence::show_new_later());
        if tag == VIEW_TAG
            && key != 0
            && self.made.get(index) == Some(key)
            && let Some(view) = view_at(i, generation)
            && (!allow_clamp_remake
                || self.sampler
                || !crate::partial_minlod::enabled()
                || self.made.get_clamp(index) == desired_view_clamp(&view).pack())
        {
            return Some(view);
        }
        let keep_level = crate::descriptor_fence::keep_shown();
        let retry_frames = if !self.sampler && keep_level > 0 {
            crate::descriptor_fence::place_retry_frames()
        } else {
            0
        };
        if for_draw
            && !force_now
            && !PUBLISHING.get()
            && retry_frames > 0
            && tag == VIEW_TAG
            && key != 0
            && self.failed_place.has_any()
            && let Some(failed) = self.failed_place.get(index)
            && !crate::descriptor_fence::should_retry_placement(
                failed,
                key,
                crate::frame::current(),
                crate::descriptor_fence::room_epoch(),
                crate::resource::room_lately(),
                retry_frames,
            )
            && let Some(view) = view_at(i, generation)
        {
            crate::descriptor_fence::PLACEMENT_RETRY_STATS[0]
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(view);
        }
        let held = self.made.lock(index);
        let shown = self.made.get(index).unwrap_or(0);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            self.failed_place.clear(index);
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if shown != 0 {
                let _ = self.note_buffer(index, None, false);
                if crate::descriptor_fence::show_new_later() {
                    let sig = crate::host::fence_signalled();
                    if sig > crate::host::fence_completed() {
                        drop(held);
                        self.schedule_deferred_unmake(index, shown, false, sig);
                        return None;
                    }
                }
                self.unmake(index);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                let _ = self.note_buffer(index, None, false);
            }
            return None;
        };
        if shown == key && shown != 0 {
            if allow_clamp_remake
                && !self.sampler
                && crate::partial_minlod::enabled()
                && self.made.get_clamp(index) != desired_view_clamp(&view).pack()
                && let Some((kept, applied_clamp)) = make_with_clamp(&view, self.cpu(index))
            {
                self.keep(index, kept);
                self.made.set_clamp(index, applied_clamp.pack());
                crate::partial_minlod::note_view_remade(applied_clamp);
            }
            return Some(view);
        }
        if shown != key {
            // Views of other textures in the memory this one describes
            // are stale: their host slots read nothing from here on, and
            // let go of the host copies they held (after releasing `held`).
            let stale = self.note_buffer(index, Some(&view), for_draw);
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture is first used (`super::make_waiting`), or
            // here when a draw reads the slot through a table.
            let waiting = if for_draw { None } else { view.waiting_texture() };
            if let Some(texture) = waiting {
                super::wait_for(texture, handle);
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            // Another view of the placed texture the slot shows already (a
            // title that streams a texture in writes its view again with
            // more mips each time some arrive): the slot goes on showing
            // the old view until a draw or the texture pass makes the new
            // one and uploads what it shows. Made null here, the texture
            // read as nothing for as long as it waited in the queue, every
            // time it got sharper.
            let old_view = (shown != 0)
                .then(|| view_at(shown as u32, (shown >> 32) as u32))
                .flatten();
            if later
                && keep_views()
                && let Some(old) = &old_view
            {
                let relation = kin(old, &view);
                if relation == crate::descriptor_fence::Kin::Same {
                    self.failed_place.clear(index);
                    KEPT_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(held);
                    self.unmake_stale(index, stale);
                    return Some(view);
                }
                if keep_level > 0 && is_texture_view(old) && is_texture_view(&view) {
                    let kept = relation.kept(keep_level);
                    crate::descriptor_fence::note_rewritten(relation, kept);
                    if kept {
                        self.failed_place.clear(index);
                        drop(held);
                        self.unmake_stale(index, stale);
                        return Some(view);
                    }
                }
            }
            // When `VICTORY_KEEP_SHOWN` is on and a deferred texture slot
            // had no compatible previous texture, install a 1x1 neutral gray
            // stand-in instead of null (all-zero black) until uploaded.
            if later && keep_level > 0 && !self.sampler && is_texture_view(&view) {
                self.failed_place.clear(index);
                self.made.set_clamp(index, 0);
                self.made.set(index, 0);
                let kept = neutral_for(&view, self.cpu(index));
                self.keep(index, kept);
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            // Newly created title-filled host texture while earlier GPU
            // submissions are still in flight (`VICTORY_SHOW_NEW_LATER=1`):
            // hold back mutating the live descriptor slot until those earlier
            // submissions retire.
            if !later
                && !force_now
                && !self.sampler
                && crate::descriptor_fence::show_new_later()
                && is_texture_view(&view)
                && let Some(after) = new_texture_created_fence(&view)
                && after > crate::host::fence_completed()
            {
                self.failed_place.clear(index);
                if shown == 0 && keep_level > 0 && !self.kept.has(index) {
                    let kept = neutral_for(&view, self.cpu(index));
                    self.keep(index, kept);
                }
                drop(held);
                let outcome = {
                    let mut q = DEFERRED_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
                    q.schedule_publish(
                        self.id,
                        DeferredHeapRef {
                            weak: self.self_weak.clone(),
                            _held: None,
                        },
                        index,
                        handle,
                        key,
                        after,
                        crate::descriptor_fence::PublishSource::NewTexture,
                    )
                };
                match outcome {
                    crate::descriptor_fence::ScheduleOutcome::Queued => {
                        crate::descriptor_fence::SHOW_LATER[2]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    crate::descriptor_fence::ScheduleOutcome::SupersededPublish => {
                        crate::descriptor_fence::SHOW_LATER[2]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::descriptor_fence::SHOW_LATER[4]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    crate::descriptor_fence::ScheduleOutcome::CancelledUnmake => {
                        crate::descriptor_fence::SHOW_LATER[2]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::descriptor_fence::SHOW_LATER[7]
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    _ => {}
                }
                self.unmake_stale(index, stale);
                return Some(view);
            }
            let prev_failed = if !later && retry_frames > 0 {
                self.failed_place.get(index)
            } else {
                None
            };
            let retrying_same = prev_failed.is_some_and(|f| f.key == key);
            if retrying_same {
                crate::descriptor_fence::PLACEMENT_RETRY_STATS[1]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let new_key = if later { 0 } else { key };
            // Clear published key while creating the descriptor so concurrent
            // lock-free readers wait on `self.made.lock(index)`.
            self.made.set(index, 0);
            let (kept, applied_clamp) = if later {
                (None, crate::partial_minlod::MipClamp::NONE)
            } else {
                match make_with_clamp(&view, self.cpu(index)) {
                    Some((kept, clamp)) => (Some(kept), clamp),
                    None => (None, crate::partial_minlod::MipClamp::NONE),
                }
            };
            if kept.is_none() && !later && keep_level > 0 && !self.sampler && is_texture_view(&view) {
                // Placement/creation failed: never replace a compatible live
                // texture with null, and leave `made` at `0` (not `key`) so
                // future attempts retry when VRAM headroom changes or
                // `VICTORY_PLACE_RETRY_FRAMES` elapse — without rewriting the
                // stand-in every frame.
                let keep_old = old_view
                    .as_ref()
                    .is_some_and(|old| kin(old, &view).kept(keep_level));
                let already_stood_in =
                    retrying_same && prev_failed.is_some_and(|f| f.standin_written);
                if already_stood_in {
                    if keep_old {
                        self.made.set(index, shown);
                    }
                    crate::descriptor_fence::PLACEMENT_RETRY_STATS[2]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else if keep_old {
                    self.made.set(index, shown);
                    crate::descriptor_fence::PLACEMENT_AVOIDED_NULL[0]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.made.set_clamp(index, 0);
                    let standin = neutral_for(&view, self.cpu(index));
                    self.keep(index, standin);
                    crate::descriptor_fence::PLACEMENT_AVOIDED_NULL[1]
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                if retry_frames > 0 {
                    let frame = crate::frame::current();
                    self.failed_place.set(
                        index,
                        crate::descriptor_fence::FailedPlacement {
                            key,
                            retry_frame: frame.saturating_add(retry_frames),
                            room_epoch: crate::descriptor_fence::room_epoch(),
                            room_was_ok: crate::resource::room_lately(),
                            standin_written: true,
                        },
                    );
                }
                drop(held);
                self.unmake_stale(index, stale);
                return Some(view);
            }
            self.failed_place.clear(index);
            if kept.is_none() && !self.sampler {
                null_for(&view, self.cpu(index));
            }
            self.keep(index, kept.flatten());
            self.made
                .set_clamp(index, if new_key == 0 { 0 } else { applied_clamp.pack() });
            self.made.set(index, new_key);
            drop(held);
            self.unmake_stale(index, stale);
        }
        Some(view)
    }

    /// Whether slot `index` is backed by a made host descriptor (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.get(index).is_some_and(|key| key != 0)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        self.kept.shows(index, buffer)
    }

    /// What the queue of textures picked by index knows of title slot
    /// `index` at `frame`, in a few words (diagnostics).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn texture_slot_state(&self, index: u32, frame: u64) -> String {
        let textures = self.textures.lock().unwrap_or_else(|e| e.into_inner());
        match textures.slots.get(&index) {
            None => "not queued".into(),
            Some(w) => format!(
                "queued due={} written@{} looks={} part_mapped={} recheck={}",
                if w.due <= frame { "now".to_string() } else { format!("@{}", w.due) },
                w.written,
                w.looks,
                w.mapped,
                w.checked.2 != 0
            ),
        }
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.get(index)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture view `desc` on a host copy that leaves out the title's
/// `drop` largest levels (`crate::resource::drop_levels`): its levels
/// shift down by as many ([`crate::resource::shift_levels`]). 2D textures,
/// arrays and cubes only, the dimensions such copies have.
fn shift_view_levels(drop: u32, desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC) {
    if drop == 0 {
        return;
    }
    let shift = crate::resource::shift_levels;
    // SAFETY: each arm reads and writes the union member its dimension names.
    unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = &mut desc.Anonymous.Texture2D;
                shift(drop, &mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = &mut desc.Anonymous.Texture2DArray;
                shift(drop, &mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = &mut desc.Anonymous.TextureCube;
                shift(drop, &mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = &mut desc.Anonymous.TextureCubeArray;
                shift(drop, &mut t.MostDetailedMip, &mut t.MipLevels, &mut t.ResourceMinLODClamp);
            }
            _ => {}
        }
    }
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(crate) use super::{half_inexact, half_view, integer_uav};

/// Bound dynamic raw views to their host buffer (`VICTORY_RAW_VIEW_CLAMP=1`,
/// opt-in and off by default; ported from victory-nvidia `aec85efb` / fxceless
/// PR #1266).
fn raw_view_clamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::raw_view_clamp_from(
            std::env::var("VICTORY_RAW_VIEW_CLAMP").ok().as_deref(),
        );
        if on {
            tracing::info!(
                "VICTORY_RAW_VIEW_CLAMP=1: dynamic raw SRV/UAV descriptors bounded to host buffer width"
            );
        }
        on
    })
}

// Since launch, in Cut order: past the end, shortened, sub-dword, unaligned.
static RAW_SRV_CUTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static RAW_UAV_CUTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn raw_view_counts() -> [[u64; 4]; 2] {
    [&RAW_SRV_CUTS, &RAW_UAV_CUTS]
        .map(|cuts| cuts.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed)))
}

fn raw_view_range(
    buffer: &ID3D12Resource,
    offset: u64,
    len: u64,
    counts: &[std::sync::atomic::AtomicU64; 4],
) -> Option<super::RawRange> {
    if !raw_view_clamp() {
        return Some(super::RawRange {
            first: offset / 4,
            elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
        });
    }
    // SAFETY: buffer is a live resource.
    let size = unsafe { buffer.GetDesc() }.Width;
    let (range, cut) = super::raw_range(size, offset, len);
    if let Some(cut) = cut {
        counts[cut as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    range
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

thread_local! {
    /// [`with_integer_views`] is running on this thread.
    static INTEGER_VIEWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` (which makes views) with typed buffer views in 32-bit integer
/// formats kept in them, not made in the float format of the same layout
/// ([`bit_exact_format`]): for the table slots of a draw whose shader changes
/// them with typed integer atomics (`HostShader::uint_views`,
/// `VICTORY_UINT_ATOMIC_VIEWS=1`), which a float view cannot serve.
pub(crate) fn with_integer_views<R>(f: impl FnOnce() -> R) -> R {
    let prev = INTEGER_VIEWS.replace(true);
    let r = f();
    INTEGER_VIEWS.set(prev);
    r
}

/// The format the host makes a typed buffer view in. Translated shaders
/// declare every typed buffer load and store as 32-bit float
/// (`victory_shader` `emit/lower.rs`), and a view in a 32-bit integer format
/// converts between float and integer values on the way: a store of an
/// integer's bits as a float is written as the integer the float rounds to
/// (zero for most of them), where the console moves the bits. The float
/// format of the same width moves them unchanged, and matches what the
/// shader declares. (The meshlet culling programs append packed meshlet
/// numbers to an `R32_UINT` list this way.)
fn bit_exact_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    // Kept as it is where a shader changes the view with integer atomics
    // (`with_integer_views`).
    if INTEGER_VIEWS.get() {
        return format;
    }
    match format {
        DXGI_FORMAT_R32G32B32A32_UINT | DXGI_FORMAT_R32G32B32A32_SINT => {
            DXGI_FORMAT_R32G32B32A32_FLOAT
        }
        DXGI_FORMAT_R32G32B32_UINT | DXGI_FORMAT_R32G32B32_SINT => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_UINT | DXGI_FORMAT_R32G32_SINT => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT => DXGI_FORMAT_R32_FLOAT,
        other => other,
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title address a shader takes of buffer view `view`: a ray-tracing
/// structure's view (dimension 11) has no resource and names its structure
/// by address (`RaytracingAccelerationStructure.Location`, words 4-5); any
/// other buffer view, its range's start ([`buffer_range`]). Before this,
/// structure views gave 0 (no resource): the programs that walk the
/// structures read page 0, an all-zero node, and every ray missed (runs
/// 372-375: "a shader takes the address of a buffer view that is not there").
pub(crate) fn view_address(view: &View) -> Option<u64> {
    const STRUCTURE: u32 = 11;
    let words = match view {
        View::Shader(_, Some(desc)) => Some(&desc[..]),
        View::Placed(false, _, desc) => Some(&desc[..10]),
        _ => None,
    };
    if let Some(w) = words
        && w[1] == STRUCTURE
        && structure_addresses()
    {
        let at = u64::from(w[4]) | u64::from(w[5]) << 32;
        return (at != 0).then_some(at);
    }
    buffer_range(view).map(|range| range.0)
}

/// `VICTORY_BVH_VIEW_ADDRESS=1` (off unless set; fxceless 9a9091d1): a
/// structure view's address is its `Location` ([`view_address`]). Off: 0,
/// as before the port (the walkers then read an empty node).
fn structure_addresses() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BVH_VIEW_ADDRESS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("ray-tracing structure views give their Location to shaders (VICTORY_BVH_VIEW_ADDRESS=1)");
        }
        on
    })
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        View::Placed(_, resource, desc) if resource[0] == 1 => Some((
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            u64::from(resource[4]) | u64::from(resource[5]) << 32,
        )),
        _ => None,
    }
}

/// Whether a buffer view is brought up to date in the host copy its slot
/// shows ([`buffer_copy`]). On by default; `VICTORY_VIEW_EXTENT=0` looks the
/// copy up by the view's range alone, as before.
fn view_extent() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_EXTENT").is_none_or(|v| v != "0"))
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    // Choose the same backing as `buffer_srv` and `buffer_uav`, including
    // a copy of the view's own bytes when it starts off an element.
    if let Some((base, width)) = buffer_extent(view) {
        let backing = buffer_fields(view).and_then(|(first, count, element, stride, unknown)| {
            crate::shadow::find_or_exact(base, width, |offset| {
                own_bytes(offset, base, first, count, element, stride, unknown)
            })
        });
        if let Some((shadow, true)) = backing {
            let (start, bytes) = shadow.span();
            return Some((shadow, start, bytes));
        }
        // (The console is lax: a view may begin past its buffer's end.)
        if view_extent()
            && address >= base
            && address - base < width.max(1)
            && let Some(shadow) = backing.map(|(shadow, _)| shadow)
                .or_else(|| crate::shadow::find(base, width))
        {
            return Some((shadow, address, len));
        }
    }
    crate::shadow::find(address, len).map(|shadow| (shadow, address, len))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
type Kept = Option<ID3D12Resource>;

/// Whether the pass over records copied in as bytes also mirrors slots
/// that draws read through tables lately (`VICTORY_HEAP_SYNC_TABLES=1`;
/// off by default: [`HostHeap::mirror_copied`]).
fn sync_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SYNC_TABLES").is_some_and(|v| v == "1"))
}

/// Since the last frame line: slots on changed heap pages that
/// [`HostHeap::mirror_copied`] left to their draws (tables' slots).
pub(crate) static COPIED_TABLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The raw records last seen of a heap, held for parallel page diffing
/// ([`HostHeap::copied_begin`], fxceless `44629de2`).
pub(crate) struct Copied<'a> {
    at: *mut u8,
    len: usize,
    step: usize,
    _held: std::sync::MutexGuard<'a, Vec<u8>>,
}

// SAFETY: `self.at..self.at + self.len` is only accessed via `changes()`,
// whose callers pass strictly disjoint slot ranges; the guard stays on the
// calling thread until all workers join.
unsafe impl Sync for Copied<'_> {}

impl Copied<'_> {
    /// Appends slot indices from `first` onward whose `step`-byte record in
    /// `records` differs from the cached bytes, updating the cache in place.
    ///
    /// # Safety
    /// No concurrent call on this `Copied` may overlap slots
    /// `first .. first + (records.len() / self.step)`.
    pub(crate) unsafe fn changes(&self, first: u32, records: &[u8], out: &mut Vec<u32>) {
        let at = first as usize * self.step;
        let end = (at + records.len()).min(self.len);
        if at >= end {
            return;
        }
        // SAFETY: `at..end` is within `self.len` and disjoint from all other workers.
        let last = unsafe { std::slice::from_raw_parts_mut(self.at.add(at), end - at) };
        changed_records(last, &records[..end - at], self.step, first, out);
    }
}

/// Diffs `records` against `last` (`step` bytes each, starting at slot `first`),
/// updating `last` and pushing changed slot indices to `out`. Checks 16 records
/// at a time because most of a dirty 64 KiB heap page is unchanged (fxceless `44629de2`).
fn changed_records(last: &mut [u8], records: &[u8], step: usize, first: u32, out: &mut Vec<u32>) {
    const AT_A_TIME: usize = 16;
    let block = AT_A_TIME * step;
    for (b, (old, new)) in last.chunks_mut(block).zip(records.chunks(block)).enumerate() {
        if old == new {
            continue;
        }
        for (n, (old, new)) in old.chunks_exact_mut(step).zip(new.chunks_exact(step)).enumerate() {
            if old != new {
                old.copy_from_slice(new);
                out.push(first + (b * AT_A_TIME + n) as u32);
            }
        }
    }
}

/// A 64-bit fingerprint of a descriptor record's bytes (16 or 32 of them):
/// equal records give equal prints, and two different records the same
/// print about once in 2^64. Not a hash anyone can attack: the records
/// are our own.
fn record_print(record: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ record.len() as u64;
    let mut words = record.chunks_exact(8);
    for word in &mut words {
        let w = u64::from_le_bytes(word.try_into().unwrap_or([0; 8]));
        h = (h ^ w).wrapping_mul(K);
        h ^= h >> 29;
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

/// Whether a buffer view off its buffer's elements gets a copy of its own
/// bytes (`VICTORY_VIEW_OWN_COPY=0`: it is refused and reads zeros, as
/// before).
fn own_copy_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_OWN_COPY").is_none_or(|v| v != "0"))
}

/// The title memory (start, bytes) of a buffer view that cannot be made on
/// the host copy of its buffer: `count` elements of `element` bytes from
/// element `first` of the buffer at `base`, which lies `offset` bytes into
/// that copy, where `offset` is not a whole number of elements and the view
/// cannot be a raw view of the same bytes either ([`raw_window`]:
/// `unknown`, the view has no format, and `stride` is its structure's).
/// The host counts a view's first element from its buffer's start, so such
/// a view has no host view there; it is made on a copy of its own bytes
/// (`crate::shadow::exact`), where it starts at element 0. `None`: the
/// view is made on its buffer's copy, as every other.
fn own_bytes(offset: u64, base: u64, first: u64, count: u32, element: u64, stride: u32, unknown: bool) -> Option<(u64, u64)> {
    own_bytes_if(own_copy_on(), offset, base, first, count, element, stride, unknown)
}

#[allow(clippy::too_many_arguments)]
fn own_bytes_if(
    on: bool,
    offset: u64,
    base: u64,
    first: u64,
    count: u32,
    element: u64,
    stride: u32,
    unknown: bool,
) -> Option<(u64, u64)> {
    if !on || element == 0 || count == 0 || offset.is_multiple_of(element) {
        return None;
    }
    if unknown && raw_window(offset, first, count, stride).is_some() {
        return None;
    }
    let start = base.checked_add(first.checked_mul(element)?)?;
    Some((start, u64::from(count) * element))
}

/// Of a buffer view: its first element, its elements, the bytes of one (a
/// raw view's: 4), its structure's stride, and whether it has no format.
/// As [`buffer_srv`] and [`buffer_uav`] read them from the same words.
fn buffer_fields(view: &View) -> Option<(u64, u32, u64, u32, bool)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => (d[..10].try_into().ok()?, *unordered),
        _ => return None,
    };
    if unordered {
        let d = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let element = if b.StructureByteStride > 0 {
            u64::from(b.StructureByteStride)
        } else if b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
            4
        } else {
            crate::resource::element(d.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
        };
        Some((b.FirstElement, b.NumElements, element, b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN))
    } else {
        let d = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        Some((b.FirstElement, b.NumElements, element_size(&d), b.StructureByteStride, d.Format == DXGI_FORMAT_UNKNOWN))
    }
}

/// A structured buffer view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) as a raw view of the same bytes:
/// its first dword and its dwords. Translated shaders read untyped buffers
/// as raw bytes at `element * stride + offset` (the stride from the
/// used-resource entry, or from the table by heap slot for a buffer picked
/// by index), and a raw read through a structured view gives zeros on
/// NVIDIA (reported upstream with PR #193; structured reads through raw
/// views were right there). So the host's view is raw whenever it can be:
/// the bytes must start on 16 (the host's raw view alignment) and be whole
/// dwords. A view that cannot stays structured.
fn raw_window(offset: u64, first: u64, count: u32, stride: u32) -> Option<(u64, u32)> {
    if stride == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(stride))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(stride);
    (start % 16 == 0 && bytes % 4 == 0)
        .then(|| u32::try_from(bytes / 4).ok().map(|dwords| (start / 4, dwords)))
        .flatten()
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run (2026-11-24, run 10).
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc.Anonymous.Buffer };
    let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
    let (shadow, own) = crate::shadow::find_or_exact(address, len, |offset| {
        own_bytes(offset, address, b.FirstElement, b.NumElements, element_size(&desc), b.StructureByteStride, unknown)
    })?;
    let offset = if own {
        desc.Anonymous.Buffer.FirstElement = 0;
        0
    } else {
        shadow.offset(address)
    };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, structured.FirstElement, structured.NumElements, structured.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    desc.Format = bit_exact_format(desc.Format);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if window.is_none() {
        if element == 0 || offset % element != 0 {
            once!(
                offset,
                element,
                "buffer view not on an element of its host copy"
            );
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view the host would refuse left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateShaderResourceView(&shadow.buffer, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    // Off the elements of that copy: on a copy of its own bytes, from its
    // element 0 (`own_bytes`).
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let unknown = desc.Format == DXGI_FORMAT_UNKNOWN;
    let (shadow, own) = crate::shadow::find_or_exact(address, len, |offset| {
        own_bytes(offset, address, buffer.FirstElement, buffer.NumElements, element, buffer.StructureByteStride, unknown)
    })?;
    if own {
        desc.Anonymous.Buffer.FirstElement = 0;
    }
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let offset = if own { 0 } else { shadow.offset(address) };
    // A structured view as a raw view of the same bytes (see `raw_window`).
    let window = (desc.Format == DXGI_FORMAT_UNKNOWN)
        .then(|| raw_window(offset, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride))
        .flatten();
    if let Some((first, count)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view not on an element of its host copy");
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null, runs 15 and 16.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    desc.Format = bit_exact_format(desc.Format);
    // SAFETY: a live buffer.
    let width = unsafe { shadow.buffer.GetDesc() }.Width;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view the host would refuse left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    Some(Some(shadow.buffer.clone()))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// Returns the currently effective residency mip clamp for `view` without
/// allocating a host texture (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`).
fn desired_view_clamp(view: &View) -> crate::partial_minlod::MipClamp {
    // No live texture holds a clamp: skip the placed-texture table lookup
    // (a global lock) on the hot descriptor paths.
    if !crate::partial_minlod::any_active() {
        return crate::partial_minlod::MipClamp::NONE;
    }
    match view {
        View::Shader(r, _) => crate::resource::partial_clamp(*r as crate::object::This),
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            crate::resource::texture_at_made(address, resource)
                .map(crate::resource::partial_clamp)
                .unwrap_or(crate::partial_minlod::MipClamp::NONE)
        }
        _ => crate::partial_minlod::MipClamp::NONE,
    }
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_with_clamp(view, at).map(|(kept, _)| kept)
}

/// Like [`make`], also returning the residency [`crate::partial_minlod::MipClamp`]
/// applied to the created SRV (`MipClamp::NONE` when unclamped).
fn make_with_clamp(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, crate::partial_minlod::MipClamp)> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: cbv_size(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            Some((Some(shadow.buffer.clone()), crate::partial_minlod::MipClamp::NONE))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(texture) = crate::resource::host_resource(resource) {
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if let Some(d) = desc.as_mut() {
                    shift_view_levels(crate::resource::dropped(resource), d);
                }
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(desc.get_or_insert(whole), first, u32::from(own.MipLevels));
                }
                let mut applied_clamp = crate::partial_minlod::MipClamp::NONE;
                if crate::partial_minlod::enabled() {
                    let clamp = crate::resource::partial_clamp(resource);
                    if clamp.is_clamped() {
                        // SAFETY: a live resource.
                        let own = unsafe { texture.GetDesc() };
                        if desc.is_none() {
                            desc = crate::partial_minlod::default_srv_desc(&own);
                        }
                        if let Some(d) = desc.as_mut()
                            && crate::partial_minlod::apply_srv_clamp(
                                d,
                                clamp,
                                u32::from(own.MipLevels),
                            )
                        {
                            applied_clamp = clamp;
                            crate::partial_minlod::STATS[6]
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                Some((Some(texture.clone()), applied_clamp))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
                    .map(|kept| (kept, crate::partial_minlod::MipClamp::NONE))
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => buffer_uav(data as u64, len, uav_desc(desc), at)
                        .map(|kept| (kept, crate::partial_minlod::MipClamp::NONE)),
                    _ => None,
                };
            };
            // Views of depth textures are logged once each, as the title
            // describes them (format, dimension, then mip, first slice,
            // slices and plane): they say which planes shaders write, and
            // as what. The last four words of the title's record lie past a
            // texture view's part of it and hold whatever the title's stack
            // did (0x7ffe...): not printed. The same views are made again
            // every frame, so logging each made the log a few lines a frame.
            if crate::resource::depth_and_unordered(resource) {
                type Seen = std::collections::HashSet<(usize, Option<[u32; 6]>)>;
                static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
                let words = desc.as_ref().map(|d| [d[0], d[1], d[2], d[3], d[4], d[5]]);
                let new = {
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    let seen = seen.get_or_insert_with(Seen::new);
                    seen.len() < 256 && seen.insert((resource as usize, words))
                };
                if new {
                    tracing::info!(?resource, view = ?words, "unordered access view of a depth texture (first time for this view)");
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            Some((Some(texture.clone()), crate::partial_minlod::MipClamp::NONE))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, crate::partial_minlod::MipClamp::NONE))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, crate::partial_minlod::MipClamp::NONE))
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make_with_clamp(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "placed unordered texture view not mirrored");
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
                    .map(|kept| (kept, crate::partial_minlod::MipClamp::NONE))
            } else {
                buffer_srv(address, len, srv_desc(words), at)
                    .map(|kept| (kept, crate::partial_minlod::MipClamp::NONE))
            }
        }
    }
}

/// Writes of a slot with another view of the placed texture it showed,
/// since the start: the slot kept showing the old view.
pub(crate) static KEPT_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a slot written with another view of the placed texture it
/// shows keeps showing the old one until the new is made;
/// `VICTORY_KEEP_VIEWS=0` makes it null at once, as before.
fn keep_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_VIEWS").is_none_or(|v| v != "0"))
}

/// Whether both are shader views of one texture the title placed in
/// memory: the same address and the same resource description, whatever
/// part of it each shows.
fn same_placed_texture(a: &View, b: &View) -> bool {
    match (a, b) {
        (View::Placed(false, resource, desc), View::Placed(false, other, other_desc)) => {
            resource[0] != 1 && resource == other && desc[10..12] == other_desc[10..12]
        }
        _ => false,
    }
}

/// Classifies the relationship between the view `old` currently shown in a
/// slot and `new` (`VICTORY_KEEP_SHOWN`).
fn kin(old: &View, new: &View) -> crate::descriptor_fence::Kin {
    if same_placed_texture(old, new) {
        return crate::descriptor_fence::Kin::Same;
    }
    if let (View::Placed(false, a, from), View::Placed(false, b, to)) = (old, new) {
        return crate::descriptor_fence::classify_placed_kin(a, from, b, to);
    }
    let dimension = |view: &View| match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        View::Shader(r, Some(desc))
            if crate::resource::buffer_bytes(*r as crate::object::This).is_none() =>
        {
            desc[1]
        }
        _ => 0,
    };
    crate::descriptor_fence::classify_dimension_kin(dimension(old), dimension(new))
}

/// Returns the direct-queue fence value signalled when `view`'s title-filled
/// host texture was created, if it is a title-filled texture (`VICTORY_SHOW_NEW_LATER=1`).
fn new_texture_created_fence(view: &View) -> Option<u64> {
    let shader = match view {
        View::Placed(false, resource, _) if resource[0] != 1 => placed_texture(view)?,
        View::Shader(..) => view.clone(),
        _ => return None,
    };
    let View::Shader(resource, _) = shader else {
        return None;
    };
    crate::resource::filled_created_fence(resource as crate::object::This)
}

/// A lazily uploaded 1x1 mid-gray (`0x80`) `R8G8B8A8_UNORM` stand-in texture
/// used in place of null (`0x00` black) when a texture slot has no compatible
/// previous view yet (`VICTORY_KEEP_SHOWN`).
fn neutral() -> Option<&'static ID3D12Resource> {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
    static TEXTURE: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    TEXTURE
        .get_or_init(|| {
            let host = host()?;
            let device = &host.device;
            let (from, data) = host.upload_buffer(256)?;
            // SAFETY: upload buffer mapping, dedicated one-shot copy queue,
            // and explicit fence event wait before returning the resource.
            unsafe {
                std::ptr::write_bytes(data, 0x80, 256);
                let mut made: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 1,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut made,
                    )
                    .ok()?;
                let made = made?;
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?;
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).ok()?;
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)
                    .ok()?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&made),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                };
                let source = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint,
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
                list.Close().ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                queue.ExecuteCommandLists(&[Some(
                    windows::core::Interface::cast::<ID3D12CommandList>(&list).ok()?,
                )]);
                let waited = queue
                    .Signal(&fence, 1)
                    .and_then(|()| fence.SetEventOnCompletion(1, event));
                if waited.is_ok() {
                    WaitForSingleObject(event, INFINITE);
                }
                let _ = CloseHandle(event);
                waited.ok()?;
                Some(made)
            }
        })
        .as_ref()
}

/// Writes a neutral 1x1 gray SRV at `at` for non-integer 2D / 2DArray texture
/// views, falling back to [`null_for`] for other dimensions or integer formats.
fn neutral_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    const TEXTURE2D: u32 = 4;
    const TEXTURE2D_ARRAY: u32 = 5;
    let (format, dimension) = match view {
        View::Shader(_, Some(desc)) => (desc[0], desc[1]),
        View::Placed(false, resource, desc) if resource[0] != 1 => (desc[0], desc[1]),
        _ => (0, 0),
    };
    if crate::descriptor_fence::is_integer_dxgi_format(format) {
        null_for(view, at);
        return None;
    }
    let desc = match dimension {
        TEXTURE2D => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        },
        TEXTURE2D_ARRAY => D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                },
            },
        },
        _ => {
            null_for(view, at);
            return None;
        }
    };
    let (Some(texture), Some(host)) = (neutral(), host()) else {
        null_for(view, at);
        return None;
    };
    // SAFETY: a slot of our heap, a live stand-in texture.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    crate::descriptor_fence::NEUTRAL_WRITTEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(texture.clone())
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, desc[..10].try_into().ok()))
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let Some(old) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some(new) = HostHeap::new(false, 4) else {
            return;
        };
        assert_ne!(old.id(), new.id());
        // All of `new`'s dynamic slots taken.
        let first = new.dynamic(new.dynamic).unwrap();
        assert_eq!(new.dynamic(2), None);
        // Given back with another heap's identity: still taken.
        new.release(old.id(), first, 2);
        assert_eq!(new.dynamic(2), None);
        new.release(new.id(), first, 2);
        assert_eq!(new.dynamic(2), Some(first));
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// What the texture code asks of the spans (levels on demand): where
    /// the next texture starts inside a span, the lowest level a view of a
    /// texture shows, and a texture's slots.
    #[test]
    fn spans_say_the_next_start_and_the_lowest_level_viewed() {
        let mut spans = Spans::default();
        // A 512x512 texture of 0x56000 bytes viewed from levels 3 and 1,
        // and the next one 0x6000 after it (run 188).
        spans.note(1, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(1, 3);
        spans.note(2, 0x1_0000, 0x1_0000 + 0x5_6000, true);
        spans.shows(2, 1);
        spans.note(3, 0x1_6000, 0x1_6000 + 0x5_6000, true);
        assert_eq!(spans.next_start(0x1_0000, 0x1_0000 + 0x5_6000), Some(0x1_6000));
        assert_eq!(spans.next_start(0x1_6000, 0x1_6000 + 0x5_6000), None);
        assert_eq!(spans.first_viewed(0x1_0000), Some(1));
        assert_eq!(spans.first_viewed(0x1_6000), None);
        assert_eq!(spans.slots_at(0x1_0000), vec![1, 2]);
        // The view from level 1 goes: the texture is viewed from level 3.
        spans.forget(2);
        assert_eq!(spans.first_viewed(0x1_0000), Some(3));
    }

    /// Views of one placed texture are told from views of others by the
    /// address and the resource description, not by what they show.
    #[test]
    fn views_of_one_placed_texture_are_told_by_address_and_description() {
        let texture = [3, 0, 0, 0, 512, 0, 512, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let view = |resource: [u32; 14], first_mip: u32, address: u32| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[4], desc[5], desc[10], desc[11]) = (98, 4, first_mip, 8 - first_mip, address, 0xb);
            View::Placed(false, resource, desc)
        };
        let low = view(texture, 3, 0x1000_0000);
        // more mips of the same texture
        assert!(same_placed_texture(&low, &view(texture, 0, 0x1000_0000)));
        // another address, another description, a buffer, an unordered view
        assert!(!same_placed_texture(&low, &view(texture, 3, 0x2000_0000)));
        let mut wider = texture;
        wider[4] = 1024;
        assert!(!same_placed_texture(&low, &view(wider, 3, 0x1000_0000)));
        let mut buffer = texture;
        buffer[0] = 1;
        assert!(!same_placed_texture(&view(buffer, 3, 0x1000_0000), &view(buffer, 3, 0x1000_0000)));
        let View::Placed(_, resource, desc) = low.clone() else { unreachable!() };
        assert!(!same_placed_texture(&low, &View::Placed(true, resource, desc)));
        assert!(!same_placed_texture(&low, &View::Shader(0, None)));
    }

    /// A null 3D UAV made on the real device leaves it alive.
    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn a_structured_view_made_raw_passes_the_host_check() {
        // 100 elements of 20 bytes from element 8, in a copy that starts 32
        // bytes before the view's memory: bytes 192..2192.
        let (first, count) = raw_window(32, 8, 100, 20).unwrap();
        assert_eq!((first, count), (48, 500));
        assert!(buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 4096));
        // the format a raw view must name; the structured one's is refused
        assert!(!buffer_view_ok(DXGI_FORMAT_UNKNOWN, first, count, 0, true, 4096));
        // past the buffer, not on 16 bytes, no elements
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, first, count, 0, true, 2000));
        assert!(raw_window(4, 0, 100, 20).is_none());
        assert!(!buffer_view_ok(DXGI_FORMAT_R32_TYPELESS, 0, 0, 0, true, 4096));
        // a structured view the host takes as it is
        assert!(buffer_view_ok(DXGI_FORMAT_UNKNOWN, 1, 10, 12, false, 4096));
    }

    /// The queue of textures picked by index serves the slots looked at
    /// before first, then the newest write and the oldest in turns; a
    /// slot whose memory is not there is looked at again after
    /// 1, 2, 4 frames up to the limit; and what the pass reports about a
    /// slot written again meanwhile is dropped.
    /// A partial upload records its residency signature and texture-object
    /// tries; a slot written again forgets them; a same-mapped reupload is
    /// counted, a moved block set resets that count.
    #[test]
    fn the_texture_queue_keeps_a_partial_slots_residency() {
        let mut q = TextureQueue::default();
        q.written(7, 1, 0, false);
        let w = q.due(1, 8)[0].1;
        let up = PartUpload { due: 2, mapped: 4096, set: 0xa1, print: 0x33, ..PartUpload::default() };
        q.partly_printed(7, w, up);
        let part = q.part(7);
        assert_eq!((part.mapped, part.set, part.print, part.looks), (4096, 0xa1, 0x33, 0));
        assert_eq!((part.reuploads, part.obj_tries), (0, 0));
        q.partly_printed(7, w, PartUpload { same_mapped: true, ..up });
        assert_eq!(q.part(7).reuploads, 1);
        // Other blocks at the same count: a real residency change.
        q.partly_printed(7, w, PartUpload { set: 0xb3, ..up });
        assert_eq!((q.part(7).reuploads, q.part(7).set), (0, 0xb3));
        // Texture-object tries count up, and a placed upload resets them.
        let object = PartUpload { due: 10, object: true, ..PartUpload::default() };
        q.partly_printed(7, w, object);
        q.partly_printed(7, w, object);
        assert_eq!((q.part(7).obj_tries, q.part(7).mapped), (2, 1));
        q.partly_printed(7, w, up);
        assert_eq!(q.part(7).obj_tries, 0);
        // Written again: nothing of the old residency is kept.
        q.written(7, 3, 0, false);
        assert_eq!(q.part(7), PartState::default());
        // Memory remapped under it: the same.
        let w = q.due(3, 8)[0].1;
        q.partly_printed(7, w, up);
        q.changed(7, 4, 5);
        assert_eq!(q.part(7), PartState::default());
    }

    #[test]
    fn the_texture_queue_serves_the_newest_writes_first() {
        let mut q = TextureQueue::default();
        // Slots 10..18 written in frames 1..9, slot 5 last.
        for i in 0..8u32 {
            q.written(10 + i, u64::from(i) + 1, 0, false);
        }
        q.written(5, 9, 0, false);
        let order: Vec<u32> = q.due(9, 100).into_iter().map(|d| d.0).collect();
        // newest, oldest, newest, oldest, and so on
        assert_eq!(order, [5, 10, 17, 11, 16, 12, 15, 13, 14]);
        assert_eq!(q.due(9, 2).len(), 2);
        assert_eq!(q.census(9), [9, 9, 0, 0, 8]);
        // Slot 17's memory is not mapped: again next frame, then in 2, 4, 4.
        let write = |q: &TextureQueue, index: u32| q.due(u64::MAX, 100).iter().find(|d| d.0 == index).unwrap().1;
        let w17 = write(&q, 17);
        let mut frame = 9;
        for wait in [1, 2, 4, 4] {
            q.later(17, w17, frame, 4);
            assert!(!q.due(frame + wait - 1, 100).iter().any(|d| d.0 == 17));
            frame += wait;
            // Due again, and ahead of every slot never looked at.
            assert_eq!(q.due(frame, 100)[0].0, 17);
        }
        assert_eq!(q.census(9)[2], 1);
        q.done(17, w17);
        assert!(!q.due(u64::MAX, 100).iter().any(|d| d.0 == 17));
        // Uploaded with part of its memory there: kept, with what was there.
        let w16 = write(&q, 16);
        q.partly(16, w16, 12, 4096);
        assert_eq!(q.mapped(16), 4096);
        assert_eq!(q.due(12, 100)[0].0, 16);
        // The title writes slot 16 again while the pass works on it: what
        // the pass then says about the old write changes nothing.
        q.written(16, 13, 0, false);
        q.done(16, w16);
        q.later(16, w16, 13, 4);
        assert_eq!(q.mapped(16), 0);
        assert_eq!(q.due(13, 100)[0].0, 16);
        // A draw that makes the host slot (`seen`) keeps what the queue knows,
        let w15 = write(&q, 15);
        q.partly(15, w15, 20, 8192);
        q.written(15, 14, 0, true);
        assert_eq!(q.mapped(15), 8192);
        // and queues a slot the queue did not hold.
        q.written(99, 14, 0, true);
        assert!(q.due(14, 100).iter().any(|d| d.0 == 99));
        // A write due later (a table's slot) is not handed out before.
        q.written(98, 14, 16, false);
        assert!(!q.due(15, 100).iter().any(|d| d.0 == 98));
        assert!(q.due(16, 100).iter().any(|d| d.0 == 98));
    }

    /// Slots held back for lack of room on the card are not handed out
    /// until their frame, keep their place, are not counted as waiting
    /// for their memory, and all come back at once when the card has room;
    /// a slot written again meanwhile is the title's new write.
    #[test]
    fn slots_held_for_lack_of_room_come_back_when_there_is_room() {
        let mut q = TextureQueue::default();
        for i in 0..4u32 {
            q.written(20 + i, 1, 0, false);
        }
        let due = q.due(1, 100);
        assert_eq!(due.len(), 4);
        // The card is full: slots 20 and 21 are held back until frame 101.
        for &(index, write) in due.iter().filter(|d| d.0 < 22) {
            q.hold(index, write, 101);
        }
        let now: Vec<u32> = q.due(2, 100).into_iter().map(|d| d.0).collect();
        assert!(!now.contains(&20) && !now.contains(&21));
        assert!(now.contains(&22) && now.contains(&23));
        assert_eq!(q.census(2)[2], 0, "held slots do not wait for their memory");
        // Due again at their frame, in the order they had.
        assert_eq!(q.due(101, 100), due);
        // Slot 21 is written again while held: due as written.
        q.written(21, 3, 0, false);
        assert!(q.due(3, 100).iter().any(|d| d.0 == 21));
        // Room again at frame 5: slot 20 is due at once, and only it was
        // still held as it was.
        assert_eq!(q.room(5), 1);
        assert!(q.due(5, 100).iter().any(|d| d.0 == 20));
        assert_eq!(q.room(6), 0);
    }

    /// Textures of which only the smallest levels are held, packed into
    /// one another's address range (the three of run 188: 0x2c000 bytes
    /// each at full size, their starts 0x2000 and 0x4000 apart): writing
    /// any of them, in any order and again, leaves the others.
    #[test]
    fn packed_neighbours_stay() {
        let mut spans = Spans::default();
        assert_eq!(spans.rule, Rule::Start);
        let at = 0xb_86bf_8000u64;
        let (a, b, c) = (at, at + 0x2000, at + 0x6000);
        assert!(spans.note(105_998, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        assert!(spans.note(108_521, c, c + 0x2c000, true).is_empty());
        // The first written again (as a title does when levels arrive),
        // from another slot too: its span reaches over the other two.
        assert!(spans.note(7, a, a + 0x2c000, true).is_empty());
        assert!(spans.note(106_004, b, b + 0x2c000, true).is_empty());
        let mut all = spans.slots_in(0, u64::MAX);
        all.sort_unstable();
        assert_eq!(all, [7, 105_998, 106_004, 108_521]);
        // A draw makes a slot of the second texture: it is one of them.
        assert!(spans.note(9, b, b + 0x2c000, false).is_empty());
        assert_eq!(spans.by_slot.get(&9), Some(&b));
    }

    /// A texture written where another starts replaces it: at the same
    /// address with another length, or inside the block of its smallest
    /// levels. The packed neighbours of the one replaced stay.
    #[test]
    fn a_texture_written_at_the_start_of_another_replaces_it() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        // Another length from the same start: slot 1 is stale, slot 2 not.
        assert_eq!(spans.note(3, at, at + 0xb000, true), [1]);
        // A start inside the first 4 KiB of slot 3's texture: stale too.
        assert_eq!(spans.note(4, at + 0x800, at + 0x1800, true), [3]);
        // And the other way: a texture that starts just before one.
        assert_eq!(spans.note(5, at + 0x1800, at + 0x4800, true), [2]);
        let mut left = spans.slots_in(0, u64::MAX);
        left.sort_unstable();
        assert_eq!(left, [4, 5]);
        // Exactly 4 KiB apart: both there.
        assert!(spans.note(6, at + 0x2800, at + 0x3800, true).is_empty());
        // A draw's view that clashes is left out, and nothing is stale.
        assert!(spans.note(8, at + 0x900, at + 0x2900, false).is_empty());
        assert_eq!(spans.by_slot.get(&8), None);
        assert_eq!(spans.by_slot.len(), 3);
    }

    /// A slot written with another texture leaves its old span; the same
    /// view written again changes nothing.
    #[test]
    fn a_slot_rewritten_moves_to_its_new_span() {
        let mut spans = Spans::default();
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert!(spans.note(2, 0x12000, 0x3e000, true).is_empty());
        assert!(spans.note(1, 0x10000, 0x3c000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [1]);
        // Slot 1 now views a texture far away.
        assert!(spans.note(1, 0x90000, 0x91000, true).is_empty());
        assert_eq!(spans.slots_in(0x10000, 0x10001), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x12000, 0x12001), [2]);
        assert_eq!(spans.slots_in(0x90000, 0x90001), [1]);
        spans.forget(1);
        spans.forget(2);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps, unmaps or writes names the textures that
    /// are there: among packed neighbours the one whose held levels the
    /// range lies in (it ends where the next one starts), and the ones
    /// that start inside the range.
    #[test]
    fn memory_changed_under_packed_neighbours_names_the_ones_there() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // Inside the first one's held levels.
        assert_eq!(spans.slots_in(at + 0x1000, at + 0x2000), [1]);
        // Inside the second's: not the first, which ends where it starts.
        assert_eq!(spans.slots_in(at + 0x3000, at + 0x4000), [2]);
        // Past the last start: the last one.
        assert_eq!(spans.slots_in(at + 0x20000, at + 0x21000), [3]);
        // A range over all of them.
        assert_eq!(spans.slots_in(at, at + 0x8000), [1, 2, 3]);
        // Past the end of all: none.
        assert_eq!(spans.slots_in(at + 0x32000, at + 0x33000), [] as [u32; 0]);
    }

    /// A write names the textures that hold its bytes: the one that
    /// starts where the write starts, not the neighbour before it, whose
    /// held levels end there.
    #[test]
    fn a_write_at_the_start_of_a_packed_texture_names_it_alone() {
        let mut spans = Spans::default();
        let at = 0x7_0000_0000u64;
        assert!(spans.note(1, at, at + 0x2c000, true).is_empty());
        assert!(spans.note(2, at + 0x2000, at + 0x2e000, true).is_empty());
        assert!(spans.note(3, at + 0x6000, at + 0x32000, true).is_empty());
        // A request that fills the second texture's held levels.
        assert_eq!(spans.slots_in(at + 0x2000, at + 0x6000), [1, 2]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x6000), [2]);
        // From inside the first one's held levels on: both.
        assert_eq!(spans.slots_holding(at + 0x1000, at + 0x3000), [1, 2]);
        // A whole 64 KiB page: every texture that starts in it.
        assert_eq!(spans.slots_holding(at, at + 0x10000), [1, 2, 3]);
        // Past the last start, the last one; past all, or no bytes, none.
        assert_eq!(spans.slots_holding(at + 0x20000, at + 0x21000), [3]);
        assert_eq!(spans.slots_holding(at + 0x32000, at + 0x33000), [] as [u32; 0]);
        assert_eq!(spans.slots_holding(at + 0x2000, at + 0x2000), [] as [u32; 0]);
    }

    /// A write behind the guards' back under a placed texture: a slot
    /// waiting for its first upload is left alone, one uploaded before is
    /// counted, and made due two frames on when that is asked for. (The
    /// ranges are handed over here, not through the list all heaps share.)
    #[test]
    fn a_page_write_makes_an_uploaded_texture_slot_due_when_asked() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fed_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let written = [(at, at + 0x1000)];
        // Waiting for its first upload: held, not uploaded, nothing done.
        assert_eq!(heap.slots_written_under(&written, 50, true), [1, 0, 0]);
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Uploaded and out of the queue. Memory elsewhere: nothing.
        assert_eq!(heap.slots_written_under(&[(at + 0x10_0000, at + 0x10_1000)], 60, true), [0, 0, 0]);
        // Under it, counted only: it stays out of the queue.
        assert_eq!(heap.slots_written_under(&written, 60, false), [1, 1, 0]);
        assert_eq!(slots(u64::MAX), []);
        // Under it, asked for: due two frames on, not before.
        assert_eq!(heap.slots_written_under(&written, 60, true), [1, 1, 1]);
        assert_eq!(slots(61), []);
        assert_eq!(slots(62), [1]);
    }

    /// Repeated changes at one address can run the pending queue out of
    /// entries before another texture's older change is taken.
    #[test]
    fn a_streaming_burst_keeps_earlier_texture_changes() {
        let at = 0x7fea_0000_0000u64;
        let mut desc = [0u32; 16];
        (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
        let view = View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc);
        let pending = Mutex::new(Vec::new());
        {
            let mut ranges = pending.lock().unwrap();
            keep_texture_change(&mut ranges, at, at + 0x1000);
            for i in 0..(2 * MOST_TEXTURE_CHANGES) {
                let other = at + (2 + (i & 1) as u64) * 0x10000;
                keep_texture_change(&mut ranges, other, other + 0x1000);
            }
        }
        let ranges = take_texture_changes(&pending);
        assert_eq!(
            ranges,
            [
                (at, at + 0x1000),
                (at + 0x20000, at + 0x21000),
                (at + 0x30000, at + 0x31000),
            ],
            "the earliest texture change must survive a streaming burst"
        );

        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        assert!(heap.note_buffer(1, Some(&view), false).is_empty());
        let (slot, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(slot, 1);
        heap.texture_slot_done(slot, write, None);
        // Both kinds of notification revive the already uploaded slot.
        assert_eq!(heap.slots_remapped_under(&ranges, 50), 1);
        let (slot, write) = heap.texture_slots_due(51, 8).0[0];
        assert_eq!(slot, 1);
        heap.texture_slot_done(slot, write, None);
        assert_eq!(heap.slots_written_under(&ranges, 60, true), [1, 1, 1]);
        assert_eq!(heap.texture_slots_due(62, 8).0[0].0, 1);
    }

    #[test]
    fn disjoint_texture_changes_keep_coverage_at_capacity() {
        let pending = Mutex::new(Vec::new());
        let count = 2 * MOST_TEXTURE_CHANGES;
        {
            let mut ranges = pending.lock().unwrap();
            for i in (0..count as u64).rev() {
                keep_texture_change(&mut ranges, 3 * i, 3 * i + 1);
                assert!(ranges.len() <= MOST_TEXTURE_CHANGES);
            }
        }
        let ranges = take_texture_changes(&pending);
        let mut covering = ranges.iter();
        let mut next = covering.next();
        for start in (0..3 * count as u64).step_by(3) {
            while next.is_some_and(|&(_, end)| end <= start) {
                next = covering.next();
            }
            assert!(next.is_some_and(|&(from, end)| from <= start && end > start), "lost change at {start}");
        }
    }

    #[test]
    fn a_nearly_disjoint_texture_burst_leaves_room_after_compaction() {
        let mut ranges = Vec::new();
        for i in 0..(MOST_TEXTURE_CHANGES - 1) as u64 {
            keep_texture_change(&mut ranges, 3 * i, 3 * i + 1);
        }
        // The duplicate gives exact coalescing only one slot to reclaim.
        keep_texture_change(&mut ranges, 0, 1);
        assert_eq!(ranges.len(), MOST_TEXTURE_CHANGES);
        let next = 3 * (MOST_TEXTURE_CHANGES - 1) as u64;
        assert_eq!(keep_texture_change(&mut ranges, next, next + 1), TEXTURE_CHANGE_HEADROOM - 1);
        assert_eq!(ranges.len(), MOST_TEXTURE_CHANGES - TEXTURE_CHANGE_HEADROOM + 1);
    }

    #[test]
    fn coalescing_intersecting_changes_preserves_affected_texture_slots() {
        let mut spans = Spans::default();
        for slot in 0..6 {
            let start = (u64::from(slot) + 1) * 0x2000;
            spans.note(slot, start, start + 0x5000, true);
        }
        let slots_in = |ranges: &[(u64, u64)]| {
            ranges.iter().flat_map(|&(start, end)| spans.slots_in(start, end))
                .collect::<std::collections::BTreeSet<_>>()
        };
        let slots_holding = |ranges: &[(u64, u64)]| {
            ranges.iter().flat_map(|&(start, end)| spans.slots_holding(start, end))
                .collect::<std::collections::BTreeSet<_>>()
        };
        let mut ranges = vec![
            (0xc000, 0xc100), (0x4000, 0x5000), (0x3800, 0x4000),
            (0x3800, 0x4000), (0xc070, 0xd000), (0x3a00, 0x4600),
        ];
        let expected = (slots_in(&ranges), slots_holding(&ranges));
        coalesce_texture_changes(&mut ranges);
        assert_eq!(ranges, [(0x3800, 0x5000), (0xc000, 0xd000)]);
        assert_eq!((slots_in(&ranges), slots_holding(&ranges)), expected);
    }

    /// A slot whose texture was uploaded ahead shows it when it is
    /// published, and does not go back into the queue of textures picked by
    /// index for that; one the title wrote again is left alone.
    #[test]
    fn a_published_slot_stays_out_of_the_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let view = |at: u64| {
            let mut desc = [0u32; 16];
            (desc[0], desc[1], desc[2], desc[5]) = (98, 4, 5768, 1);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let title = [0u32; 8];
        let handle = title.as_ptr() as u64;
        crate::descriptor::record(handle, view(0x7fec_0000_0000));
        let (first, key) = crate::descriptor::view_and_key(handle).unwrap();
        assert!(heap.note_buffer(1, Some(&first), false).is_empty());
        let (index, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(index, 1);
        // Its upload was recorded: out of the queue, the slot not made yet.
        heap.texture_slot_done(1, write, None);
        assert!(!heap.made(1));
        assert!(heap.publish(1, handle, key));
        assert!(heap.made(1));
        assert!(heap.texture_slots_due(u64::MAX, 8).0.is_empty());
        // Written again since the upload was recorded.
        crate::descriptor::record(handle, view(0x7feb_0000_0000));
        assert!(!heap.publish(1, handle, key));
        assert_ne!(crate::descriptor::view_and_key(handle).unwrap().1, key);
    }

    /// `VICTORY_STALE_TEXTURES=0`: nothing is ever stale, and a view that
    /// overlaps others is left out of the spans, as before.
    #[test]
    fn never_stale_leaves_overlapping_views_out() {
        let mut spans = Spans { rule: Rule::Never, ..Default::default() };
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x2000, 0x4000, true).is_empty());
        assert!(spans.note(3, 0x1000, 0x2000, true).is_empty());
        assert_eq!(spans.slots_in(0, u64::MAX), [1]);
    }

    /// The rule until run 188 (`VICTORY_STALE_TEXTURES=overlap`): a view
    /// written over memory that older views describe otherwise makes
    /// those stale; views of the same span are one texture's.
    #[test]
    fn a_newer_view_of_other_memory_makes_the_older_stale() {
        let mut spans = Spans { rule: Rule::Overlap, ..Default::default() };
        // Three textures side by side, the first in two slots.
        assert!(spans.note(1, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert!(spans.note(3, 0x3000, 0x4000, true).is_empty());
        assert!(spans.note(4, 0x8000, 0x9000, true).is_empty());
        // The same slot written with the same span again: nothing changes.
        assert!(spans.note(2, 0x1000, 0x3000, true).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        assert_eq!(spans.slots_in(0x4000, 0x8000), [] as [u32; 0]);
        // A draw makes a slot whose view overlaps them: left out, nothing stale.
        assert!(spans.note(9, 0x2000, 0x3800, false).is_empty());
        assert_eq!(spans.slots_in(0x2000, 0x3800), [1, 2, 3]);
        // The title writes a texture over the end of the first and all of
        // the second: their three slots are stale.
        let mut stale = spans.note(5, 0x2000, 0x4000, true);
        stale.sort_unstable();
        assert_eq!(stale, [1, 2, 3]);
        assert_eq!(spans.slots_in(0, u64::MAX), [5, 4]);
        // Another start in the same memory: stale in turn. Another length
        // from the same start too.
        assert_eq!(spans.note(6, 0x2800, 0x3000, true), [5]);
        assert_eq!(spans.note(7, 0x2800, 0x2c00, true), [6]);
        // A slot that moves to another texture leaves its span behind.
        assert!(spans.note(7, 0x8000, 0x9000, true).is_empty());
        assert_eq!(spans.slots_in(0x2800, 0x2c00), [] as [u32; 0]);
        assert_eq!(spans.slots_in(0x8000, 0x8001), [4, 7]);
        spans.forget(4);
        spans.forget(7);
        assert!(spans.by_start.is_empty() && spans.by_slot.is_empty());
    }

    /// Memory the runtime maps under a slot's texture makes the slot due
    /// again from the next frame; a stale slot leaves the queue.
    #[test]
    fn remapped_memory_makes_its_texture_slots_due() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        // 64x64 BC7, one mip, at an address no test and no title uses.
        let at = 0x7fee_0000_0000u64;
        let view = |address: u64, width: u32| {
            let mut desc = [0u32; 16];
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, [3, 0, 0, 0, width, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0], desc)
        };
        let len = crate::resource::placed_bytes(&[3, 0, 0, 0, 64, 0, 64, 0x1_0001, 98, 1, 0, 0x105, 0, 0]).unwrap();
        assert!(heap.note_buffer(1, Some(&view(at, 64)), false).is_empty());
        let (queued, write) = heap.texture_slots_due(u64::MAX, 8).0[0];
        assert_eq!(queued, 1);
        heap.texture_slot_done(1, write, None);
        assert_eq!(slots(u64::MAX), []);
        // Memory elsewhere: nothing. Under the texture: due from the next frame.
        remapped((at + 2 * len) as usize, 0x1000);
        remapped(at as usize, 0x1000);
        assert_eq!(heap.texture_slots_remapped(50), 1);
        assert_eq!(slots(50), []);
        assert_eq!(slots(51), [1]);
        // A wider texture written at the same address: slot 1 is stale.
        assert_eq!(heap.note_buffer(2, Some(&view(at, 128)), false), [(1, 0)]);
        assert_eq!(slots(u64::MAX), [2]);
    }

    /// A slot a draw read through a table leaves the queue; the title's
    /// next write of it waits for its draw, and is due after the grace
    /// frames if none reads it.
    #[test]
    fn slots_read_through_tables_leave_the_texture_queue() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let frame = 100;
        let slots = |at: u64| -> Vec<u32> { heap.texture_slots_due(at, 8).0.into_iter().map(|d| d.0).collect() };
        let texture = View::Placed(false, [3, 0, 0, 0, 4, 0, 4, 0x1_0001, 28, 1, 0, 0x105, 0, 0], [0; 16]);
        assert!(is_texture_view(&texture));
        heap.queue_texture(2, true, false, frame);
        heap.queue_texture(3, true, false, frame);
        assert_eq!(slots(frame), [3, 2]);
        heap.tabled_in(3, true, frame);
        assert_eq!(slots(frame), [2]);
        // Made in place by the draw that read it: still out.
        heap.queue_texture(3, true, true, frame);
        assert_eq!(slots(frame), [2]);
        // Written again in the next frame: due once the grace frames have
        // passed without a draw that reads it.
        heap.queue_texture(3, true, false, frame + 1);
        assert_eq!(slots(frame + TABLED_GRACE), [2]);
        assert_eq!(slots(frame + 1 + TABLED_GRACE), [3, 2]);
        // The draw comes after all: out again.
        heap.tabled_in(3, true, frame + 1);
        assert_eq!(slots(u64::MAX), [2]);
        // A slot of a table no draw read stays queued; its next write waits.
        heap.tabled_in(2, false, frame + 1);
        assert_eq!(slots(frame + 1), [2]);
        heap.queue_texture(2, true, false, frame + 2);
        assert_eq!(slots(frame + 2), []);
        // Long after the last table, a write is due at once.
        heap.queue_texture(2, true, false, frame + 3 + TABLED_FRAMES);
        assert_eq!(slots(frame + 3 + TABLED_FRAMES), [2]);
    }

    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn dynamic_slots_can_span_the_search_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let first = heap.dynamic(heap.dynamic).unwrap();
        heap.release(heap.id(), first, 12);
        assert_eq!(heap.dynamic(12), Some(first));

        // The cursor is at 12 and everything is taken. Free slots 10..14:
        // the only four-slot run starts before the cursor and ends after it.
        heap.release(heap.id(), first + 10, 4);
        assert_eq!(heap.dynamic(4), Some(first + 10));
        eprintln!("allocated the free run across the cursor");
    }
}

#[cfg(test)]
mod changed_records_tests {
    use super::*;

    #[test]
    fn changed_records_matches_slot_by_slot_diff() {
        for (step, count) in [(32usize, 128usize), (32, 2048), (16, 77), (32, 5), (32, 17)] {
            let mut seed = 7u64;
            let mut random = move || {
                seed = seed
                    .wrapping_mul(0x5851_F42D_4C95_7F2D)
                    .wrapping_add(0x1405_7B7E_F767_814F);
                (seed >> 33) as usize
            };
            let mut last: Vec<u8> = (0..step * count).map(|_| random() as u8).collect();
            let mut now = last.clone();
            let mut expected = Vec::new();
            for slot in 0..count {
                if random() % 9 == 0 {
                    now[slot * step + random() % step] ^= 1 + (random() % 255) as u8;
                    expected.push(1000 + slot as u32);
                }
            }
            let mut out = Vec::new();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert_eq!(out, expected, "step={step} count={count}");
            assert_eq!(last, now, "cache updated");
            // Second pass with identical bytes yields no changes.
            out.clear();
            changed_records(&mut last, &now, step, 1000, &mut out);
            assert!(out.is_empty());
        }
    }

    #[test]
    fn copied_disjoint_slices_update_in_parallel() {
        let step = 32usize;
        let slots = 512usize;
        let cache = Mutex::new(vec![0u8; slots * step]);
        let mut source = vec![0u8; slots * step];
        for s in (0..slots).step_by(7) {
            source[s * step..s * step + 4].copy_from_slice(&VIEW_TAG.to_le_bytes());
            source[s * step + 4..s * step + 8].copy_from_slice(&(s as u32).to_le_bytes());
        }
        let mut guard = cache.lock().unwrap();
        let copied = Copied {
            at: guard.as_mut_ptr(),
            len: guard.len(),
            step,
            _held: guard,
        };
        let mut found = Vec::new();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in 0..4usize {
                let first = (chunk * 128) as u32;
                let slice = &source[chunk * 128 * step..(chunk + 1) * 128 * step];
                let copied_ref = &copied;
                handles.push(scope.spawn(move || {
                    let mut out = Vec::new();
                    // SAFETY: chunks 0..4 cover strictly disjoint 128-slot ranges.
                    unsafe { copied_ref.changes(first, slice, &mut out) };
                    out
                }));
            }
            for h in handles {
                found.extend(h.join().unwrap());
            }
        });
        drop(copied);
        found.sort_unstable();
        let expected: Vec<u32> = (0..slots as u32).step_by(7).collect();
        assert_eq!(found, expected);
        assert_eq!(*cache.lock().unwrap(), source);
    }
}

#[cfg(test)]
mod record_print_tests {
    use super::record_print;

    /// Equal records print alike; a record that differs in any one byte,
    /// or in its length, prints otherwise.
    #[test]
    fn a_record_that_changed_prints_otherwise() {
        let record: Vec<u8> = (0..32u8).map(|i| i.wrapping_mul(37).wrapping_add(5)).collect();
        let print = record_print(&record);
        assert_eq!(print, record_print(&record.clone()));
        for at in 0..32 {
            for bit in 0..8 {
                let mut other = record.clone();
                other[at] ^= 1 << bit;
                assert_ne!(record_print(&other), print, "byte {at} bit {bit}");
            }
        }
        assert_ne!(record_print(&record[..16]), print);
        assert_ne!(record_print(&[0u8; 32]), record_print(&[0u8; 16]));
        // A record of zeros is told from "never looked at" by the caller's `| 1`.
        assert_ne!(record_print(&[0u8; 32]) | 1, 0);
    }
}

#[cfg(test)]
mod own_copy_tests {
    use super::own_bytes_if;

    #[test]
    fn an_exact_placed_view_does_not_make_an_unused_window() {
        use super::{HostHeap, View, buffer_copy, make};

        if crate::inplace::level() != 0 || !super::own_copy_on() {
            return;
        }
        let Some(heap) = HostHeap::new(false, 4) else { return };
        let address = 0x72_4130_0008u64;
        let mut resource = [0; 14];
        resource[0] = 1;
        resource[4] = 64 << 10;

        for unordered in [false, true] {
            let mut words = [0; 16];
            words[1] = 1;
            if unordered {
                words[2] = 2; // FirstElement
                words[4] = 4; // NumElements
                words[5] = 32; // StructureByteStride
            } else {
                words[4] = 2;
                words[6] = 4;
                words[7] = 32;
            }
            words[10] = address as u32;
            words[11] = (address >> 32) as u32;
            let view = View::Placed(unordered, resource, words);
            let buffer = make(&view, heap.cpu(u32::from(unordered))).flatten().unwrap();
            let (shadow, start, bytes) = buffer_copy(&view).unwrap();
            assert_eq!(buffer, shadow.buffer);
            assert_eq!((start, bytes), (address + 64, 128));
        }
        assert!(!crate::shadow::spans().iter().any(|&(start, bytes, window)| {
            window && start <= address && address < start + bytes
        }));
    }

    /// A buffer view gets a copy of its own bytes only when it has no host
    /// view on its buffer's copy: off that copy's elements, and not a
    /// structured view that can be a raw view of the same bytes.
    #[test]
    fn a_view_off_its_copys_elements_gets_its_own_bytes() {
        let base = 0xd_9000_0000u64;
        // On an element: the buffer's copy (the two cases of every run's
        // log are the ones below).
        assert_eq!(own_bytes_if(true, 24, base, 3, 10, 12, 0, false), None);
        assert_eq!(own_bytes_if(true, 0, base, 0, 10, 12, 0, false), None);
        // A typed view of 12-byte elements, 5,222,240 bytes into its copy
        // (8 past an element): its own bytes, from its first element.
        assert_eq!(own_bytes_if(true, 5_222_240, base, 3, 10, 12, 0, false), Some((base + 36, 120)));
        // A structured view of 32-byte elements 8 bytes in: not on 16, so
        // no raw view of the copy either.
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 32, 32, true), Some((base + 64, 128)));
        // The same 16 bytes in: off its elements, but a raw view of the
        // copy's bytes does (as before).
        assert_eq!(own_bytes_if(true, 16, base, 2, 4, 32, 32, true), None);
        // No elements, no size, or the switch off: as before.
        assert_eq!(own_bytes_if(true, 8, base, 2, 0, 32, 32, true), None);
        assert_eq!(own_bytes_if(true, 8, base, 2, 4, 0, 0, false), None);
        assert_eq!(own_bytes_if(false, 8, base, 2, 4, 32, 32, true), None);
    }
}

/// Largest constant buffer view D3D12 takes (4096 16-byte elements). A
/// title view past it (a shader only reads its first 64 KiB) made an
/// invalid view that removed NVIDIA's device (0x887A0001).
const MAX_CBV_BYTES: u32 = 65_536;

/// The host size of a constant buffer view of `size` bytes.
fn cbv_size(size: u32) -> u32 {
    // The cap before the rounding (fxceless a183ea2): a size within 255 of
    // the largest 32-bit number rounded past it, to 0 in a release build,
    // and a view of no bytes was made with no line said.
    if size > MAX_CBV_BYTES {
        return MAX_CBV_BYTES;
    }
    size.max(1).next_multiple_of(256)
}

#[cfg(test)]
mod dynamic_slots_tests {
    use super::*;

    #[test]
    fn parse_dynamic_slots_rejects_unset_zero_and_invalid() {
        assert_eq!(parse_dynamic_slots(None), None);
        assert_eq!(parse_dynamic_slots(Some("")), None);
        assert_eq!(parse_dynamic_slots(Some("   ")), None);
        assert_eq!(parse_dynamic_slots(Some("0")), None);
        assert_eq!(parse_dynamic_slots(Some("abc")), None);
        assert_eq!(parse_dynamic_slots(Some("-1")), None);
        assert_eq!(parse_dynamic_slots(Some("524288")), Some(524_288));
        assert_eq!(parse_dynamic_slots(Some(" 393216 ")), Some(393_216));
    }

    #[test]
    fn dynamic_slots_unset_preserves_default() {
        assert_eq!(dynamic_slots_for(1_245_184, PORTABLE_VIEWS - 1, None), DYNAMIC);
        assert_eq!(dynamic_slots_for(1_245_184, UNCAPPED_VIEWS - 1, None), DYNAMIC);
        assert_eq!(dynamic_slots_for(1_000, 0, None), DYNAMIC);
    }

    #[test]
    fn dynamic_slots_capped_nvidia_stays_within_one_million_and_half_heap() {
        let null = PORTABLE_VIEWS - 1; // 999_999 (total 1_000_000 including null slot)
        let title_count = 1_245_184;

        // 524288 clamps to half the heap (499_999), leaving 500_000 mirrored + 1 null = 1_000_000.
        let extra = dynamic_slots_for(title_count, null, Some(524_288));
        assert_eq!(extra, 499_999);
        let mirrored = null - extra;
        assert_eq!(mirrored, 500_000);
        assert_eq!(mirrored + extra + 1, PORTABLE_VIEWS);

        // Intermediate value taken verbatim; total still 1_000_000.
        let extra = dynamic_slots_for(title_count, null, Some(393_216));
        assert_eq!(extra, 393_216);
        assert_eq!((null - extra) + extra + 1, PORTABLE_VIEWS);

        // Smaller than DYNAMIC clamps up to DYNAMIC.
        assert_eq!(dynamic_slots_for(title_count, null, Some(100_000)), DYNAMIC);
        // Huge value clamps to null / 2 without overflow.
        assert_eq!(dynamic_slots_for(title_count, null, Some(u32::MAX)), 499_999);
    }

    #[test]
    fn dynamic_slots_uncapped_uses_spare_room_without_shrinking_title_slots() {
        let null = UNCAPPED_VIEWS - 1; // 2_097_151
        let title_count = 1_245_184;
        assert_eq!(dynamic_slots_for(title_count, null, Some(524_288)), 524_288);
        assert_eq!(
            dynamic_slots_for(title_count, null, Some(2_000_000)),
            null - title_count
        );
        assert_eq!(dynamic_slots_for(title_count, null, Some(100_000)), DYNAMIC);
    }

    #[test]
    fn find_dynamic_run_handles_expanded_pool() {
        let mut taken = vec![false; 499_999];
        taken[0..499_990].fill(true);
        assert_eq!(find_dynamic_run(&taken, 499_985, 9), Some(499_990));
        assert_eq!(find_dynamic_run(&taken, 499_985, 10), None);
        // Span across wrap cursor at 499_995
        taken[499_990..499_999].fill(true);
        taken[499_993..499_997].fill(false);
        assert_eq!(find_dynamic_run(&taken, 499_995, 4), Some(499_993));
    }
}

#[cfg(test)]
mod cbv_size_tests {
    use super::*;

    #[test]
    fn caps_before_rounding() {
        assert_eq!(cbv_size(65_536), 65_536);
        assert_eq!(cbv_size(65_537), 65_536);
        assert_eq!(cbv_size(u32::MAX), 65_536);
        assert_eq!(cbv_size(u32::MAX - 100), 65_536);
        assert_eq!(cbv_size(0), 256);
        assert_eq!(cbv_size(1_306_368), 65_536);
    }
}
