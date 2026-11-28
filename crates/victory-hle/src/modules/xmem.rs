//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
    MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile3, MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE,
    SEC_COMMIT, SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualAlloc2, VirtualFree,
    VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use victory_gpu::xmem_stats::{
    Accounting, StatsMode, XMEM_STATS_ENV, compute_console_working_set, compute_host_working_set,
    is_gpu_optimal, parse_stats_mode,
};
pub use victory_gpu::xmem_stats::WorkingSet;
use crate::{HleExport, HleModule, hle_export};

/// `VirtualFree`'s flag that joins adjacent placeholders into one (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

/// Live XMem allocation accounting for `VICTORY_XMEM_STATS=console`.
static ACCOUNTING: Accounting = Accounting::new();

/// Reporting mode for `XMemGetWorkingSetStatistics`, read once from
/// `VICTORY_XMEM_STATS` (default: host process commit).
pub(crate) fn stats_mode() -> StatsMode {
    static MODE: OnceLock<StatsMode> = OnceLock::new();
    *MODE.get_or_init(|| match parse_stats_mode(std::env::var_os(XMEM_STATS_ENV).as_deref()) {
        Ok(StatsMode::Console) => {
            let (gpu_opt, standard) = victory_gpu::console::current().title_memory();
            tracing::info!(
                title_limit_mb = (gpu_opt + standard) >> 20,
                gpu_optimal_limit_mb = gpu_opt >> 20,
                "XMemGetWorkingSetStatistics reports console-budgeted XMem accounting ({XMEM_STATS_ENV}=console)"
            );
            StatsMode::Console
        }
        Ok(StatsMode::Host) => StatsMode::Host,
        Err(value) => {
            tracing::warn!(
                value,
                "{XMEM_STATS_ENV} ignored: expected 'console' or 'host'; keeping host stats"
            );
            StatsMode::Host
        }
    })
}

/// Whether `VICTORY_XMEM_STATS=console` is enabled.
pub(crate) fn console_stats() -> bool {
    stats_mode() == StatsMode::Console
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (lowest, highest) = address_range(flags);
    let (asked_kind, asked_protect) = (kind, protect);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        },
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`victory_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: the title's own arguments, cleaned of console bits; the
    // parameter points at `requirements`, which outlives the call.
    let allocate = |parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            kind,
            protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        )
    };
    let mut at = allocate(&mut parameter);
    // A 32-bit request that found no room below 4 GiB: the guards there
    // make way for it.
    if at.is_null() && constrained && highest < FOUR_GIB {
        at = low_guards::retry(size, || allocate(&mut parameter));
    }
    if !at.is_null() {
        if console_stats() {
            let gpu_opt = is_gpu_optimal(flags);
            if !placeholder && kind & MEM_RESERVE != 0 {
                ACCOUNTING.record_reserve(at as usize, size, gpu_opt);
            }
            if kind & MEM_COMMIT != 0 {
                ACCOUNTING.record_commit(at as usize, size, gpu_opt);
            }
        }
        if kind & MEM_COMMIT != 0 {
            victory_gpu::title_pages_changed(at as usize, size);
        }
    }
    if base.is_null() {
        if placeholder && !at.is_null() {
            victory_gpu::title_memory_placeholder(at as usize, size);
        }
        // The census keeps what the title asked for (`VICTORY_CENSUS`).
        #[cfg(windows)]
        victory_gpu::title_memory_reserved(at as usize, size, asked_kind, flags, asked_protect);
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc"
        );
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    if console_stats() {
        ACCOUNTING.add_default_heap(layout.size());
    }
    victory_gpu::title_pages_changed(block as usize, layout.size());
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            if VirtualFree(address, 0, MEM_RELEASE) != 0 && console_stats() {
                ACCOUNTING.record_release(address as usize);
            }
            return;
        }
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        if console_stats() {
            ACCOUNTING.sub_default_heap(size);
        }
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

struct Section {
    handle: HANDLE,
    /// The section's whole range, mapped the first time one of its pages is
    /// written and kept until the section goes; `None` once the host has
    /// refused that mapping. See [`Section::persistent_ptr`].
    persistent: OnceLock<Option<MappedBase>>,
    /// The section's size in bytes.
    size: usize,
    /// Whether this physical allocation requested GPU-optimal memory.
    gpu_optimal: bool,
    /// One bit per 64 KiB page, set once committed through the persistent
    /// view. A saved call, not a guarantee: `commit` is idempotent, so the
    /// DirectStorage workers may write this concurrently and a lost race
    /// costs one redundant call. It records this view's own commits only;
    /// the temporary path's are not recorded, by design.
    committed: Box<[AtomicU64]>,
    /// Whether a warn has been said for a write that fell back to a
    /// temporary view, so a run with the switch on can tell which sections
    /// are really persistent.
    fallback_noted: OnceLock<()>,
    /// Bytes `[from, from + len)` of this section, from its start, that live
    /// persistent views hold. The section has one address, so two writers may
    /// share it only when their bytes do not touch; a claim that does is
    /// refused and the caller takes a temporary view instead.
    holding: Mutex<Vec<(usize, usize)>>,
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Section {
    fn new(handle: HANDLE, size: usize, pages: usize, gpu_optimal: bool) -> Section {
        Section {
            handle,
            persistent: OnceLock::new(),
            size,
            gpu_optimal,
            committed: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            fallback_noted: OnceLock::new(),
            holding: Mutex::new(Vec::new()),
        }
    }

    /// Claims bytes `[from, from + len)` of the section for one persistent
    /// view. False when a live one already holds bytes that touch: the
    /// section's mapping is a single address, so sharing it is sharing a
    /// borrow, and only writers whose bytes are disjoint may do that.
    fn hold(&self, from: usize, len: usize) -> bool {
        let mut holding = self.holding.lock().unwrap_or_else(|e| e.into_inner());
        if holding
            .iter()
            .any(|&(at, bytes)| from < at + bytes && at < from + len)
        {
            return false;
        }
        holding.push((from, len));
        true
    }

    /// Gives back what [`Section::hold`] claimed.
    fn let_go(&self, from: usize, len: usize) {
        let mut holding = self.holding.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(held) = holding.iter().position(|&held| held == (from, len)) {
            holding.swap_remove(held);
        }
    }

    /// Says once per section that a write fell back to a temporary view.
    /// Without it a run with the switch on cannot tell a section that
    /// persisted from one that did not, which is the evidence the switch
    /// becoming the default is supposed to rest on.
    fn note_fallback(&self) {
        if self.fallback_noted.set(()).is_ok() {
            tracing::warn!(
                size = self.size,
                "a commit through the persistent view failed; this section's pages keep a temporary view per write"
            );
        }
    }

    /// The section's whole range, mapped read-write once and kept. A write
    /// through it is a store; a view per write is a map, a commit and an
    /// unmap, and every unmap flushes every processor's TLB.
    ///
    /// `None` when the host refuses the mapping, which the title's largest
    /// allocation can provoke: it asks for 6.1 GiB at once, and this maps
    /// all of it. Callers then keep the temporary view per write.
    fn persistent_ptr(&self) -> Option<*mut u8> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        // SAFETY: our section, mapped read-write; `MappedBase` owns the view
        // and unmaps it when the section goes.
        let mapped = self.persistent.get_or_init(|| {
            let at = unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, 0) };
            if at.Value.is_null() {
                tracing::warn!(
                    size = self.size,
                    error = %std::io::Error::last_os_error(),
                    "mapping a physical-page section whole failed; its pages keep a temporary view per write"
                );
                return None;
            }
            Some(MappedBase(at.Value.cast()))
        });
        mapped.as_ref().map(|base| base.0)
    }

    /// Whether all of pages `[start, start + count)` are committed in the
    /// persistent view.
    fn committed_all(&self, start: usize, count: usize) -> bool {
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        (start..end).all(|page| {
            (self.committed[page / 64].load(Ordering::Relaxed) >> (page % 64)) & 1 != 0
        })
    }

    /// Records pages `[start, start + count)` as committed in the persistent
    /// view. A lost race only costs a call, so relaxed is enough.
    fn mark_committed(&self, start: usize, count: usize) {
        for page in start..start + count {
            self.committed[page / 64].fetch_or(1u64 << (page % 64), Ordering::Relaxed);
        }
    }

    /// Commits pages `[start_page, start_page + count)` of the persistent
    /// view at `base`. A page this view committed before costs no call at
    /// all, which is the point. False when the range leaves the section or
    /// the host refuses.
    ///
    /// The bounds check is a real guard, not a saved call: it is what keeps
    /// `committed_all`'s page arithmetic inside `committed`, and a
    /// zero-length range past the end is refused by it alone (pinned by
    /// `ensure_committed_refuses_ranges_outside_the_section`).
    ///
    /// The `committed_all` early return is the one surviving mutation: a
    /// saved call, not a guard, since `commit` over a committed page
    /// succeeds and changes nothing. Probe run 2026-11-25 — with the branch
    /// forced off, `cargo test -p victory-hle xmem::` still passes, so no
    /// test can see it, and its effect is measured by a run
    /// (`VICTORY_XMEM_PERSISTENT_VIEW=1`) rather than asserted by one. That
    /// choice is deliberate and recorded here.
    fn ensure_committed(&self, base: *mut u8, start_page: usize, count: usize) -> bool {
        let Some(end_page) = start_page.checked_add(count) else {
            return false;
        };
        if !end_page
            .checked_mul(PAGE)
            .is_some_and(|end| end <= self.size)
        {
            return false;
        }
        if self.committed_all(start_page, count) {
            return true;
        }
        // One commit for the whole range: pages committed before are left
        // as they are. A host at its commit limit is reported here and, if
        // the caller then retries on the temporary path, reported again by
        // that path's own `commit` -- two crash-log lines for one failure,
        // which is asked for rather than avoided: the retry is what gives
        // the caller the same answer it would have had before.
        // SAFETY: `[start_page, end_page)` lies inside the section's view.
        let at = unsafe { base.add(start_page * PAGE) };
        if !commit(at as usize, count * PAGE) {
            return false;
        }
        self.mark_committed(start_page, count);
        true
    }
}

/// The section's whole range, mapped once and unmapped when the section
/// goes rather than after every write.
struct MappedBase(*mut u8);

// SAFETY: a mapping may be written from any thread; its writers write bytes
// of their own, the rule a title's own views of the same pages follow.
unsafe impl Send for MappedBase {}
// SAFETY: as above.
unsafe impl Sync for MappedBase {}

impl Drop for MappedBase {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        // SAFETY: our view. Closing the section's handle first is safe: a
        // view keeps the section object alive on its own.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.0.cast(),
            });
        }
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

impl Slice {
    /// The key in `Physical::shown` of the page `k` pages after this one.
    fn key(&self, k: usize) -> (usize, usize) {
        (Arc::as_ptr(&self.section) as usize, self.index + k)
    }
}

#[derive(Default)]
struct Physical {
    next_page: usize,
    pages: HashMap<usize, Slice>,
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Where each page shows: by its section and its index there, the
    /// address of that page in every view that shows it now ([`shown_at`];
    /// as upstream's c75fdba keeps it). The title maps pages where the
    /// card reads them and has them filled afterwards by DirectStorage,
    /// which writes through views of our own.
    shown: HashMap<(usize, usize), Vec<usize>>,
}

/// The first page number given out; 0 stays unused.
const FIRST_PAGE: usize = 0x10_0000;
/// Numbers from here on do not survive the title's 21-bit `number >> 4`
/// ([`FRAMES`]).
const PAGE_LIMIT: usize = 1 << 25;

impl Physical {
    /// The first of `n` numbers, [`FRAMES`] apart, for new pages: after the
    /// last given while they fit the title's 21 bits (as before), then the
    /// lowest run of `n` freed ones. `None` if there is no such run.
    fn take(&mut self, n: usize) -> Option<usize> {
        let len = n.checked_mul(FRAMES)?;
        let end = self.next_page.checked_add(len);
        if let Some(end) = end.filter(|&end| end <= PAGE_LIMIT) {
            let first = self.next_page;
            self.next_page = end;
            return Some(first);
        }
        static REUSING: std::sync::Once = std::sync::Once::new();
        REUSING.call_once(|| {
            tracing::info!("page numbers reach the title's 21 bits: freed ones given again");
        });
        let mut used: Vec<usize> = self.pages.keys().copied().collect();
        used.sort_unstable();
        free_run(used, len)
    }
}

/// The lowest `start` from [`FIRST_PAGE`] where `len` (a multiple of
/// [`FRAMES`]) numbers up to [`PAGE_LIMIT`] are all outside `used`
/// (sorted).
fn free_run(used: impl IntoIterator<Item = usize>, len: usize) -> Option<usize> {
    let mut start = FIRST_PAGE;
    for at in used.into_iter().chain([PAGE_LIMIT]) {
        if at.checked_sub(start).is_some_and(|gap| gap >= len) {
            return Some(start);
        }
        start = start.max(at.checked_add(FRAMES)?);
    }
    None
}

static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles.
        next_page: FIRST_PAGE,
        ..Default::default()
    })
});

fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "XMemAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    victory_gpu::title_memory_section(handle as usize, size as u64, on_wine());
    let gpu_optimal = is_gpu_optimal(flags);
    let section = Arc::new(Section::new(handle, size, n, gpu_optimal));
    let mut physical = physical();
    let Some(first) = physical.take(n) else {
        drop(physical);
        // The title keeps 21 bits of a number (`FRAMES`).
        tracing::warn!(n, "XMemAllocatePhysicalPages: out of page numbers");
        // SAFETY: checked non-null. The section goes with `section`.
        unsafe { count.write(0) };
        return 0;
    };
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        let number = first + index * FRAMES;
        physical.pages.insert(number, slice);
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    drop(physical);
    if console_stats() {
        ACCOUNTING.add_physical_pages(n, gpu_optimal);
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let (mut freed_std, mut freed_gpu) = (0usize, 0usize);
    let mut physical = physical();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        if let Some(slice) = physical.pages.remove(&unsafe { *pages.add(i) }) {
            if slice.section.gpu_optimal {
                freed_gpu += 1;
            } else {
                freed_std += 1;
            }
        }
    }
    drop(physical);
    if console_stats() {
        ACCOUNTING.sub_physical_pages(freed_std, false);
        ACCOUNTING.sub_physical_pages(freed_gpu, true);
    }
    1
}

/// Parses `VICTORY_XMEM_PERSISTENT_VIEW`: off unless the value says yes, so
/// a run that sets nothing keeps the view per write. Opt-in while the
/// persistent path settles, because it maps each section whole and keeps
/// the mapping: 6.1 GiB of address space for the title's largest allocation.
pub(crate) fn parse_persistent_views(value: Option<&std::ffi::OsStr>) -> bool {
    let Some(value) = value else {
        return false;
    };
    let Some(text) = value.to_str() else {
        return false;
    };
    let trimmed = text.trim();
    trimmed == "1"
        || trimmed.eq_ignore_ascii_case("true")
        || trimmed.eq_ignore_ascii_case("yes")
        || trimmed.eq_ignore_ascii_case("on")
}

/// Whether pages are written through one persistent view per section
/// (`VICTORY_XMEM_PERSISTENT_VIEW=1`) instead of a view mapped, committed
/// and unmapped for every write.
pub(crate) fn persistent_views() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_persistent_views(std::env::var_os("VICTORY_XMEM_PERSISTENT_VIEW").as_deref())
    })
}

/// How a write reaches its pages: the process default ([`persistent_views`]),
/// or one forced. Tests force either, since the environment is read once per
/// process and cannot be set from a test.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mapping {
    Default,
    Persistent,
    Temporary,
}

impl Mapping {
    /// The view `n` slices of `slice` on are written through.
    fn view(self, slice: &Slice, n: usize) -> Option<View> {
        let mapping = match self {
            Mapping::Default if persistent_views() => Mapping::Persistent,
            Mapping::Default => Mapping::Temporary,
            forced => forced,
        };
        match mapping {
            // The temporary path is the one every run before the persistent
            // one used, so a host refusing either half of the persistent
            // path lands there rather than failing a write.
            Mapping::Persistent => View::persistent(slice, n).or_else(|| View::temporary(slice, n)),
            // `Default` was resolved above: both are the old path.
            Mapping::Temporary | Mapping::Default => View::temporary(slice, n),
        }
    }
}

/// A view of our own on consecutive slices of one section, committed and
/// writable.
enum View {
    /// Mapped for this write alone, unmapped when dropped.
    Temporary {
        at: MEMORY_MAPPED_VIEW_ADDRESS,
        len: usize,
    },
    /// The section's persistent view, at `slice`'s pages. Nothing is unmapped
    /// when this drops: the view belongs to the section and goes with it.
    Persistent {
        /// Keeps the section, and so the view, alive while the bytes are
        /// used, and gives the held bytes back when this drops.
        section: Arc<Section>,
        ptr: *mut u8,
        /// Bytes `[from, from + len)` of the section this view holds.
        from: usize,
        len: usize,
    },
}

impl View {
    /// Maps `n` slices from `slice` on for this write alone.
    fn temporary(slice: &Slice, n: usize) -> Option<View> {
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        let (offset, len) = ((slice.index * PAGE) as u64, n * PAGE);
        // SAFETY: slices of a section we own; the view is ours until dropped.
        let at = unsafe {
            MapViewOfFile(
                slice.section.handle,
                FILE_MAP_WRITE,
                (offset >> 32) as u32,
                offset as u32,
                len,
            )
        };
        if at.Value.is_null() {
            return None;
        }
        let view = View::Temporary { at, len };
        commit(at.Value as usize, len).then_some(view)
    }

    /// The section's persistent view over `n` slices from `slice` on, those
    /// pages committed; `None` when the host refuses either half, which
    /// leaves the caller on [`View::temporary`].
    fn persistent(slice: &Slice, n: usize) -> Option<View> {
        let base = slice.section.persistent_ptr()?;
        let len = n.checked_mul(PAGE)?;
        let from = slice.index * PAGE;
        // The section's one mapping is one address, so two writers may share
        // it only when their bytes do not touch. A claim that touches a live
        // one is refused, and the caller takes a temporary view: that has an
        // address of its own, so writers whose bytes really do overlap go
        // through two addresses and never through two slices at one.
        if !slice.section.hold(from, len) {
            return None;
        }
        if !slice.section.ensure_committed(base, slice.index, n) {
            slice.section.let_go(from, len);
            slice.section.note_fallback();
            return None;
        }
        // SAFETY: `ensure_committed` proved `[slice.index, slice.index + n)`
        // lies inside the section, so this is inside the section's view.
        let ptr = unsafe { base.add(from) };
        // Said once: whether the switch is really in effect is otherwise
        // invisible in a run, and the switch becoming the default rests on a
        // run that showed it working.
        static IN_USE: OnceLock<()> = OnceLock::new();
        if IN_USE.set(()).is_ok() {
            tracing::info!(
                "physical pages are written through one persistent view per section (VICTORY_XMEM_PERSISTENT_VIEW=1)"
            );
        }
        Some(View::Persistent {
            section: slice.section.clone(),
            ptr,
            from,
            len,
        })
    }

    /// Bytes `[from, from + len)` of this view, and nothing besides.
    ///
    /// The slice covers exactly what the caller writes. That is what lets two
    /// writers through the section's one persistent mapping coexist: their
    /// byte ranges do not overlap, so their slices are disjoint even when
    /// they lie in the same page, which a slice over the whole run would not
    /// give. Writes that really did overlap would still need an exclusion
    /// rule of their own; this only stops ranges that never touch from
    /// being made to share a borrow.
    fn bytes_at(&mut self, from: usize, len: usize) -> &mut [u8] {
        let (ptr, whole) = match self {
            View::Temporary { at, len } => (at.Value.cast::<u8>(), *len),
            View::Persistent { ptr, len, .. } => (*ptr, *len),
        };
        assert!(
            from.checked_add(len).is_some_and(|end| end <= whole),
            "view bytes {from}+{len} past a view of {whole}"
        );
        // SAFETY: the view holds `whole` committed read-write bytes, and
        // `[from, from + len)` lies inside them (`whole` is `n * PAGE`, a
        // multiple of the page, so the pointer stays in the view). For a
        // temporary view those bytes have an address of their own, so no
        // other borrow of them exists. For the persistent variant the
        // section's one mapping is shared, and two live `&mut` at one base
        // are kept apart twice over: each covers only its own writer's
        // bytes, and `Section::hold` refused the view outright if those
        // bytes touched another live one.
        unsafe { std::slice::from_raw_parts_mut(ptr.add(from), len) }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        match self {
            // Only a temporary view is ours to take away.
            View::Temporary { at, .. } => {
                use windows_sys::Win32::System::Memory::UnmapViewOfFile;
                // SAFETY: our view.
                unsafe { UnmapViewOfFile(*at) };
            }
            // The section's mapping stays; the bytes this view held do not.
            View::Persistent { section, from, len, .. } => section.let_go(*from, *len),
        }
    }
}

/// The pages behind bytes `[offset, offset + len)` of `pages` (64 KiB
/// each), as runs of consecutive slices of one section: each run's first
/// slice and its length in pages. One look at the page table, which the
/// title's own mapping calls share with every DirectStorage worker. `None`
/// if a page is unknown or `pages` ends early.
fn runs(pages: &[usize], offset: usize, len: usize) -> Option<Vec<(Slice, usize)>> {
    let end = offset.checked_add(len)?;
    let pages = pages.get(offset / PAGE..end.div_ceil(PAGE))?;
    let physical = physical();
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for page in pages {
        let slice = physical.pages.get(page)?;
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    Some(runs)
}

/// Whether every page under `[offset, offset + len)` is known (a write that
/// fails with them known is a host failure).
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    runs(pages, offset, len).is_some()
}

/// Copies `data` into physical pages, from `offset` bytes into the first,
/// whether or not they are mapped anywhere (DirectStorage destinations).
/// One view per run of consecutive pages, not one per page; with
/// `VICTORY_XMEM_PERSISTENT_VIEW` a run costs no view at all, and without
/// it each view is a map, a commit and an unmap (which flushes every core's
/// TLB). False if a page is unknown or the host fails.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    write_physical_with(Mapping::Default, pages, offset, data)
}

/// [`write_physical`] through the views `mapping` names, so tests reach
/// either path without the environment.
fn write_physical_with(mapping: Mapping, pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let Some(runs) = runs(pages, offset, data.len()) else {
        return false;
    };
    let (mut within, mut done) = (offset % PAGE, 0);
    for (slice, n) in &runs {
        let Some(mut view) = mapping.view(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        view.bytes_at(within, k).copy_from_slice(&data[done..done + k]);
        (within, done) = (0, done + k);
    }
    true
}

/// Bytes `[offset, offset + len)` of physical pages, writable in place
/// until dropped: DirectStorage decodes into it instead of a buffer it
/// would then copy.
pub(crate) struct PageWindow {
    view: View,
    within: usize,
    len: usize,
}

impl PageWindow {
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        self.view.bytes_at(within, len)
    }
}

/// A window on bytes `[offset, offset + len)` of `pages` when they are
/// consecutive pages of one allocation (how titles usually hand them out);
/// `None` otherwise (pages of several allocations, out of order, or
/// unknown, or a host failure), which `write_physical` then handles or
/// reports.
pub(crate) fn page_window(pages: &[usize], offset: usize, len: usize) -> Option<PageWindow> {
    page_window_with(Mapping::Default, pages, offset, len)
}

/// [`page_window`] through the views `mapping` names, so tests reach either
/// path without the environment.
fn page_window_with(
    mapping: Mapping,
    pages: &[usize],
    offset: usize,
    len: usize,
) -> Option<PageWindow> {
    let runs = runs(pages, offset, len)?;
    let [(slice, n)] = runs.as_slice() else {
        return None;
    };
    Some(PageWindow {
        view: mapping.view(slice, *n)?,
        within: offset % PAGE,
        len,
    })
}

/// The title addresses that show bytes `[offset, offset + len)` of `pages`
/// now, byte for byte, as runs (address, bytes) in address order: a write
/// to the pages through a view of our own ([`page_window`],
/// [`write_physical`]) lands there too, and nothing that watches those
/// addresses sees it (the GPU side's guards fault only on a write at the
/// guarded address itself). Empty if no view shows them. Byte for byte,
/// not by whole pages: the title packs several small textures into one
/// page and fills each with a request of its own.
pub(crate) fn shown_at(pages: &[usize], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let Some(end) = offset.checked_add(len) else {
        return Vec::new();
    };
    let first = offset / PAGE;
    let Some(touched) = pages.get(first..end.div_ceil(PAGE)) else {
        return Vec::new();
    };
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let physical = physical();
        for (i, page) in touched.iter().enumerate() {
            let Some(addresses) = physical.pages.get(page).and_then(|slice| physical.shown.get(&slice.key(0))) else {
                continue;
            };
            // The bytes of this page that the write covers.
            let lo = if i == 0 { offset % PAGE } else { 0 };
            let hi = (end - (first + i) * PAGE).min(PAGE);
            pieces.extend(addresses.iter().map(|&at| (at + lo, hi - lo)));
        }
    }
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// Bytes `[offset, offset + len)` of `pages` have been written through a
/// view of our own: the GPU side is told at every title address that
/// shows them (`victory_gpu::title_memory_written`; what it does with it
/// is `VICTORY_PAGE_WRITES`' to say, and it counts either way). Call when
/// the bytes are there, and without the page table's lock ([`shown_at`]
/// takes and leaves it).
pub(crate) fn pages_written(pages: &[usize], offset: usize, len: usize) {
    for (at, bytes) in shown_at(pages, offset, len) {
        victory_gpu::title_memory_written(at, bytes, true);
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    if n == 0 {
        return address;
    }
    let Some(total_len) = n.checked_mul(PAGE) else {
        return std::ptr::null_mut();
    };
    let base = address as usize;
    let out = {
        let mut physical = physical();
        // Until the pages are mapped again: `unmap` takes whole views away and
        // maps what stays of them again, and a mapped view is a reservation
        // until it is committed. A read of title memory in place must not fall
        // into that gap (`victory_gpu::title_memory_remapping`).
        let changing = victory_gpu::title_memory_remapping();
        changing.request(base, base.saturating_add(total_len), victory_gpu::REQUEST_XMEM);
        unmap(&mut physical, &changing, base, total_len);
        if pages.is_null() {
            address
        } else {
            // SAFETY: the title passes `n` page numbers.
            let pages = unsafe { std::slice::from_raw_parts(pages, n) };
            victory_gpu::framelog::add(victory_gpu::framelog::T::RemapPages, n as u64);
            let mut i = 0;
            let mut result = address;
            while i < n {
                let Some(first) = physical.pages.get(&pages[i]).cloned() else {
                    tracing::warn!(page = pages[i], "XMemMapPhysicalPages: unknown page");
                    result = std::ptr::null_mut();
                    break;
                };
                // One view per run of consecutive slices of one section.
                let run = 1 + pages[i + 1..]
                    .iter()
                    .zip(1..)
                    .take_while(|&(page, k)| {
                        physical.pages.get(page).is_some_and(|s| {
                            Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                        })
                    })
                    .count();
                let Some(at) = base.checked_add(i * PAGE) else {
                    result = std::ptr::null_mut();
                    break;
                };
                let mapped = if victory_gpu::remap_coalesce() {
                    map_run(&mut physical, at, run, first)
                } else {
                    map(&mut physical, at, run * PAGE, first)
                };
                if !mapped {
                    result = std::ptr::null_mut();
                    break;
                }
                i += run;
            }
            result
        }
    };
    maybe_log_remap_stats();
    out
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear). When remap coalescing is on
/// (default), takes the page table and remapping lock once for the batch and
/// coalesces consecutive addresses carrying consecutive slices of one section
/// (or consecutive unmaps). With `VICTORY_REMAP_COALESCE=0`, restores exact
/// per-page mapping via `XMemMapPhysicalPages(address, 1, page)`.
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    scatter_with(addresses, n, pages, victory_gpu::remap_coalesce())
}

fn scatter_with(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
    coalesce: bool,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    if n == 0 {
        return 1;
    }
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let addrs = unsafe { std::slice::from_raw_parts(addresses, n) };
    let page_nums = (!pages.is_null()).then(|| {
        // SAFETY: checked non-null.
        unsafe { std::slice::from_raw_parts(pages, n) }
    });
    if !coalesce {
        for i in 0..n {
            let page = match page_nums {
                Some(s) if s[i] != 0 => std::ptr::from_ref(&s[i]),
                _ => std::ptr::null(),
            };
            if XMemMapPhysicalPages(addrs[i], 1, page).is_null() {
                return 0;
            }
        }
        return 1;
    }
    let ok = {
        let mut physical = physical();
        let changing = victory_gpu::title_memory_remapping();
        let mut i = 0;
        let mut ok = true;
        while i < n {
            let base = addrs[i] as usize;
            let page_num = page_nums.map_or(0, |s| s[i]);
            if page_num == 0 {
                let mut run = 1;
                while i + run < n
                    && base.checked_add(run * PAGE) == Some(addrs[i + run] as usize)
                    && page_nums.is_none_or(|s| s[i + run] == 0)
                {
                    run += 1;
                }
                changing.request(base, base.saturating_add(run * PAGE), victory_gpu::REQUEST_XMEM);
                unmap(&mut physical, &changing, base, run * PAGE);
                i += run;
                continue;
            }
            let Some(first) = physical.pages.get(&page_num).cloned() else {
                changing.request(base, base.saturating_add(PAGE), victory_gpu::REQUEST_XMEM);
                unmap(&mut physical, &changing, base, PAGE);
                tracing::warn!(page = page_num, "XMemMapPhysicalPagesScatter: unknown page");
                ok = false;
                break;
            };
            let mut run = 1;
            while i + run < n
                && base.checked_add(run * PAGE) == Some(addrs[i + run] as usize)
                && page_nums.is_some_and(|s| {
                    let next = s[i + run];
                    next != 0
                        && physical.pages.get(&next).is_some_and(|slice| {
                            Arc::ptr_eq(&slice.section, &first.section)
                                && slice.index == first.index + run
                        })
                })
            {
                run += 1;
            }
            changing.request(base, base.saturating_add(run * PAGE), victory_gpu::REQUEST_XMEM);
            unmap(&mut physical, &changing, base, run * PAGE);
            victory_gpu::framelog::add(victory_gpu::framelog::T::RemapPages, run as u64);
            if !map_run(&mut physical, base, run, first) {
                ok = false;
                break;
            }
            i += run;
        }
        ok
    };
    maybe_log_remap_stats();
    ok.into()
}

/// The physical slice shown at virtual address `at`, if mapped in `physical.views`.
fn slice_at(physical: &Physical, at: usize) -> Option<Slice> {
    physical
        .views
        .range(..=at)
        .next_back()
        .filter(|(base, (size, _))| at < *base + size)
        .map(|(base, (_, s))| Slice {
            index: s.index + (at - base) / PAGE,
            section: s.section.clone(),
        })
}

/// Length (in pages) of the contiguous run starting at page `i` of `pages`
/// where `lookup(k)` returns `Some((section_id, slice_index))` with the same
/// section and `slice_index == first_index + (k - i)`.
///
/// Returns `0` when page `i` is unmapped (`lookup(i)` is `None`). Splits on
/// section boundaries, non-consecutive slice indices, unmapped pages, and
/// (when `overlap` is true) every single page so each lookup observes pages
/// mapped earlier in the same call.
fn consecutive_run_len(
    pages: usize,
    i: usize,
    overlap: bool,
    mut lookup: impl FnMut(usize) -> Option<(usize, usize)>,
) -> usize {
    let Some((section, first_index)) = lookup(i) else {
        return 0;
    };
    let mut run = 1;
    while !overlap && i + run < pages {
        let Some((next_section, next_index)) = lookup(i + run) else {
            break;
        };
        if next_section != section || next_index != first_index + run {
            break;
        }
        run += 1;
    }
    run
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`victory_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Runs of consecutive slices of one section are mapped as one view
/// (after coalescing adjacent placeholders when needed); splits across section
/// boundaries, unmapped source pages, and overlapping ranges. Returns false if
/// any source page is not mapped physical memory or a host mapping fails.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    map_alias_with(to, from, len, victory_gpu::remap_coalesce())
}

fn map_alias_with(to: u64, from: u64, len: u64, coalesce: bool) -> bool {
    let (to, from, len) = (to as usize, from as usize, len as usize);
    if len == 0 {
        return true;
    }
    let pages = len.div_ceil(PAGE);
    let Some(total_len) = pages.checked_mul(PAGE) else {
        return false;
    };
    let ok = {
        let mut physical = physical();
        // As in `XMemMapPhysicalPages`: no read in place meets the gap.
        let changing = victory_gpu::title_memory_remapping();
        changing.request(to, to.saturating_add(total_len), victory_gpu::REQUEST_ALIAS);
        unmap(&mut physical, &changing, to, total_len);
        if from == 0 {
            true
        } else {
            victory_gpu::framelog::add(victory_gpu::framelog::T::RemapPages, pages as u64);
            // Where the two ranges overlap (or when `VICTORY_REMAP_COALESCE=0`),
            // map strictly page by page.
            let overlap =
                from < to.saturating_add(total_len) && to < from.saturating_add(total_len);
            let page_by_page = !coalesce || overlap;
            let mut ok = true;
            let mut i = 0;
            while i < pages {
                let run = consecutive_run_len(pages, i, page_by_page, |k| {
                    let at = from.checked_add(k * PAGE)?;
                    slice_at(&physical, at).map(|s| (Arc::as_ptr(&s.section) as usize, s.index))
                });
                if run == 0 {
                    // Source page `i` is unmapped: leave destination page `i`
                    // unmapped (already unmapped above), mark failure, and
                    // continue mapping any later valid runs in the request.
                    ok = false;
                    i += 1;
                    continue;
                }
                let Some(src_at) = from.checked_add(i * PAGE) else {
                    ok = false;
                    break;
                };
                let Some(first) = slice_at(&physical, src_at) else {
                    ok = false;
                    i += 1;
                    continue;
                };
                let Some(at) = to.checked_add(i * PAGE) else {
                    ok = false;
                    break;
                };
                if !map_run(&mut physical, at, run, first) {
                    ok = false;
                }
                i += run;
            }
            ok
        }
    };
    maybe_log_remap_stats();
    ok
}

/// Outcome of a single host view-mapping attempt ([`map_logged`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum MapAttempt {
    Mapped,
    /// `MapViewOfFile3` itself failed (e.g. placeholder layout mismatch).
    MapFailed,
    /// `MapViewOfFile3` succeeded, then `commit` failed (host out of commit).
    CommitFailed,
}

/// Maps `run` consecutive slices starting at `first` over
/// `[at, at + run * PAGE)`, which must hold placeholders (after [`unmap`]).
/// When `run > 1`, tries to map the whole run as one view (joining adjacent
/// placeholders with `MEM_COALESCE_PLACEHOLDERS` when needed), falling back
/// page by page if the host refuses.
fn map_run(physical: &mut Physical, at: usize, run: usize, first: Slice) -> bool {
    debug_assert!(run > 0);
    if run == 1 {
        return map(physical, at, PAGE, first);
    }
    let Some(len) = run.checked_mul(PAGE) else {
        return false;
    };
    // Path 1: `[at, at + len)` is made of exact adjacent placeholders (such as
    // per-page placeholders left by `unmap`). Coalesce them into one; if that
    // succeeds, skip the redundant placeholder split inside `map_logged`.
    // SAFETY: acts only on placeholders; fails harmlessly unless `[at, at + len)`
    // matches whole adjacent placeholders of one reservation.
    let coalesced = unsafe {
        VirtualFree(
            at as *mut c_void,
            len,
            MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
        )
    } != 0;
    if coalesced {
        victory_gpu::framelog::add(victory_gpu::framelog::T::RemapCoalesceOk, 1);
        match map_logged(physical, at, len, first.clone(), false, false) {
            MapAttempt::Mapped => {
                victory_gpu::framelog::add(victory_gpu::framelog::T::RemapRuns, 1);
                return true;
            }
            MapAttempt::CommitFailed => return false,
            MapAttempt::MapFailed => {}
        }
    } else {
        // Path 2: `[at, at + len)` already lies inside a single placeholder
        // (exact or part of a larger reservation). Split it out and map it.
        match map_logged(physical, at, len, first.clone(), false, true) {
            MapAttempt::Mapped => {
                victory_gpu::framelog::add(victory_gpu::framelog::T::RemapRuns, 1);
                return true;
            }
            MapAttempt::CommitFailed => return false,
            MapAttempt::MapFailed => {}
        }
        // Path 3: mixed mapped + unmapped placeholders where the first or last
        // placeholder extended past `[at, at + len)`. Isolate the two end pages
        // so both endpoints sit on placeholder boundaries, then retry coalesce.
        // SAFETY: `MEM_PRESERVE_PLACEHOLDER` acts only on placeholders and
        // fails harmlessly if a page is already an exact placeholder.
        unsafe {
            VirtualFree(
                at as *mut c_void,
                PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
            VirtualFree(
                (at + len - PAGE) as *mut c_void,
                PAGE,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
        }
        // SAFETY: as above.
        let coalesced_after_split = unsafe {
            VirtualFree(
                at as *mut c_void,
                len,
                MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS,
            )
        } != 0;
        if coalesced_after_split {
            victory_gpu::framelog::add(victory_gpu::framelog::T::RemapCoalesceOk, 1);
            match map_logged(physical, at, len, first.clone(), false, false) {
                MapAttempt::Mapped => {
                    victory_gpu::framelog::add(victory_gpu::framelog::T::RemapRuns, 1);
                    return true;
                }
                MapAttempt::CommitFailed => return false,
                MapAttempt::MapFailed => {}
            }
        } else {
            victory_gpu::framelog::add(victory_gpu::framelog::T::RemapCoalesceFail, 1);
        }
    }
    // Fallback: map page by page (e.g. across two separate reservations, or if
    // the host refused placeholder coalescing).
    victory_gpu::framelog::add(victory_gpu::framelog::T::RemapRunFallbacks, 1);
    let mut ok = true;
    for k in 0..run {
        let slice = Slice {
            index: first.index + k,
            section: first.section.clone(),
        };
        if !map(physical, at + k * PAGE, PAGE, slice) {
            ok = false;
        }
    }
    ok
}

/// Logs one periodic `INFO` line (at most every 5 seconds while remaps are
/// active) reporting remap calls requested vs host map calls made, so trials
/// can verify the coalescing ratio even without `VICTORY_FRAME_LOG=1`.
/// Must be called without holding `PHYSICAL` or `MAPPING`.
fn maybe_log_remap_stats() {
    use victory_gpu::framelog::{T, get};
    const INTERVAL_MS: u64 = 5_000;
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static PREV: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
    static LOGGED_RETRIES: AtomicU64 = AtomicU64::new(0);
    static LOGGED_DETAILS: AtomicUsize = AtomicUsize::new(0);

    // Each of the first retries on its own (`watch::RETRY_DETAILS`): a
    // retry on a page the title asked to change is the title reading memory
    // it is giving up (its race); one on a survivor of our coalesced views
    // is our gap, and the page keeps its contents. Compare `address` with
    // the registers of a later crash.
    let from = LOGGED_DETAILS.load(Ordering::Relaxed);
    let details = victory_gpu::remap_retry_details(from);
    if !details.is_empty()
        && LOGGED_DETAILS
            .compare_exchange(from, from + details.len(), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        for (k, d) in details.iter().enumerate() {
            tracing::info!(
                n = from + k + 1,
                address = format_args!("{:#x}", d.address),
                rip = format_args!("{:#x}", d.rip),
                thread = d.thread,
                access = if d.access == 1 { "write" } else { "read" },
                waited = d.waited,
                page = match d.requested {
                    victory_gpu::REQUEST_XMEM => "title remap (xmem)",
                    victory_gpu::REQUEST_ALIAS => "page mapping (gpu queue)",
                    _ => "survivor of our view",
                },
                "watch: VEH remap retry"
            );
        }
    }

    // Log VEH remap-race retries outside the VEH and outside all remap locks:
    // immediately on the first retry and then on powers of two (plus in the
    // 5-second summary below).
    let retries = victory_gpu::remap_retry_stats();
    let seen = LOGGED_RETRIES.load(Ordering::Relaxed);
    if retries.total > seen {
        let should_log = seen == 0 || retries.total >= seen.saturating_mul(2);
        if should_log
            && LOGGED_RETRIES
                .compare_exchange(seen, retries.total, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            tracing::info!(
                total = retries.total,
                waited = retries.waited,
                already_committed = retries.already_committed,
                reads = retries.reads,
                writes = retries.writes,
                last_address = format_args!("{:#x}", retries.last_address),
                last_access = if retries.last_access == 1 { "write" } else { "read" },
                "watch: VEH retried transient MEM_RESERVE access violation during xmem remap"
            );
        }
    }

    let now = EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let last = LAST_MS.load(Ordering::Relaxed);
    if now < last.saturating_add(INTERVAL_MS) {
        return;
    }
    if LAST_MS
        .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let cur = [
        get(T::RemapBatchOps),
        get(T::RemapBatchCalls),
        get(T::RemapPages),
        get(T::RemapHostMaps),
        get(T::RemapHostUnmaps),
        get(T::RemapRuns),
        get(T::RemapRunFallbacks),
        get(T::RemapCoalesceOk),
        get(T::RemapCoalesceFail),
        retries.total,
    ];
    let mut d = [0u64; 10];
    for i in 0..10 {
        let prev = PREV[i].swap(cur[i], Ordering::Relaxed);
        d[i] = cur[i].saturating_sub(prev);
    }
    if d[0] == 0 && d[2] == 0 && d[3] == 0 && d[4] == 0 && d[9] == 0 {
        return;
    }
    let ratio = |num: u64, den: u64| if den > 0 { num as f64 / den as f64 } else { 0.0 };
    tracing::info!(
        "xmem remap coalescing ({:.1}s): batch_ops {}->{} ({:.2}x), pages {} -> {} host maps ({:.2}x), {} unmaps, runs {} ok / {} fallback (coalesce {} ok / {} fail), veh_retries {} | total: batch {}->{}, pages {}->{} ({:.2}x), runs {} ok / {} fb, veh_retries {}",
        (now - last) as f64 / 1000.0,
        d[0],
        d[1],
        ratio(d[0], d[1]),
        d[2],
        d[3],
        ratio(d[2], d[3]),
        d[4],
        d[5],
        d[6],
        d[7],
        d[8],
        d[9],
        cur[0],
        cur[1],
        cur[2],
        cur[3],
        ratio(cur[2], cur[3]),
        cur[5],
        cur[6],
        cur[9],
    );
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder.
fn map(physical: &mut Physical, base: usize, len: usize, slice: Slice) -> bool {
    map_logged(physical, base, len, slice, true, true) == MapAttempt::Mapped
}

fn map_logged(
    physical: &mut Physical,
    base: usize,
    len: usize,
    slice: Slice,
    log: bool,
    split: bool,
) -> MapAttempt {
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder), then maps the section
    // there; both act only on placeholders.
    let view = unsafe {
        if split {
            VirtualFree(
                base as *mut c_void,
                len,
                MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            );
        }
        victory_gpu::framelog::add(victory_gpu::framelog::T::RemapHostMaps, 1);
        MapViewOfFile3(
            slice.section.handle,
            GetCurrentProcess(),
            base as *const c_void,
            (slice.index * PAGE) as u64,
            len,
            MEM_REPLACE_PLACEHOLDER,
            PAGE_READWRITE,
            std::ptr::null_mut(),
            0,
        )
    };
    if view.Value as usize != base {
        if log {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "mapping physical pages failed (not a placeholder?)"
            );
        }
        return MapAttempt::MapFailed;
    }
    if !commit(base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        victory_gpu::framelog::add(victory_gpu::framelog::T::RemapHostUnmaps, 1);
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return MapAttempt::CommitFailed;
    }
    // New contents, read-write: the GPU side's copies no longer guard it.
    victory_gpu::title_memory_remapped(base, len);
    // What the range shows now, for the GPU side's in-place census.
    victory_gpu::title_memory_view(
        base,
        len,
        slice.section.handle as usize,
        (slice.index * PAGE) as u64,
    );
    for k in 0..len.div_ceil(PAGE) {
        physical.shown.entry(slice.key(k)).or_default().push(base + k * PAGE);
    }
    physical.views.insert(base, (len, slice));
    MapAttempt::Mapped
}

/// Commits the section pages a view shows (once per page, whichever view).
fn commit(base: usize, len: usize) -> bool {
    if on_wine() {
        return true; // sections are committed whole there
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
        return true;
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(ERROR_COMMITMENT_LIMIT as i32) {
        victory_loader::log_crash(&commit_limit_message(len, &error, system_commit().as_ref()));
    } else {
        tracing::warn!(len, %error, "committing physical pages failed");
    }
    false
}

/// Reports to `crashes.log` that the host allocator refused `len_bytes` of
/// APU heap memory. There is no Windows error code to give: `std::alloc`
/// allocates with `HeapAlloc`, which does not set one when it fails.
pub(crate) fn report_allocator_refusal(len_bytes: usize) {
    victory_loader::log_crash(&allocator_refusal_message(
        len_bytes,
        system_commit().as_ref(),
    ));
}

/// The system commit, if Windows reports it.
fn system_commit() -> Option<PERFORMANCE_INFORMATION> {
    let mut info = PERFORMANCE_INFORMATION {
        cb: size_of::<PERFORMANCE_INFORMATION>() as u32,
        ..Default::default()
    };
    // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
    (unsafe { K32GetPerformanceInfo(&mut info, info.cb) } != 0).then_some(info)
}

fn commit_limit_message(
    len: usize,
    error: &std::io::Error,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    refusal_message(
        format_args!(
            "Windows commit limit reached while committing {len} bytes of physical pages: {error}"
        ),
        info,
    )
}

fn allocator_refusal_message(len_bytes: usize, info: Option<&PERFORMANCE_INFORMATION>) -> String {
    refusal_message(
        format_args!("the host allocator refused {len_bytes} bytes of APU heap memory"),
        info,
    )
}

/// What the host refused, then the system commit and what the user can do.
fn refusal_message(
    refusal: std::fmt::Arguments<'_>,
    info: Option<&PERFORMANCE_INFORMATION>,
) -> String {
    let mut message = format!("VIctory: {refusal}.\n");
    if let Some(info) = info {
        use std::fmt::Write;

        let committed = info.CommitTotal * info.PageSize / MIB;
        let limit = info.CommitLimit * info.PageSize / MIB;
        let _ = writeln!(
            message,
            "System commit: {committed} MiB of {limit} MiB in use."
        );
    }
    message.push_str(
        "Close other applications or increase the Windows paging file size, then retry.\n",
    );
    message
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it.
fn unmap(
    physical: &mut Physical,
    changing: &victory_gpu::Remapping,
    base: usize,
    len: usize,
) {
    // No bytes: no view to return. The search below would still find the
    // view holding `base` and cut it in two there, and its range of views
    // starting inside would run backwards (which `BTreeMap` panics on).
    if len == 0 {
        return;
    }
    let end = base + len;
    // Views do not overlap: the one holding `base`, then those starting
    // inside (the GPU's page mappings make one view per page).
    let first = physical
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(physical.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = physical.views.remove(&at) else {
            continue;
        };
        // Cover the entire host view (including surviving prefix/suffix
        // neighbours) before `UnmapViewOfFile2` turns it into MEM_RESERVE.
        changing.cover(at, at.saturating_add(size));
        for k in 0..size.div_ceil(PAGE) {
            let key = slice.key(k);
            if let Some(addresses) = physical.shown.get_mut(&key) {
                addresses.retain(|&a| a != at + k * PAGE);
                if addresses.is_empty() {
                    physical.shown.remove(&key);
                }
            }
        }
        victory_gpu::title_memory_remapped(at, size);
        // SAFETY: a view we mapped; it becomes a placeholder again.
        victory_gpu::framelog::add(victory_gpu::framelog::T::RemapHostUnmaps, 1);
        unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: at as *mut c_void,
                },
                MEM_PRESERVE_PLACEHOLDER,
            )
        };
        if at < base {
            map(physical, at, base - at, slice.clone());
        }
        if at + size > end {
            let index = slice.index + (end - at) / PAGE;
            map(physical, end, at + size - end, Slice { index, ..slice });
        }
    }
}

/// The title's budget and memory usage. No tools memory: a retail console.
///
/// With `VICTORY_XMEM_STATS=console`, reports live XMem allocations (committed
/// virtual regions, physical pages, and default heap blocks) split by
/// GPU-optimal vs standard bandwidth class and clamped within the console
/// budget so `title_limit - title_used` never underflows. Otherwise keeps the
/// legacy host `PagefileUsage` reporting.
pub extern "system" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let budget = victory_gpu::console::current().title_memory();
    let transferred = TRANSFERRED.load(Ordering::Relaxed);
    let mode = stats_mode();
    let stats = match mode {
        StatsMode::Console => compute_console_working_set(budget, transferred, ACCOUNTING.snapshot()),
        StatsMode::Host => {
            let mut counters = PROCESS_MEMORY_COUNTERS {
                cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            // SAFETY: our own process and a sized structure.
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
            compute_host_working_set(budget, transferred, counters.PagefileUsage)
        }
    };
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::info!(
            asked = asked + 1,
            mode = match mode {
                StatsMode::Console => "console",
                StatsMode::Host => "host",
            },
            which = format_args!("{_which:#x}"),
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            gpu_opt_limit_mb = stats.gpu_optimal_limit >> 20,
            gpu_opt_used_mb = stats.gpu_optimal_used >> 20,
            phys_pages = stats.physical_pages,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
#[allow(deprecated)] // fetch_update: its new name, try_update, may be newer than the pinned toolchain
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "XMemTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = victory_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// The title's `VirtualAlloc`: the host's, tracked in [`ACCOUNTING`] and
/// reported to the GPU side (`victory_gpu::title_pages_changed`) when enabled.
extern "system" fn title_virtual_alloc(
    base: *const c_void,
    size: usize,
    kind: u32,
    protect: u32,
) -> *mut c_void {
    // SAFETY: the title's own arguments, passed through.
    let at = unsafe { VirtualAlloc(base, size, kind, protect) };
    if !at.is_null() {
        if console_stats() {
            if kind & MEM_RESERVE != 0 {
                ACCOUNTING.record_reserve(at as usize, size, false);
            }
            if kind & MEM_COMMIT != 0 {
                ACCOUNTING.record_commit(at as usize, size, false);
            }
        }
        if kind & MEM_COMMIT != 0 && victory_gpu::title_pages_told() {
            victory_gpu::title_pages_changed(at as usize, size);
        }
    }
    at
}

/// The title's `VirtualFree` (bound only when `VICTORY_XMEM_STATS=console`):
/// forwards to the host and subtracts released/decommitted XMem regions from
/// [`ACCOUNTING`].
extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    // SAFETY: the title's own arguments, passed through.
    let ok = unsafe { VirtualFree(address, size, kind) };
    if ok != 0 && !address.is_null() {
        if kind == MEM_RELEASE {
            ACCOUNTING.record_release(address as usize);
        } else if kind & MEM_DECOMMIT != 0 {
            ACCOUNTING.record_decommit(address as usize, size);
        }
    }
    ok
}

/// The host memory calls we stand in front of when the GPU side wants to be
/// told of commits (`victory_gpu::title_pages_told`) or when
/// `VICTORY_XMEM_STATS=console` tracks title `VirtualFree` calls: the title
/// imports them from `api-ms-win-core-memory-l1-1-0.dll`.
pub(crate) fn host_memory_module() -> HleModule {
    let mut exports = vec![HleExport {
        name: "VirtualAlloc",
        address: title_virtual_alloc as *const () as usize,
    }];
    if console_stats() {
        exports.push(HleExport {
            name: "VirtualFree",
            address: title_virtual_free as *const () as usize,
        });
    }
    HleModule {
        name: "host memory",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(address: *const c_void) -> BasicInformation {
        // SAFETY: plain data; zero is a valid value.
        let mut info: BasicInformation = unsafe { std::mem::zeroed() };
        // SAFETY: a pseudo handle needs no closing.
        let process = unsafe { GetCurrentProcess() };
        assert_eq!(XMemVirtualQuery(process, address, &mut info), 1);
        info
    }

    #[test]
    fn alloc_honours_alignment_and_frees() {
        for (field, align) in [(0, 16), (4, 16), (0xc, 4096), (0x10, 64 * 1024)] {
            let attributes = field << ALIGNMENT_SHIFT | 1 << 29; // a graphics type
            let p = XMemAlloc(100, attributes);
            assert!(!p.is_null());
            assert_eq!(p as usize % align, 0, "field {field:#x}");
            // SAFETY: 100 bytes were allocated.
            unsafe { p.cast::<u8>().write_bytes(0xab, 100) };
            XMemFree(p, attributes);
        }
        let p = XMemAlloc(4096, ALLOC_32BIT);
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        XMemFree(p, ALLOC_32BIT);
    }

    #[test]
    fn virtual_alloc_meets_console_constraints() {
        const GPU_READ_WRITE: u32 = 0x2000;
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            4 * MIB,
            PAGES_2M | MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | 7 << 12, // 40-bit addresses
            PAGE_READWRITE | GPU_READ_WRITE,
        );
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
        assert!((p as usize) < 1 << 40);
        let info = query(p);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.host.Protect, PAGE_READWRITE);
        assert_eq!(info.flags & GRAPHICS, GRAPHICS);
        // Write-watched, for the GPU side's copies.
        let (mut found, mut count, mut granularity) = ([0usize; 4], 4, 0);
        // SAFETY: room for `count` addresses.
        let watched = unsafe {
            windows_sys::Win32::System::Memory::GetWriteWatch(
                0,
                p,
                4 * MIB,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        };
        assert_eq!(watched, 0);
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
        assert_eq!(query(p).flags, 0);
        // No address field: above the 32-bit range and below 2^40, where
        // the console keeps it.
        let p = XMemVirtualAlloc(
            std::ptr::null_mut(),
            16 << 30,
            MEM_RESERVE,
            GRAPHICS,
            PAGE_NOACCESS,
        );
        assert!(!p.is_null() && (p as usize) >= 1 << 32, "{p:p}");
        assert!((p as usize) + (16 << 30) <= 1 << 40, "{p:p}");
        // SAFETY: our own reservation.
        assert_ne!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 0);
    }

    #[test]
    fn transfers_shrink_the_title_budget() {
        let mut before = WorkingSet::default();
        assert_eq!(XMemGetWorkingSetStatistics(0x2000_0001, &mut before), 1);
        assert!(before.title_used > 0);
        assert_eq!(XMemTransferMemory(0, 128 * MIB - 1), 1);
        assert_eq!(XMemTransferMemory(2, MIB), 0, "no tools memory");
        let standard = victory_gpu::console::current().title_memory().1;
        assert_eq!(XMemTransferMemory(0, standard), 0, "over budget");
        let mut after = WorkingSet::default();
        XMemGetWorkingSetStatistics(0x2000_0001, &mut after);
        assert_eq!(before.title_limit - after.title_limit, 128 * MIB);
    }

    #[test]
    fn statistics_have_the_console_layout() {
        assert_eq!(size_of::<WorkingSet>(), 0x50);
        assert_eq!(size_of::<BasicInformation>(), 0x40);
        assert_eq!(std::mem::offset_of!(WorkingSet, gpu_optimal_limit), 0x28);
    }

    #[test]
    fn commit_limit_report_includes_request_and_system_commit() {
        let error = std::io::Error::from_raw_os_error(ERROR_COMMITMENT_LIMIT as i32);
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = commit_limit_message(4 * MIB, &error, Some(&info));
        assert!(report.contains("4194304 bytes"));
        assert!(report.contains("2 MiB of 3 MiB in use"));
        let fallback = commit_limit_message(4 * MIB, &error, None);
        for report in [&report, &fallback] {
            assert!(report.contains("os error 1455"));
            assert!(report.contains("Windows paging file size"));
        }
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn allocator_refusal_report_names_apu_heap_and_system_commit() {
        let info = PERFORMANCE_INFORMATION {
            CommitTotal: 512,
            CommitLimit: 768,
            PageSize: 4096,
            ..Default::default()
        };
        let report = allocator_refusal_message(4 * MIB, Some(&info));
        assert!(report.contains("host allocator refused 4194304 bytes of APU heap memory"));
        assert!(report.contains("System commit: 2 MiB of 3 MiB in use"));
        assert!(report.contains("Windows paging file size"));
        let fallback = allocator_refusal_message(4 * MIB, None);
        assert!(fallback.contains("4194304 bytes of APU heap memory"));
        assert!(!fallback.contains("System commit:"));
    }

    #[test]
    fn page_numbers_freed_are_given_again_past_the_title_s_21_bits() {
        let mut table = Physical {
            next_page: PAGE_LIMIT - 2 * FRAMES,
            ..Default::default()
        };
        // The last numbers that fit, as before.
        assert_eq!(table.take(2), Some(PAGE_LIMIT - 2 * FRAMES));
        assert_eq!(table.next_page, PAGE_LIMIT);
        // Then the lowest free run, still packed into 21 bits.
        assert_eq!(table.take(3), Some(FIRST_PAGE));
        assert_eq!(table.take(usize::MAX), None);
        let f = |k: usize| FIRST_PAGE + k * FRAMES;
        assert_eq!(free_run([f(0), f(1), f(3)], FRAMES), Some(f(2)));
        assert_eq!(free_run([f(0), f(1), f(3)], 2 * FRAMES), Some(f(4)));
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE), Some(FIRST_PAGE));
        assert_eq!(free_run([f(0)], PAGE_LIMIT - FIRST_PAGE), None);
        assert_eq!(free_run([], PAGE_LIMIT - FIRST_PAGE + FRAMES), None);
        let p = free_run([PAGE_LIMIT - FRAMES], FRAMES).unwrap();
        assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
    }

    #[test]
    fn physical_pages_map_alias_and_unmap() {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        // Packed into 21 bits as `number >> 4`, as the title keeps them.
        for p in pages {
            assert_eq!((p >> 4 & 0x1f_ffff) << 4, p);
        }
        // Reservations of 64 KiB pages, as titles make them for mapping.
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);

        // The same page at a second address shows the same bytes.
        assert_eq!(
            XMemMapPhysicalPages(at(b, 1), 1, pages[2..].as_ptr()),
            at(b, 1)
        );
        // SAFETY: both pages are mapped read-write.
        unsafe {
            at(a, 2).cast::<u8>().write(7);
            assert_eq!(at(b, 1).cast::<u8>().read(), 7);
            a.cast::<u8>().write(1);
        }
        // Writes into pages (DirectStorage's) show through their views.
        assert!(write_physical(&pages[2..], 1, &[9]));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { at(b, 1).cast::<u8>().add(1).read() }, 9);

        // Unmapping the middle page keeps its neighbours.
        assert_eq!(
            XMemMapPhysicalPages(at(a, 1), 1, std::ptr::null()),
            at(a, 1)
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(at(a, 2)).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(a, 2).cast::<u8>().read() }, 7);

        // A scattered page lands in the hole.
        let addresses = [at(a, 1)];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, pages.as_ptr()),
            1
        );
        // SAFETY: page 0 is now mapped at both `a` and `a + PAGE`.
        assert_eq!(unsafe { at(a, 1).cast::<u8>().read() }, 1);
        // Page number 0 unmaps.
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 1, [0usize].as_ptr()),
            1
        );
        assert_eq!(query(at(a, 1)).host.State, MEM_RESERVE);
        // The GPU's page-mapping copy: what `a + 2 pages` shows, at `b`.
        assert!(map_alias(b as u64, at(a, 2) as u64, PAGE as u64));
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().read() }, 7);
        assert!(map_alias(b as u64, 0, PAGE as u64));
        assert_eq!(query(b).host.State, MEM_RESERVE);
        assert!(!map_alias(b as u64, at(a, 1) as u64, PAGE as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        assert_eq!(XMemIsToolsMemAvailable(), 0);
    }

    #[test]
    fn consecutive_run_len_splits_on_section_gap_unmapped_and_overlap() {
        // Two sections (1 and 2), an unmapped hole, non-consecutive indices,
        // and duplicate slice indices.
        let slices: &[Option<(usize, usize)>] = &[
            Some((1, 0)), // 0: sec 1 [0, 1] -> run of 2
            Some((1, 1)), // 1
            Some((2, 2)), // 2: section boundary even though index continues (2) -> run of 2
            Some((2, 3)), // 3
            None,         // 4: unmapped page -> 0
            Some((2, 5)), // 5: single page before non-consecutive jump -> run of 1
            Some((2, 7)), // 6: gap -> run of 1
            Some((2, 7)), // 7: duplicate same page -> run of 1
            Some((2, 6)), // 8: descending -> run of 1
        ];
        let collect_runs = |overlap: bool| {
            let mut out = Vec::new();
            let mut i = 0;
            while i < slices.len() {
                let run = consecutive_run_len(slices.len(), i, overlap, |k| slices[k]);
                out.push((i, run));
                i += run.max(1);
            }
            out
        };
        assert_eq!(
            collect_runs(false),
            vec![(0, 2), (2, 2), (4, 0), (5, 1), (6, 1), (7, 1), (8, 1)]
        );
        // Overlap forces 1 page per run (and still 0 for unmapped).
        assert_eq!(
            collect_runs(true),
            vec![
                (0, 1),
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 0),
                (5, 1),
                (6, 1),
                (7, 1),
                (8, 1),
            ]
        );
    }

    /// The GPU's page-mapping copy over a range that holds a view per page
    /// (how it leaves one): the pages are mapped as one view, and every
    /// address shows the page it should.
    #[test]
    fn a_page_mapping_copy_maps_a_run_as_one_view() {
        const N: usize = 4;
        let pages = allocate(N);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                N * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (a, b) = (reserve(), reserve());
        assert!(!a.is_null() && !b.is_null());
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, N, pages.as_ptr()), a);
        for k in 0..N {
            // SAFETY: mapped read-write.
            unsafe { at(a, k).cast::<u8>().add(3).write(10 + k as u8) };
            // A view per page at `b`, in reverse order of the pages.
            assert!(map_alias(
                at(b, k) as u64,
                at(a, N - 1 - k) as u64,
                PAGE as u64
            ));
        }
        // SAFETY: mapped read-write.
        assert_eq!(unsafe { b.cast::<u8>().add(3).read() }, 10 + (N - 1) as u8);
        assert!(map_alias(b as u64, a as u64, (N * PAGE) as u64));
        {
            let physical = physical();
            let (len, _) = physical.views.get(&(b as usize)).expect("a view at b");
            assert_eq!(*len, N * PAGE, "one view for the run");
            assert!(
                physical
                    .views
                    .range(b as usize + 1..b as usize + N * PAGE)
                    .next()
                    .is_none()
            );
        }
        // Every page in the run is still recorded in `shown_at` (which joins
        // the two runs when the reservations happen to be adjacent).
        assert_eq!(
            shown_at(&pages, 0, N * PAGE),
            {
                let (lo, hi) = ((a as usize).min(b as usize), (a as usize).max(b as usize));
                if lo + N * PAGE == hi {
                    vec![(lo, 2 * N * PAGE)]
                } else {
                    vec![(lo, N * PAGE), (hi, N * PAGE)]
                }
            }
        );
        for k in 0..N {
            // SAFETY: mapped read-write.
            assert_eq!(unsafe { at(b, k).cast::<u8>().add(3).read() }, 10 + k as u8);
        }
        // Unmapping one page in the middle of the run keeps the others.
        assert!(map_alias(at(b, 1) as u64, 0, PAGE as u64));
        assert_eq!(query(at(b, 1)).host.State, MEM_RESERVE);
        // SAFETY: still mapped.
        assert_eq!(unsafe { at(b, 2).cast::<u8>().add(3).read() }, 12);
        assert!(map_alias(b as u64, 0, (N * PAGE) as u64));
        assert!(map_alias(a as u64, 0, (N * PAGE) as u64));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    #[test]
    fn map_alias_splits_on_section_boundary_and_unmapped_page() {
        let s1 = allocate(2);
        let s2 = allocate(2);
        let reserve = |n: usize| {
            let p = XMemVirtualAlloc(
                std::ptr::null_mut(),
                n * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            p
        };
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        // Source layout across 5 pages: [s1[0], s1[1], UNMAPPED, s2[0], s2[1]].
        let (src, dst) = (reserve(5), reserve(5));
        assert_eq!(XMemMapPhysicalPages(src, 2, s1.as_ptr()), src);
        assert_eq!(XMemMapPhysicalPages(at(src, 3), 2, s2.as_ptr()), at(src, 3));
        // SAFETY: mapped read-write.
        unsafe {
            at(src, 0).cast::<u8>().write(11);
            at(src, 1).cast::<u8>().write(12);
            at(src, 3).cast::<u8>().write(21);
            at(src, 4).cast::<u8>().write(22);
        }
        // Crossing an unmapped source page returns false, leaves the hole
        // unmapped at `dst`, and still maps both valid runs on either side.
        assert!(!map_alias(dst as u64, src as u64, (5 * PAGE) as u64));
        assert_eq!(query(at(dst, 2)).host.State, MEM_RESERVE);
        // SAFETY: both runs are mapped read-write.
        unsafe {
            assert_eq!(at(dst, 0).cast::<u8>().read(), 11);
            assert_eq!(at(dst, 1).cast::<u8>().read(), 12);
            assert_eq!(at(dst, 3).cast::<u8>().read(), 21);
            assert_eq!(at(dst, 4).cast::<u8>().read(), 22);
        }
        {
            let physical = physical();
            assert_eq!(physical.views.get(&(dst as usize)).map(|v| v.0), Some(2 * PAGE));
            assert_eq!(physical.views.get(&(at(dst, 3) as usize)).map(|v| v.0), Some(2 * PAGE));
        }

        // Now place s2 directly after s1 (no hole, section boundary at page 2).
        assert_eq!(XMemMapPhysicalPages(at(src, 2), 2, s2.as_ptr()), at(src, 2));
        assert!(map_alias(dst as u64, src as u64, (4 * PAGE) as u64));
        {
            let physical = physical();
            assert_eq!(physical.views.get(&(dst as usize)).map(|v| v.0), Some(2 * PAGE));
            assert_eq!(physical.views.get(&(at(dst, 2) as usize)).map(|v| v.0), Some(2 * PAGE));
        }
        // SAFETY: all 4 pages mapped read-write.
        unsafe {
            assert_eq!(at(dst, 0).cast::<u8>().read(), 11);
            assert_eq!(at(dst, 1).cast::<u8>().read(), 12);
            assert_eq!(at(dst, 2).cast::<u8>().read(), 21);
            assert_eq!(at(dst, 3).cast::<u8>().read(), 22);
        }

        assert!(map_alias(dst as u64, 0, (5 * PAGE) as u64));
        assert!(map_alias(src as u64, 0, (5 * PAGE) as u64));
        assert_eq!(XMemFreePhysicalPages(2, s1.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(2, s2.as_ptr()), 1);
    }

    #[test]
    fn map_alias_coalesces_mixed_mapped_and_unmapped_placeholders() {
        const N: usize = 6;
        let pages = allocate(4);
        let reserve = |n: usize| {
            let p = XMemVirtualAlloc(
                std::ptr::null_mut(),
                n * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            p
        };
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        let (src, dst) = (reserve(4), reserve(N));
        assert_eq!(XMemMapPhysicalPages(src, 4, pages.as_ptr()), src);
        for k in 0..4 {
            // SAFETY: mapped read-write.
            unsafe { at(src, k).cast::<u8>().write(30 + k as u8) };
        }
        // Fragment `dst` so page 1 is a 1-page view, while [0..1) and [2..6)
        // remain larger unmapped placeholders extending outside [1..5).
        assert!(map_alias(at(dst, 1) as u64, src as u64, PAGE as u64));
        // Mapping 4 pages at [1..5) spans the previously mapped page 1 plus
        // 3 pages inside the overhanging [2..6) tail placeholder.
        assert!(map_alias(at(dst, 1) as u64, src as u64, (4 * PAGE) as u64));
        {
            let physical = physical();
            assert_eq!(
                physical.views.get(&(at(dst, 1) as usize)).map(|v| v.0),
                Some(4 * PAGE),
                "mixed mapped + overhanging unmapped placeholders coalesced into one view"
            );
        }
        for k in 0..4 {
            // SAFETY: mapped read-write.
            assert_eq!(unsafe { at(dst, 1 + k).cast::<u8>().read() }, 30 + k as u8);
        }
        assert!(map_alias(dst as u64, 0, (N * PAGE) as u64));
        assert!(map_alias(src as u64, 0, (4 * PAGE) as u64));
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    }

    #[test]
    fn map_alias_overlapping_ranges_stay_page_by_page() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        let at = |page: usize| a.wrapping_byte_add(page * PAGE);
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe {
            at(0).cast::<u8>().write(41);
            at(1).cast::<u8>().write(42);
            at(2).cast::<u8>().write(43);
        }
        // Overlap: to = [1, 2], from = [0, 1]. Page-by-page copies page 0 into
        // slot 1, then reads slot 1 (now page 0) into slot 2.
        assert!(map_alias(at(1) as u64, a as u64, (2 * PAGE) as u64));
        // SAFETY: all 3 pages mapped read-write.
        unsafe {
            assert_eq!(at(0).cast::<u8>().read(), 41);
            assert_eq!(at(1).cast::<u8>().read(), 41);
            assert_eq!(at(2).cast::<u8>().read(), 41);
        }
        assert!(map_alias(a as u64, 0, (3 * PAGE) as u64));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn scatter_coalesces_contiguous_runs_and_unmaps() {
        let pages = allocate(3);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        let at = |page: usize| a.wrapping_byte_add(page * PAGE);
        let addrs = [at(0), at(1), at(2)];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 3, pages.as_ptr()), 1);
        {
            let physical = physical();
            assert_eq!(physical.views.get(&(a as usize)).map(|v| v.0), Some(3 * PAGE));
        }
        let zeros = [0usize; 3];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 3, zeros.as_ptr()), 1);
        assert_eq!(query(at(0)).host.State, MEM_RESERVE);
        assert_eq!(query(at(2)).host.State, MEM_RESERVE);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn remap_coalesce_disabled_keeps_per_page_views_in_map_alias_and_scatter() {
        const N: usize = 3;
        let pages = allocate(N);
        let reserve = || {
            let p = XMemVirtualAlloc(
                std::ptr::null_mut(),
                N * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            );
            assert!(!p.is_null());
            p
        };
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        let (src, dst) = (reserve(), reserve());
        let src_addrs = [at(src, 0), at(src, 1), at(src, 2)];
        // Scatter with coalescing off maps one 64 KiB view per page.
        assert_eq!(scatter_with(src_addrs.as_ptr(), N, pages.as_ptr(), false), 1);
        {
            let physical = physical();
            for k in 0..N {
                assert_eq!(
                    physical.views.get(&(at(src, k) as usize)).map(|v| v.0),
                    Some(PAGE),
                    "scatter page {k} stays a 1-page view when coalescing is off"
                );
            }
        }
        for k in 0..N {
            // SAFETY: mapped read-write.
            unsafe { at(src, k).cast::<u8>().write(70 + k as u8) };
        }
        // `map_alias` with coalescing off also maps one 64 KiB view per page.
        assert!(map_alias_with(dst as u64, src as u64, (N * PAGE) as u64, false));
        {
            let physical = physical();
            for k in 0..N {
                assert_eq!(
                    physical.views.get(&(at(dst, k) as usize)).map(|v| v.0),
                    Some(PAGE),
                    "map_alias page {k} stays a 1-page view when coalescing is off"
                );
            }
        }
        for k in 0..N {
            // SAFETY: mapped read-write.
            assert_eq!(unsafe { at(dst, k).cast::<u8>().read() }, 70 + k as u8);
        }
        let zeros = [0usize; N];
        assert_eq!(scatter_with(src_addrs.as_ptr(), N, zeros.as_ptr(), false), 1);
        assert!(map_alias_with(dst as u64, 0, (N * PAGE) as u64, false));
        assert_eq!(XMemFreePhysicalPages(N, pages.as_ptr()), 1);
    }

    /// A thread that reads a mapped page in place, as the GPU side reads a
    /// texture, never meets the moment in which the runtime has taken the
    /// page's view away to map it again: mapping the same pages at the same
    /// address unmaps the view and maps a new one, and without the lock the
    /// reader faults on a page "reserved, never committed" (the crashes of
    /// runs 71 and 74).
    #[test]
    fn a_read_in_place_never_meets_the_gap_of_a_remapping() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            3 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        // SAFETY: mapped read-write.
        unsafe { a.cast::<u8>().write(1) };
        let first = a as usize;
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let reader = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut reads = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let _reading = victory_gpu::title_memory_reading();
                    // SAFETY: the page is mapped whenever no change of
                    // mapping is under way, and none is while `_reading`
                    // is held.
                    assert_eq!(unsafe { (first as *const u8).read_volatile() }, 1);
                    reads += 1;
                }
                reads
            })
        };
        for _ in 0..2000 {
            // The same pages at the same address: the view goes and comes
            // back, with the same bytes.
            assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        }
        stop.store(true, Ordering::Relaxed);
        assert!(reader.join().expect("the reader never faulted") > 0);
        assert_eq!(XMemMapPhysicalPages(a, 3, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn mapping_no_pages_changes_nothing() {
        let pages = allocate(2);
        let a = XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            MEM_RESERVE | PAGES_64K,
            0,
            PAGE_READWRITE,
        );
        assert!(!a.is_null());
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        // SAFETY: both pages are mapped read-write.
        unsafe { a.cast::<u8>().write(5) };
        let second = a.wrapping_byte_add(PAGE);

        // A count of 0 at the start of a view, inside it and past it: with
        // pages, without (an unmap), and as the GPU's page-mapping copy.
        for at in [a, second, a.wrapping_byte_add(2 * PAGE)] {
            assert_eq!(XMemMapPhysicalPages(at, 0, pages.as_ptr()), at);
            assert_eq!(XMemMapPhysicalPages(at, 0, std::ptr::null()), at);
            assert!(map_alias(at as u64, a as u64, 0));
            assert!(map_alias(at as u64, 0, 0));
        }

        // The view is still the one view it was.
        let view = physical().views.get(&(a as usize)).map(|v| v.0);
        assert_eq!(view, Some(2 * PAGE));
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(query(second).host.State, MEM_COMMIT);
        // SAFETY: still mapped.
        assert_eq!(unsafe { a.cast::<u8>().read() }, 5);

        // A count of 1 still unmaps that page alone.
        assert_eq!(XMemMapPhysicalPages(second, 1, std::ptr::null()), second);
        assert_eq!(query(second).host.State, MEM_RESERVE);
        assert_eq!(query(a).host.State, MEM_COMMIT);
        assert_eq!(XMemMapPhysicalPages(a, 1, std::ptr::null()), a);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// `n` pages of one new allocation.
    fn allocate(n: usize) -> Vec<usize> {
        let (mut pages, mut given) = (vec![0; n], n);
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
            1
        );
        assert_eq!(given, n);
        pages
    }

    /// What a page number is: its section and index in it.
    fn slice_of(page: usize) -> Slice {
        physical().pages.get(&page).cloned().expect("known page")
    }

    /// The bytes of one page, through a view of our own. The temporary path
    /// explicitly, so the tests that existed before the persistent one are
    /// its negative control whatever the environment says.
    fn page_bytes(page: usize) -> Vec<u8> {
        Mapping::Temporary
            .view(&slice_of(page), 1)
            .expect("mapped")
            .bytes_at(0, PAGE)
            .to_vec()
    }

    #[test]
    fn runs_group_consecutive_pages_of_one_allocation() {
        let (a, b) = (allocate(3), allocate(1));
        let lengths = |pages: &[usize], offset, len| {
            runs(pages, offset, len).map(|r| r.iter().map(|&(_, n)| n).collect::<Vec<_>>())
        };
        assert_eq!(lengths(&a, 0, 3 * PAGE), Some(vec![3]));
        // Only the pages the bytes reach.
        assert_eq!(lengths(&a, PAGE + 5, 10), Some(vec![1]));
        assert_eq!(lengths(&a, PAGE - 1, 2), Some(vec![2]));
        assert_eq!(lengths(&a, 0, 0), Some(vec![]));
        // Out of order, or across allocations: one run each.
        assert_eq!(
            lengths(&[a[0], a[2], a[1]], 0, 3 * PAGE),
            Some(vec![1, 1, 1])
        );
        assert_eq!(lengths(&[a[1], a[2], b[0]], 0, 3 * PAGE), Some(vec![2, 1]));
        // A slice that follows on in another section starts a run.
        assert_eq!(lengths(&[b[0], a[1]], 0, 2 * PAGE), Some(vec![1, 1]));
        // Too few pages for the bytes, or an unknown one.
        assert_eq!(lengths(&a, 0, 3 * PAGE + 1), None);
        assert_eq!(lengths(&[a[0], 0x10], 0, 2 * PAGE), None);
        assert_eq!(lengths(&a, usize::MAX, 2), None);
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn writes_cross_runs_and_allocations() {
        let (a, b) = (allocate(2), allocate(1));
        let pages = [a[0], a[1], b[0]];
        let data: Vec<u8> = (0..2 * PAGE + 64).map(|i| (i * 7 % 251) as u8).collect();
        let offset = PAGE - 32;
        // Past the third page: the second run is too short.
        assert!(!write_physical(&pages, offset, &data));
        assert!(write_physical(&pages, offset, &data[..2 * PAGE]));
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the offset");
        assert_eq!(seen[offset..offset + 2 * PAGE], data[..2 * PAGE]);
        assert!(seen[offset + 2 * PAGE..].iter().all(|&b| b == 0), "after");
        assert!(
            !write_physical(&[a[0], 0x10], 0, &data[..PAGE + 1]),
            "unknown page"
        );
        assert_eq!(XMemFreePhysicalPages(2, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// Pages say where the title has them mapped, byte for byte (after
    /// fork PR #571's test; its runs are whole pages).
    #[test]
    fn pages_say_where_they_are_mapped() {
        let pages = allocate(3);
        let reserve = |n: usize| {
            let at = XMemVirtualAlloc(std::ptr::null_mut(), n * PAGE, MEM_RESERVE | PAGES_64K, 0, PAGE_READWRITE);
            assert!(!at.is_null());
            at
        };
        // `b` keeps a page unmapped at either end, so that no run at `b`
        // ever touches one at `a`, wherever the host puts the two.
        let (a, b) = (reserve(3), reserve(4));
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty(), "mapped nowhere");
        // All three at `a`; the last two at `b`, from its second page on.
        assert_eq!(XMemMapPhysicalPages(a, 3, pages.as_ptr()), a);
        let second = b.wrapping_byte_add(PAGE);
        assert_eq!(XMemMapPhysicalPages(second, 2, pages[1..].as_ptr()), second);
        let (a, second) = (a as usize, second as usize);
        let sorted = |mut runs: Vec<(usize, usize)>| {
            runs.sort_unstable();
            runs
        };
        assert_eq!(shown_at(&pages, 0, PAGE), vec![(a, PAGE)]);
        // A request for part of a page names those bytes alone.
        assert_eq!(shown_at(&pages, 0x4000, 0x3000), vec![(a + 0x4000, 0x3000)]);
        // Across two pages, shown at two addresses each: one run at each.
        assert_eq!(
            shown_at(&pages, PAGE + 1, PAGE),
            sorted(vec![(a + PAGE + 1, PAGE), (second + 1, PAGE)])
        );
        // A page unmapped in the middle of a view: the rest still shows.
        let middle = (a + PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(middle, 1, std::ptr::null()), middle);
        assert_eq!(
            shown_at(&pages, 0, 3 * PAGE),
            sorted(vec![(a, PAGE), (a + 2 * PAGE, PAGE), (second, 2 * PAGE)])
        );
        // Too few pages for the bytes: nothing (the write fails too).
        assert!(shown_at(&pages, 0, 3 * PAGE + 1).is_empty());
        for (at, n) in [(a, 3), (second, 2)] {
            let at = at as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, n, std::ptr::null()), at);
        }
        assert!(shown_at(&pages, 0, 3 * PAGE).is_empty());
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    #[test]
    fn page_windows_cover_one_run_in_place() {
        let (a, b) = (allocate(3), allocate(1));
        let mut window = page_window(&a, PAGE + 3, PAGE).expect("one run");
        assert_eq!(window.bytes().len(), PAGE);
        window.bytes().fill(0x5a);
        drop(window);
        let (second, third) = (page_bytes(a[1]), page_bytes(a[2]));
        assert!(second[..3].iter().all(|&b| b == 0));
        assert!(second[3..].iter().all(|&b| b == 0x5a));
        assert!(third[..3].iter().all(|&b| b == 0x5a));
        assert!(third[3..].iter().all(|&b| b == 0));
        // Several runs, or an unknown page: no window.
        assert!(page_window(&[a[0], b[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[a[1], a[0]], 0, PAGE + 1).is_none());
        assert!(page_window(&[0x10], 0, 1).is_none());
        // One page of several is still one run.
        assert!(page_window(&[a[0], b[0]], 0, PAGE).is_some());
        assert_eq!(XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    /// The switch is off unless the environment says yes, so a run that sets
    /// nothing keeps the view per write — which makes every test above the
    /// negative control for the persistent path.
    ///
    /// Mutation run 2026-11-25: returning `true` for `None` or for `"0"`
    /// fails this test and nothing else.
    #[test]
    fn parse_persistent_views_accepts_only_an_explicit_yes() {
        use std::ffi::{OsStr, OsString};
        use std::os::windows::ffi::OsStringExt;
        for yes in ["1", "true", "TRUE", "on", "On", " yes "] {
            assert!(parse_persistent_views(Some(OsStr::new(yes))), "{yes:?}");
        }
        for no in ["", " ", "0", "false", "no", "off", "2", "yes!", "on!"] {
            assert!(!parse_persistent_views(Some(OsStr::new(no))), "{no:?}");
        }
        // Unset is off: the rollout default.
        assert!(!parse_persistent_views(None));
        // Not text at all (a lone surrogate is not UTF-16): off, never a
        // guess, which is the direction that keeps a run on the proven path.
        let lone_surrogate = OsString::from_wide(&[0xd800]);
        assert!(!parse_persistent_views(Some(lone_surrogate.as_os_str())));
    }

    /// A write through the section's one persistent view lands in its pages,
    /// commits each page once, and unmaps nothing when it finishes.
    ///
    /// Mutation runs 2026-11-25, both restored: (a) `mark_committed` made a
    /// no-op fails the `committed_all` assertions below, and nothing else;
    /// (b) the `commit` call removed makes the write fault, which is what
    /// proves the commit is load-bearing rather than decorative.
    #[test]
    fn persistent_views_write_and_commit_once() {
        let pages = allocate(3);
        let section = slice_of(pages[0]).section.clone();
        // Nothing is mapped whole, and no page committed through it, until a
        // write on the persistent path asks.
        assert!(section.persistent.get().is_none());
        assert!(!section.committed_all(0, 3));

        // Two pages from the second half of the first.
        let data: Vec<u8> = (0..PAGE + 8).map(|i| (i * 11 % 251) as u8).collect();
        let offset = PAGE - 8;
        assert!(write_physical_with(Mapping::Persistent, &pages, offset, &data));

        // The persistent path ran, not its fallback: only it maps the
        // section whole and commits through that mapping.
        assert!(
            section.persistent.get().is_some_and(Option::is_some),
            "the section was not mapped whole, so the write fell back to a temporary view"
        );
        let base = section.persistent_ptr().expect("mapped whole");
        assert!(section.committed_all(0, 2), "both written pages committed");
        assert!(!section.committed_all(2, 1), "the unwritten page did not");

        // The bytes are in the section's pages, read through a view of our
        // own: the same bytes a temporary view would have written.
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert_eq!(seen[offset..offset + data.len()], data[..]);
        assert!(seen[..offset].iter().all(|&b| b == 0), "before the write");
        assert!(
            seen[offset + data.len()..].iter().all(|&b| b == 0),
            "after the write"
        );

        // A second write to the same pages commits nothing again and leaves
        // the section's mapping the one it mapped first; a view that
        // unmapped it here would fault on the write above instead.
        assert!(write_physical_with(Mapping::Persistent, &pages, offset, &data));
        assert_eq!(section.persistent_ptr(), Some(base), "the first mapping");
        assert!(section.committed_all(0, 2));

        // Unmapped pages and a bad offset are still refused on this path.
        assert!(!write_physical_with(Mapping::Persistent, &[pages[0], 0x10], 0, &data[..PAGE + 1]));
        assert!(!write_physical_with(Mapping::Persistent, &pages, usize::MAX, &data[..2]));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// A window on the persistent view decodes in place as a temporary one
    /// does, and leaves the section's mapping in place when it drops: the
    /// next window is the same memory, still holding the last one's bytes.
    #[test]
    fn persistent_page_windows_share_one_mapping() {
        let pages = allocate(2);
        let section = slice_of(pages[0]).section.clone();
        {
            // Bytes [3, PAGE + 3): the third of the second page on.
            let mut window =
                page_window_with(Mapping::Persistent, &pages, 3, PAGE).expect("one run");
            assert_eq!(window.bytes().len(), PAGE);
            window.bytes().fill(0xa5);
        }
        let base = section.persistent_ptr().expect("mapped whole");
        // The window really went through the section's mapping: only that
        // path commits pages, and a fallback to a temporary view would leave
        // both bits clear while every byte assertion below still held.
        assert!(
            section.committed_all(0, 2),
            "the window fell back to a temporary view"
        );
        // The window dropped, and nothing unmapped: the next window is the
        // same map, and it shows what the first wrote.
        let mut window = page_window_with(Mapping::Persistent, &pages, 0, 4).expect("one run");
        assert_eq!(&window.bytes()[..4], &[0, 0, 0, 0xa5], "the first window's bytes");
        window.bytes()[0] = 0x11;
        drop(window);
        assert_eq!(section.persistent_ptr(), Some(base), "the first mapping");
        assert_eq!(page_bytes(pages[0])[0], 0x11, "the byte just written");
        let first = page_bytes(pages[0]);
        assert!(first[1..3].iter().all(|&b| b == 0));
        assert!(first[3..].iter().all(|&b| b == 0xa5));
        let second = page_bytes(pages[1]);
        assert_eq!(&second[..3], &[0xa5, 0xa5, 0xa5]);
        assert!(second[3..].iter().all(|&b| b == 0));
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// A view's slice covers the bytes asked for and no more, on either path.
    /// That extent is what lets two writers through the section's one mapping
    /// hold slices at once: their ranges do not overlap, so their slices are
    /// disjoint even inside a single page, where a slice over the whole run
    /// would have made ranges that never touch share one borrow.
    ///
    /// Mutation run 2026-11-25, restored: returning the whole view from
    /// `bytes_at` fails the "exactly" assertions, and removing its end check
    /// makes the past-the-end row read on instead of refusing.
    #[test]
    fn a_view_slice_covers_only_the_bytes_asked_for() {
        let pages = allocate(2);
        let slice = slice_of(pages[0]);
        for (name, mapping) in [
            ("temporary", Mapping::Temporary),
            ("persistent", Mapping::Persistent),
        ] {
            let mut view = mapping.view(&slice, 1).expect("one page mapped");
            // Exactly three bytes, not the rest of the page.
            assert_eq!(view.bytes_at(5, 3).len(), 3, "{name}: not the whole run");
            view.bytes_at(5, 3).copy_from_slice(&[1, 2, 3]);
            let page = page_bytes(pages[0]);
            assert_eq!(&page[5..8], &[1, 2, 3], "{name}");
            assert_eq!((page[4], page[8]), (0, 0), "{name}: only those bytes");
            // Past the end it refuses rather than reading on.
            let past = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                view.bytes_at(PAGE - 1, 2).len()
            }));
            assert!(past.is_err(), "{name}: read past the end of the view");
        }
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// The section's mapping is one address, so two writers may share it only
    /// when their bytes do not touch. A claim that touches a live one is
    /// refused and the caller takes a temporary view, which has an address of
    /// its own -- the exclusion the previous commit only assumed.
    ///
    /// Mutation run 2026-11-25: with the claim skipped, the second view below
    /// is `Persistent` and two writers hold slices at one base.
    #[test]
    fn a_second_overlapping_persistent_view_falls_back_to_a_temporary_one() {
        let pages = allocate(3);
        let first = View::persistent(&slice_of(pages[0]), 1).expect("one page");
        assert!(
            matches!(first, View::Persistent { .. }),
            "the first claim is kept"
        );
        // The same bytes again: refused as a persistent view...
        assert!(View::persistent(&slice_of(pages[0]), 1).is_none());
        // ...and the caller lands on a view of its own address.
        let second = Mapping::Persistent
            .view(&slice_of(pages[0]), 1)
            .expect("a temporary view");
        assert!(
            matches!(second, View::Temporary { .. }),
            "overlapping bytes shared one address"
        );
        // A neighbour's bytes do not touch, so they may share the mapping.
        let neighbour = View::persistent(&slice_of(pages[1]), 1).expect("next page");
        assert!(matches!(neighbour, View::Persistent { .. }));
        // Once the first is gone its bytes may be held again.
        drop(first);
        let again = View::persistent(&slice_of(pages[0]), 1).expect("free again");
        assert!(matches!(again, View::Persistent { .. }));
        drop((second, neighbour, again));
        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    }

    /// The temporary path is what every run before this one used, and it
    /// stays exactly that: writes land, and the section is never mapped
    /// whole and never committed through that mapping.
    #[test]
    fn temporary_views_never_map_the_section_whole() {
        let pages = allocate(2);
        let section = slice_of(pages[0]).section.clone();
        let data: Vec<u8> = (0..2 * PAGE).map(|i| (i % 253) as u8).collect();
        assert!(write_physical_with(Mapping::Temporary, &pages, 0, &data));
        assert!(
            section.persistent.get().is_none(),
            "the temporary path mapped the section whole"
        );
        assert!(!section.committed_all(0, 2), "it committed through that map");
        let seen: Vec<u8> = pages.iter().flat_map(|&p| page_bytes(p)).collect();
        assert_eq!(seen, data);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    /// The commit guard refuses a range that leaves the section and counts
    /// that overflow, which `runs` never produces but arithmetic can.
    #[test]
    fn ensure_committed_refuses_ranges_outside_the_section() {
        let pages = allocate(2);
        let section = slice_of(pages[0]).section.clone();
        let base = section.persistent_ptr().expect("mapped whole");
        assert!(section.ensure_committed(base, 0, 2));
        assert!(section.committed_all(0, 2));
        // All committed: the second call makes none, and says so.
        assert!(section.ensure_committed(base, 0, 2));
        // Past the section, and the two ways adding can overflow.
        assert!(!section.ensure_committed(base, 2, 1));
        assert!(!section.ensure_committed(base, 0, 3));
        assert!(!section.ensure_committed(base, usize::MAX, 1));
        assert!(!section.ensure_committed(base, 0, usize::MAX));
        assert!(!section.ensure_committed(base, usize::MAX / 2, usize::MAX / 2));
        // A range of no pages past the end: refused by the size comparison
        // alone. Delete that comparison and `committed_all` is vacuously
        // true here and the call succeeds, so this pins the clause the host
        // would otherwise supply the answer for.
        assert!(!section.ensure_committed(base, 3, 0));
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }
}

/// The space below 4 GiB, which the title's 32-bit memory (`XMemVirtualAlloc`
/// with the 32-bit address flag) has to fit in.
const FOUR_GIB: usize = 1 << 32;

/// Guards over the space below 4 GiB. Windows places allocations bottom up,
/// so the host's own memory (the driver's, heaps, the shader and pipeline
/// caches read at startup) filled it first: with a large pipeline cache only
/// 22 MB was left, in pieces, when Grand Theft Auto VI asked for a 185 MB
/// 32-bit placeholder at startup, the request was refused
/// (`ERROR_NOT_ENOUGH_MEMORY`) and the title stopped at an assertion. The
/// debug layer's memory did the same. So the free space below 4 GiB is
/// reserved at startup, past [`low_guards::SLACK`] left for the host, and a
/// 32-bit request that finds no room releases guards and tries again.
pub mod low_guards {
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc,
        VirtualFree, VirtualQuery,
    };

    use super::FOUR_GIB;

    /// Free space left to the host below 4 GiB (the lowest free space).
    pub(crate) const SLACK: usize = 256 << 20;
    /// The allocation granularity of Windows.
    const GRANULE: usize = 64 << 10;

    /// The guards, `(base, bytes)`.
    static GUARDS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

    fn guards() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
        GUARDS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The free runs in `[from, to)`, granule-aligned.
    fn free_runs(from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        let mut at = from.max(GRANULE);
        while at < to {
            // SAFETY: plain data filled in by the query.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            let base = m.BaseAddress as usize;
            let end = (base + m.RegionSize).min(to);
            if m.State == MEM_FREE {
                let (start, end) = (
                    base.max(from).next_multiple_of(GRANULE),
                    end & !(GRANULE - 1),
                );
                if end > start {
                    runs.push((start, end - start));
                }
            }
            at = base + m.RegionSize;
        }
        runs
    }

    /// Reserves `[base, base + bytes)` as a guard; false if something took it.
    fn guard(base: usize, bytes: usize) -> bool {
        // SAFETY: a reservation of free address space; nothing refers to it.
        let at = unsafe { VirtualAlloc(base as *const _, bytes, MEM_RESERVE, PAGE_NOACCESS) };
        at as usize == base
    }

    /// Reserves the free space below 4 GiB but the lowest [`SLACK`]. Call
    /// once, before the host allocates much (the GPU device, the caches).
    pub fn install() {
        let mut guards = guards();
        let mut slack = SLACK;
        for (mut base, mut bytes) in free_runs(0, FOUR_GIB) {
            let left = slack.min(bytes);
            (base, bytes, slack) = (base + left, bytes - left, slack - left);
            if bytes > 0 && guard(base, bytes) {
                guards.push((base, bytes));
            }
        }
        let total: usize = guards.iter().map(|g| g.1).sum();
        tracing::info!(
            guards = guards.len(),
            mb = total >> 20,
            "space below 4 GiB kept for the title"
        );
    }

    /// Try the smallest fitting guards first, then try smaller guards in
    /// descending size order. A replacement guard cannot be retried here.
    pub(crate) fn retry(
        bytes: usize,
        mut allocate: impl FnMut() -> *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};

        // Preserve the allocation error across address queries and reservations.
        // SAFETY: reads this thread's last-error value.
        let mut error = unsafe { GetLastError() };
        let mut guards = guards();
        let mut candidates = guards.clone();
        candidates.sort_unstable_by_key(|&(_, size)| {
            let fits = size >= bytes;
            (!fits, if fits { size } else { usize::MAX - size })
        });
        for (base, size) in candidates {
            // SAFETY: our own reservation, with no allocations inside it.
            if unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) } == 0 {
                continue;
            }
            guards.retain(|&(b, _)| b != base);
            let at = allocate();
            // SAFETY: reads this thread's last-error value.
            error = unsafe { GetLastError() };
            for (start, len) in free_runs(base, base + size) {
                if guard(start, len) {
                    guards.push((start, len));
                }
            }
            if !at.is_null() {
                return at;
            }
        }
        // SAFETY: sets this thread's last-error value.
        unsafe { SetLastError(error) };
        std::ptr::null_mut()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        static TEST: Mutex<()> = Mutex::new(());

        #[test]
        fn a_refused_retry_leaves_the_guards_in_place() {
            let _one = TEST.lock().unwrap();
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) };
            assert!(!hole.is_null());
            let first = hole as usize;
            // SAFETY: ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
            assert!(guard(first, 4 * GRANULE));
            guards().push((first, 4 * GRANULE));
            let mut attempts = 0;
            let result = retry(4 * GRANULE, || {
                attempts += 1;
                std::ptr::null_mut()
            });
            assert!(result.is_null());
            assert_eq!(attempts, 1);
            assert!(guards().contains(&(first, 4 * GRANULE)));
            guards().retain(|&(base, _)| base != first);
            // SAFETY: the guard the retry put back, ours.
            assert_ne!(unsafe { VirtualFree(hole, 0, MEM_RELEASE) }, 0);
        }

        /// A released guard is guarded again around what took part of it.
        #[test]
        fn a_released_guard_is_guarded_again_around_what_took_it() {
            let _one = TEST.lock().unwrap();
            // A known hole of four granules: reserved, then freed.
            // SAFETY: a fresh reservation, released at once.
            let hole =
                unsafe { VirtualAlloc(std::ptr::null(), 4 * GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
                    as usize;
            assert_ne!(hole, 0);
            // SAFETY: ours.
            unsafe { VirtualFree(hole as *mut _, 0, MEM_RELEASE) };
            assert!(guard(hole, 4 * GRANULE));
            guards().push((hole, 4 * GRANULE));
            let taken = retry(GRANULE, || {
                // SAFETY: a reservation of the first granule at a known address.
                unsafe { VirtualAlloc(hole as *const _, GRANULE, MEM_RESERVE, PAGE_NOACCESS) }
            }) as usize;
            assert_eq!(taken, hole);
            assert!(guards().contains(&(hole + GRANULE, 3 * GRANULE)));
            guards().retain(|&(b, _)| b != hole + GRANULE);
            // SAFETY: ours.
            unsafe {
                VirtualFree(taken as *mut _, 0, MEM_RELEASE);
                VirtualFree((hole + GRANULE) as *mut _, 0, MEM_RELEASE);
            }
        }
    }
}
