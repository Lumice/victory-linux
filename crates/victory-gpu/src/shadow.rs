//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

thread_local! {
    /// Room for the journal's answers to this thread's refreshes
    /// (`crate::watch::writes_into`), kept between them.
    static WRITTEN: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
    /// Room for a page of title memory read to be compared with the copy
    /// ([`Shadow::copy_changed`]) and for the runs found in it, kept
    /// between refreshes.
    static COMPARED_ROOM: std::cell::Cell<(Vec<u8>, Vec<(usize, usize)>)> =
        const { std::cell::Cell::new((Vec::new(), Vec::new())) };
    /// Whether this is one of the threads kept for [`wide`]: such a thread
    /// does not hand work to the others and wait for it.
    static WIDE_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Outcome of [`Shadow::merge_under_writes_tracked`] (`VICTORY_PAGE_WRITES_TRACK=1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TrackedMergeOutcome {
    /// Refreshed ranges did not overlap any pending GPU-written bytes on this copy.
    Disjoint,
    /// Overlapping pages were either unchanged or cleanly merged sparsely without settling.
    CleanOrMerged,
    /// Genuine CPU+GPU overlap (or unwatched/missing snapshot) requires waiting for the
    /// conflicting in-flight submission(s) recorded in `conflicts`.
    NeedsSettle,
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never), with a bit per page never
    /// copied so a refresh of pages all taken before walks only the pages
    /// written ([`CopiedPages`], [`shadow_fast`]).
    copied: Mutex<CopiedPages>,
    /// Lock-free mirror of `!pending.is_empty()`, written under `pending`'s
    /// lock: with [`shadow_fast`], refreshes of copies no shader writes skip
    /// that lock.
    has_pending: std::sync::atomic::AtomicBool,
    /// Watch state for this copy: unknown, active, deferred (unmapped/reserved-only),
    /// or permanently not watchable (`MEM_PRIVATE` without write-watch, `MEM_IMAGE`, in-place).
    watched: crate::guard_reentry::ShadowWatch,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders or GPU-side copies were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a window with a side on the card: made by an ask outside buffer
    /// objects ([`WindowKind::Plain`]), counted in [`WINDOW_PLAIN_BYTES`].
    window_plain: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// With `VICTORY_REFRESH_PREFILTER`, of a copy in the card's memory: the
    /// hash of each 4 KiB part its CPU side holds, where known
    /// ([`crate::parthash`]). Made at the first refresh that compares.
    parts: std::sync::OnceLock<crate::parthash::PartTable>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// Whether the copy is in [`CARD_QUEUE`]: set when `dirty` takes its
    /// first range, cleared when [`card_dirty`] takes them. Written under
    /// `dirty`'s lock.
    queued: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` (16) and `VICTORY_CARD_BUFFERS_MB` (512).
/// `VICTORY_CARD_BUFFERS_MIN_KB` names the smallest in KiB instead, below
/// 1 MiB too (0: every title buffer): run int-k-2's world has 3,604 title
/// buffers under 1 MiB, 42 MB in all, that shaders read over the bus.
/// Run 69's gameplay has ten title buffers of 16 MiB or more, 494 MB, and
/// 1,650 MB of the card's budget free.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let mb = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default) << 20
        };
        // From 1 MiB up and 1,024 MB in all by default (it was 16 and 512):
        // the shader writes of the smaller buffers are then found by the
        // card's hashes too, and with that the first room's walls were
        // drawn in every run.
        let least = match std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
            Some(kb) => kb << 10,
            None => mb("VICTORY_CARD_BUFFERS_MIN_MB", 1).max(1 << 20),
        };
        (least, mb("VICTORY_CARD_BUFFERS_MB", 1024))
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (on by default, `VICTORY_CARD_ROOM_FOR_BUFFERS=0` turns it off; see
/// below).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]), and for
/// windows on the card up to [`window_card_most`]: 0 with the switch off
/// or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    card_limits().1.saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
        + window_room_kept()
}

/// The copies in the card's memory, by the copy's address (no other copy
/// has it while the entry is here: the entry keeps the allocation).
static CARDED: Mutex<std::collections::BTreeMap<usize, std::sync::Weak<Shadow>>> =
    Mutex::new(std::collections::BTreeMap::new());

/// Of [`CARDED`], the copies whose CPU side changed since [`card_dirty`]
/// last took their ranges, by address. Every submission asks for them, and
/// walking every copy each time cost 2.4 ms a frame once the title's small
/// buffers were on the card (3,540 copies, 29 submissions a frame; run
/// int-m-kb).
static CARD_QUEUE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Notes a new copy in the card's memory. The entries of copies that are
/// gone are dropped when they may be half of the entries.
fn note_carded(shadow: &Arc<Shadow>) {
    static SWEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.insert(Arc::as_ptr(shadow) as usize, Arc::downgrade(shadow));
    if carded.len() >= 2 * SWEPT.load(Ordering::Relaxed) + 64 {
        carded.retain(|_, weak| weak.strong_count() > 0);
        SWEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
///
/// Since small title buffers fold into windows (`VICTORY_FOLD_BUFFERS`),
/// shaders do write windows: run ge-meeyao-next6-walk-r1 compared 31.7 MB
/// a frame in 216 ranges of windows on the CPU. A window on the card takes
/// the protocol of every card copy for that, exactly as a big title buffer
/// does: the declared ranges are hashed and compared on the card after the
/// submission and only the 64 KiB pieces that differ are fetched and
/// merged into title memory (their "before" hashes: 16 bytes a piece). The
/// write-combining experiment (`VICTORY_SKIP_WC_COMPARE`,
/// `VICTORY_SKIP_WC_BACK`) leaves windows out: what shaders write in a
/// window always comes back (`crate::census::wc_uncompared`), since the
/// title's CPU reads small results there (counters, exposure).
///
/// With `VICTORY_CARD_ROOM_FOR_BUFFERS` (on by default) the texture queue
/// leaves this number less what windows hold free ([`card_room_kept`]),
/// and windows go to the card up to 97 hundredths of the budget, as title
/// buffers do; [`window_plain_most`] keeps a part of it for windows that
/// hold title buffers. Measure with the frame line [`window_card_line`].
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]); of them,
/// the bytes of plain windows ([`WindowKind::Plain`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
static WINDOW_PLAIN_BYTES: AtomicU64 = AtomicU64::new(0);

/// The most bytes of [`window_card_most`] that plain windows may take
/// (`VICTORY_CARD_WINDOWS_PLAIN_MB`; unset: no part of their own, as
/// before), so that the rest is there for windows that hold title buffers.
///
/// Two kinds of window share the card's room ([`WindowKind`]). A window
/// made because a small title buffer folded into it
/// (`VICTORY_FOLD_BUFFERS`) holds the title's own GPU buffer objects: the
/// unordered access buffers, counters and indirect arguments its compute
/// passes write with atomics (run ge-meeyao-drawdebug-measure-r1's shot
/// frame: 284 such ranges under 1 MiB in 73 windows; the heaviest
/// low-register passes, 12 ms a frame, wait on them over the bus). A plain
/// window is the title's allocator memory, asked for by address: vertices,
/// indices, constants, read by draws. Windows are made in the order they
/// are first asked for, and without a part of their own the plain windows
/// made from the boot on may hold all the room by the time the world's
/// buffers fold in.
fn window_plain_most() -> Option<u64> {
    static MOST: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_PLAIN_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map(|mb| mb << 20)
    })
}

/// What a window is made for ([`window_plain_most`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowKind {
    /// Asked for by a title address outside buffer objects.
    Plain,
    /// Made as the copy of a small title buffer folded into it.
    Buffers,
}

/// Where [`window_place`] puts a window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowPlace {
    /// On the card.
    Card,
    /// In the PC's memory: the card has too little of its budget free.
    NoRoom,
    /// In the PC's memory: windows on the card hold [`window_card_most`].
    Full,
    /// In the PC's memory: plain windows hold their part
    /// ([`window_plain_most`]).
    PlainFull,
}

/// Windows made since the start by where they went (index of
/// [`WindowPlace`]: card, no room, full, plain part full), and of those on
/// the card the plain ones; small title buffers folded into a window on the
/// card and into one in the PC's memory; windows on the card that shaders
/// or GPU-side copies wrote, counted when they go.
static WINDOW_PLACED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Where a window of `size` bytes goes ([`window_card_most`]), with the
/// windows alive on the card holding `alive` bytes, `alive_plain` of them
/// plain ones, and the card's budget and use (`None`: not known) of which
/// a window may take the card up to `hundredths`.
#[allow(clippy::too_many_arguments)]
fn window_place(
    size: u64,
    kind: WindowKind,
    alive: u64,
    alive_plain: u64,
    most: u64,
    plain_most: Option<u64>,
    video: Option<(u64, u64)>,
    hundredths: u64,
) -> WindowPlace {
    if alive + size > most {
        return WindowPlace::Full;
    }
    if kind == WindowKind::Plain
        && let Some(part) = plain_most
        && alive_plain + size > part
    {
        return WindowPlace::PlainFull;
    }
    if let Some((budget, used)) = video
        && used + size > budget / 100 * hundredths
    {
        return WindowPlace::NoRoom;
    }
    WindowPlace::Card
}

/// The part of the card's budget a window may take the card up to: as for
/// title buffers (`card_for`), 97 hundredths when the texture queue keeps
/// room for the windows ([`card_room_kept`]), else four fifths.
fn window_hundredths() -> u64 {
    if card_room_kept_on() { 97 } else { 80 }
}

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`], [`window_place`]). Called with
/// [`LOOSE`]'s lock held, so windows are placed one at a time.
fn window_card_for(size: u64, kind: WindowKind) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let video = host.video_memory().map(|[budget, used, ..]| (budget, used));
    let place = window_place(
        size,
        kind,
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
        WINDOW_PLAIN_BYTES.load(Ordering::Relaxed),
        most,
        window_plain_most(),
        video,
        window_hundredths(),
    );
    WINDOW_PLACED[place as usize].fetch_add(1, Ordering::Relaxed);
    if place != WindowPlace::Card {
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_PLACED[WindowPlace::Card as usize].fetch_sub(1, Ordering::Relaxed);
        WINDOW_PLACED[WindowPlace::NoRoom as usize].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    if kind == WindowKind::Plain {
        WINDOW_PLAIN_BYTES.fetch_add(size, Ordering::Relaxed);
        WINDOW_PLACED[4].fetch_add(1, Ordering::Relaxed);
    }
    buffer
}

/// The bytes of [`window_card_most`] no window on the card holds yet: with
/// [`card_room_kept_on`], the texture queue leaves them free as it does for
/// card copies of title buffers. 0 without windows on the card.
fn window_room_kept() -> u64 {
    window_card_most().saturating_sub(WINDOW_CARD_BYTES.load(Ordering::Relaxed))
}

/// With the frame line: where windows went ([`window_card_most`]).
/// Nothing without windows on the card.
pub(crate) fn window_card_line() {
    let most = window_card_most();
    if most == 0 || !cards() {
        return;
    }
    let n = |i: usize| WINDOW_PLACED[i].load(Ordering::Relaxed);
    tracing::info!(
        "windows outside buffers on the card (VICTORY_CARD_WINDOWS_MB={}, VICTORY_CARD_WINDOWS_PLAIN_MB={}): {} MB alive, {} MB of \
         them plain; made since the start: {} on the card ({} plain), in the PC's memory {} for want of the card's budget \
         (line {} %), {} with the windows' room full, {} with the plain windows' part full; small title buffers folded into a \
         window on the card {}, into one in the PC's memory {}; windows on the card shaders wrote, let go so far: {}; room the \
         texture queue keeps for windows: {} MB",
        most >> 20,
        window_plain_most().map_or_else(|| "unset".to_string(), |b| (b >> 20).to_string()),
        WINDOW_CARD_BYTES.load(Ordering::Relaxed) >> 20,
        WINDOW_PLAIN_BYTES.load(Ordering::Relaxed) >> 20,
        n(0),
        n(4),
        n(1),
        window_hundredths(),
        n(2),
        n(3),
        n(5),
        n(6),
        n(7),
        if card_room_kept_on() { window_room_kept() >> 20 } else { 0 }
    );
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let queued = std::mem::take(&mut *CARD_QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
    let mut out = Vec::with_capacity(queued.len());
    if queued.is_empty() {
        return out;
    }
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for at in queued {
        let shadow = CARDED.lock().unwrap_or_else(|e| e.into_inner()).get(&at).and_then(std::sync::Weak::upgrade);
        let Some(shadow) = shadow else {
            continue;
        };
        let Some(c) = shadow.card.as_ref() else {
            continue;
        };
        let ranges = {
            let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
            // Under `dirty`'s lock: a change after this queues the copy again.
            c.queued.store(false, Ordering::Release);
            let ranges = std::mem::take(&mut *dirty);
            if relay() {
                let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                sent.retain(|s| s.2 > fetched);
                sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
            }
            ranges
        };
        if !ranges.is_empty() {
            out.push((shadow, joined(ranges)));
        }
    }
    out
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::with_capacity(runs.len());
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// The fetch inside flights (`CARD_FETCH` in host.rs) copies each piece
    /// from `inflight_piece_from` on: what the merge takes of the piece lies
    /// in that slot.
    #[test]
    fn a_piece_fetched_in_flight_fits_its_slot() {
        let slot = crate::host::INFLIGHT_SLOT as usize;
        for start in [0usize, 4096, 7, PIECE - 16, PIECE - 3, 3 * PIECE + 0x1f09, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    let at = crate::host::inflight_piece_from(&span, i);
                    assert_eq!(at % 16, 0);
                    assert!(lo >= at && hi - at <= slot, "{start:#x} {from} {to} piece {i}: {lo}..{hi} from {at}");
                }
            }
        }
    }

    /// The slots are a power of two, one per 64 KiB asked, within the
    /// shader's 32-bit offsets.
    #[test]
    fn inflight_slots_are_a_power_of_two() {
        use crate::host::{INFLIGHT_SLOT, inflight_slots};
        assert_eq!(inflight_slots(64 << 20), 1024);
        assert_eq!(inflight_slots(100 << 20), 1024);
        assert_eq!(inflight_slots(1), 1);
        assert_eq!(inflight_slots(1 << 20), 16);
        let most = inflight_slots(u64::MAX);
        assert!(most.is_power_of_two() && u64::from(most) * INFLIGHT_SLOT <= 1 << 32);
    }

    /// Tickets drawn and landed in order, the mark raised as the landing
    /// raises it (every ticket a landed flight drew), through the counter's
    /// wrap with the slots the default gives: no two tickets in the air
    /// that got a slot share one, slots are still given after the wrap, and
    /// the mark follows the counter.
    #[test]
    fn inflight_tickets_never_share_a_slot_across_the_wrap() {
        use crate::host::{inflight_gets_slot, inflight_raise, inflight_slots};
        let slots = inflight_slots(64 << 20);
        let mut landed = u32::MAX - 3000;
        let mut next = landed;
        // Flights of 1 to 700 flagged pieces, up to three in the air:
        // (tickets drawn, those that got a slot).
        let mut air: std::collections::VecDeque<(Vec<u32>, Vec<u32>)> = Default::default();
        let mut after_wrap = 0;
        for flight in 0..40u32 {
            let drawn: Vec<u32> = (0..1 + flight * 37 % 700).map(|i| next.wrapping_add(i)).collect();
            next = next.wrapping_add(drawn.len() as u32);
            let slotted: Vec<u32> = drawn.iter().copied().filter(|&k| inflight_gets_slot(k, landed, slots)).collect();
            after_wrap += slotted.iter().filter(|&&k| k < 1 << 20).count();
            air.push_back((drawn, slotted));
            let mut used: Vec<u32> = air.iter().flat_map(|a| a.1.iter()).map(|k| k % slots).collect();
            let n = used.len();
            used.sort_unstable();
            used.dedup();
            assert_eq!(used.len(), n, "flight {flight}: two tickets in the air share a slot");
            if air.len() == 3
                && let Some((drawn, _)) = air.pop_front()
            {
                for k in drawn {
                    landed = inflight_raise(landed, k);
                }
            }
        }
        while let Some((drawn, _)) = air.pop_front() {
            for k in drawn {
                landed = inflight_raise(landed, k);
            }
        }
        assert!(next < 1 << 20, "the counter wrapped");
        assert!(after_wrap > 0, "slots after the wrap");
        assert_eq!(landed, next);
        // Raised in wrapping order, never back.
        assert_eq!(inflight_raise(u32::MAX - 1, u32::MAX), 0);
        assert_eq!(inflight_raise(5, 2), 5);
        assert_eq!(inflight_raise(u32::MAX - 1, 3), 4);
        assert!(!inflight_gets_slot(3, 4, 8));
    }

    /// Flights 5, 6, 7 in the air with the fetch inside flights: 5 lands
    /// the old way with the queue's count at 7. The title's byte that went
    /// up in send 7 must still be told apart when 6 lands from its slot
    /// (its merge leaves out sends after 6), so send 7's note must outlive
    /// the mark (`card_dirty` keeps notes above it, `card_merge_relay`
    /// leaves out those above its "fetched after").
    #[test]
    fn a_fetch_the_old_way_keeps_the_notes_flights_in_the_air_need() {
        use crate::host::fallback_fetched_mark;
        let notes = [5u64, 6, 7];
        let mark = fallback_fetched_mark(true, 7, Some(5));
        let kept: Vec<u64> = notes.iter().copied().filter(|&s| s > mark).collect();
        assert!(kept.iter().any(|&s| s > 6), "send 7's note was dropped before flight 6 merged");
        assert_eq!(mark, 5);
        // Without the switch every later merge fetches after 7: as before.
        assert_eq!(fallback_fetched_mark(false, 7, Some(5)), 7);
        assert_eq!(fallback_fetched_mark(true, 7, None), 0);
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(Vec<((usize, usize), u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        match self.0.iter_mut().find(|f| f.0 == range) {
            Some(f) => {
                if f.2 != number {
                    f.1 += 1;
                    f.2 = number;
                }
            }
            None => self.0.push((range, 1, number)),
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.iter().position(|f| f.0 == *range) {
                Some(at) => {
                    self.0[at].1 = self.0[at].1.saturating_sub(1);
                    if self.0[at].1 == 0 {
                        self.0.swap_remove(at);
                        free.push(*range);
                    }
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// The runs of 4-byte words of title memory (cut on its addresses;
/// `read` and `merged` are of the memory at `address`) that hold a byte in
/// which `merged` differs from `read`, as (offset, bytes) in order to
/// `put`. A shader stores words, so these are what the card wrote; every
/// other byte of `merged` is the title's as it was read.
fn word_runs(address: usize, read: &[u8], merged: &[u8], mut put: impl FnMut(usize, usize)) {
    let n = read.len().min(merged.len());
    let mut i = 0;
    while i < n {
        // Equal bytes are passed over, 32 at a time while they last.
        match first_difference(&read[i..n], &merged[i..n]) {
            Some(d) => i += d,
            None => break,
        }
        // From the word that holds this byte (or the stretch's first
        // byte) to the end of the last word in a row that holds one.
        let first = i - ((address + i) & 3).min(i);
        let mut end = first;
        while end < n {
            let word = (((address + end) | 3) + 1 - address).min(n);
            if read[end..word] == merged[end..word] {
                break;
            }
            end = word;
        }
        put(first, end - first);
        i = end;
    }
}

/// Whether the merges that write a stretch of title memory back
/// ([`Shadow::relay_merge`], [`Shadow::card_merge`],
/// [`Shadow::card_merge_relay`]) look, right before that write, for title
/// bytes it is about to put back to older values (`VICTORY_MERGE_RACE=1`;
/// off by default). Logging only: [`merge_race`].
fn merge_race_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_RACE").is_some_and(|v| v == "1"))
}

/// [`merge_race`]'s sums. Of frame `frame`, and in `total` since the
/// start: stretches written back, their bytes, title bytes put back to
/// older values, bytes the title and the card both changed, stretches with
/// either, the runs a write of the card's words alone makes
/// ([`word_runs`]) and their bytes. `said`: the frame's first stretches
/// with either. `quiet`: frames since the last line.
struct MergeRace {
    frame: u64,
    now: [u64; 7],
    said: Vec<String>,
    total: [u64; 7],
    quiet: u64,
}

static MERGE_RACE: Mutex<MergeRace> =
    Mutex::new(MergeRace { frame: 0, now: [0; 7], said: Vec::new(), total: [0; 7], quiet: 0 });

/// With [`merge_race_on`], right before a merge writes `merged` over title
/// memory at `address` (a stretch of the copy of the title buffer `copy`:
/// start and bytes): title memory is read once more and compared with
/// `read`, what the merge read of it before. A byte that changed in
/// between and that the write-back stores with its value as first read
/// (the card did not change it) is a title byte put back to an older
/// value; one the write-back stores with the card's byte is one both
/// changed. Only bytes the write-back stores are looked at. Summed per
/// frame; a line for every frame that has any, and one every 100 frames
/// whatever it holds, so that "none" is said, not assumed.
///
/// A lower bound: a title write that lands after this read (while the
/// write-back itself runs) is not seen, nor one that wrote a byte and then
/// its old value again. Costs one more read and two compares of every
/// stretch written back, on the thread that merges.
fn merge_race(read: Option<&[u8]>, copy: (u64, u64), address: usize, merged: &[u8], which: &'static str) {
    if !merge_race_on() {
        return;
    }
    let Some(read) = read else {
        return;
    };
    let n = read.len().min(merged.len());
    let (read, merged) = (&read[..n], &merged[..n]);
    let mut runs: Vec<(usize, usize)> = Vec::new();
    word_runs(address, read, merged, |off, len| runs.push((off, len)));
    let whole = [(0, n)];
    let looked: &[(usize, usize)] = &whole;
    let mut again = vec![0u8; n];
    let (mut put_back, mut both, mut first) = (0u64, 0u64, None);
    if crate::host::read_into(address as *const u8, &mut again) {
        for &(off, len) in looked {
            for i in off..off + len {
                if again[i] == read[i] || again[i] == merged[i] {
                    continue;
                }
                if merged[i] == read[i] {
                    put_back += 1;
                    first.get_or_insert(i);
                } else {
                    both += 1;
                }
            }
        }
    }
    let frame = crate::frame::current();
    let mut race = MERGE_RACE.lock().unwrap_or_else(|e| e.into_inner());
    if race.frame != frame {
        race.quiet += 1;
        if race.now[4] > 0 || race.quiet >= 100 {
            tracing::info!(
                frame = race.frame,
                stretches = race.now[0],
                stretch_bytes = race.now[1],
                put_back = race.now[2],
                both_changed = race.now[3],
                stretches_hit = race.now[4],
                word_runs = race.now[5],
                word_run_bytes = race.now[6],
                stretches_since_start = race.total[0],
                stretch_bytes_since_start = race.total[1],
                put_back_since_start = race.total[2],
                both_changed_since_start = race.total[3],
                stretches_hit_since_start = race.total[4],
                word_runs_since_start = race.total[5],
                word_run_bytes_since_start = race.total[6],
                first = ?race.said,
                "merge race: title bytes that changed between a merge's read of title memory and its write-back of what shaders wrote, in this frame (VICTORY_MERGE_RACE=1)"
            );
            race.quiet = 0;
        }
        race.frame = frame;
        race.now = [0; 7];
        race.said.clear();
    }
    let hit = u64::from(put_back + both > 0);
    let run_bytes: u64 = runs.iter().map(|r| r.1 as u64).sum();
    let add = [1, n as u64, put_back, both, hit, runs.len() as u64, run_bytes];
    for (i, v) in add.iter().enumerate() {
        race.now[i] += v;
        race.total[i] += v;
    }
    if hit > 0 && race.said.len() < 8 {
        race.said.push(format!(
            "{which}: copy {:#x}+{:#x} stretch {address:#x}+{n:#x}: {put_back} put back (first at {:#x}), {both} both changed",
            copy.0,
            copy.1,
            address + first.unwrap_or(0)
        ));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// When a snapshot buffer was last taken from or given back to [`POOL`]
/// ([`crate::host::moment`]), for [`let_go_idle_snapshots`]. Written with
/// the pool's lock held, so a sweep sees the latest use.
static POOL_USED: AtomicU64 = AtomicU64::new(0);

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24). A new buffer is made without the pool's
/// lock (Vice-Tay #58).
fn pooled(n: usize) -> Vec<u8> {
    let reused = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        POOL_USED.store(crate::host::moment(), Ordering::Relaxed);
        let most = n.saturating_mul(4).max(1 << 20);
        pool.iter()
            .enumerate()
            .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i)
            .map(|i| pool.swap_remove(i))
    };
    let mut v = reused.unwrap_or_else(|| Vec::with_capacity(n));
    v.clear();
    v
}

/// Returns a snapshot buffer to the pool: at most 8 kept, the largest, and
/// of those the largest one and the next ones up to `KEPT` bytes in all.
/// What goes is given back to the kernel without the pool's lock (it takes
/// milliseconds for a big buffer; Vice-Tay #58).
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    POOL_USED.store(crate::host::moment(), Ordering::Relaxed);
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(8) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

/// What [`POOL`] keeps while the host is short of memory (under 4 GiB of
/// physical memory free): the smallest buffers, up to this many bytes in
/// all. They are the ones asked for most, and the large ones are what
/// fills the 512 MiB.
const POOL_PRESSURED_KEPT: usize = 32 << 20;

/// With [`shadow_fast`]: lets go of the snapshot buffers [`POOL`] keeps
/// when nobody wants them. Only [`give_back`] trimmed the pool, and only
/// when another buffer came back, so once snapshots stopped the last 512
/// MiB stayed for the rest of the run, low memory or not. Now, idle for the
/// time the other host caches wait ([`crate::host::ram_idle_ms`]) and four
/// frames, all of it goes; while the host is short of memory all but
/// [`POOL_PRESSURED_KEPT`] goes, the largest first. Called by the
/// once-a-second sweep ([`let_go_idle`]). From Vice-Tay #41 (`bd27027`,
/// welisonzika14-jpg; `4ff4ea1`, TaynanGT).
fn let_go_idle_snapshots() {
    const IDLE_FRAMES: u64 = 4;
    const GIB: u64 = 1 << 30;
    let avail = crate::host::available_physical_ram();
    let idle_ms = crate::host::ram_idle_ms(avail);
    let pressured = avail.is_some_and(|a| a < 4 * GIB);
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.is_empty() {
            return;
        }
        let idle = crate::host::long_ago(POOL_USED.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES);
        let Some(most) = snapshots_to_keep(idle, pressured) else {
            return;
        };
        trim_pool(&mut pool, most)
    };
    // (Given back to the kernel without the lock.)
    drop(gone);
}

/// How many bytes of snapshot buffers [`POOL`] may keep: none once idle,
/// [`POOL_PRESSURED_KEPT`] while the host is short of memory, otherwise
/// what [`give_back`] keeps (`None`: nothing to do).
fn snapshots_to_keep(idle: bool, pressured: bool) -> Option<usize> {
    if idle {
        Some(0)
    } else if pressured {
        Some(POOL_PRESSURED_KEPT)
    } else {
        None
    }
}

/// Keeps the smallest buffers of `pool`, up to `most` bytes of capacity in
/// all, and returns the others (largest first) for the caller to free.
fn trim_pool(pool: &mut Vec<Vec<u8>>, most: usize) -> Vec<Vec<u8>> {
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let mut total = 0usize;
    let mut keep = 0;
    for v in pool.iter().rev() {
        total = total.saturating_add(v.capacity());
        if total > most {
            break;
        }
        keep += 1;
    }
    let first_kept = pool.len() - keep;
    let kept = pool.split_off(first_kept);
    std::mem::replace(pool, kept)
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    fn sizes(pool: &[Vec<u8>]) -> Vec<usize> {
        pool.iter().map(Vec::capacity).collect()
    }

    #[test]
    fn trimming_keeps_the_smallest_up_to_the_limit() {
        let mut pool: Vec<Vec<u8>> = [8usize, 1, 4, 2].iter().map(|&n| Vec::with_capacity(n << 20)).collect();
        let gone = trim_pool(&mut pool, 7 << 20);
        assert_eq!(sizes(&pool), [4 << 20, 2 << 20, 1 << 20]);
        assert_eq!(sizes(&gone), [8 << 20]);
    }

    #[test]
    fn trimming_to_nothing_empties_the_pool() {
        let mut pool: Vec<Vec<u8>> = [3usize, 1].iter().map(|&n| Vec::with_capacity(n << 20)).collect();
        let gone = trim_pool(&mut pool, 0);
        assert!(pool.is_empty());
        assert_eq!(sizes(&gone), [3 << 20, 1 << 20]);
    }

    #[test]
    fn a_buffer_past_the_limit_goes_even_alone() {
        let mut pool = vec![Vec::<u8>::with_capacity(600 << 20)];
        let gone = trim_pool(&mut pool, POOL_PRESSURED_KEPT);
        assert!(pool.is_empty());
        assert_eq!(gone.len(), 1);
    }

    #[test]
    fn the_pool_is_kept_unless_idle_or_short_of_memory() {
        assert_eq!(snapshots_to_keep(true, false), Some(0));
        assert_eq!(snapshots_to_keep(true, true), Some(0));
        assert_eq!(snapshots_to_keep(false, true), Some(POOL_PRESSURED_KEPT));
        assert_eq!(snapshots_to_keep(false, false), None);
    }
}

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6);
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                WIDE_WORKER.set(true);
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    workers.more.notify_all();
    let started = std::time::Instant::now();
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => job(),
            None => break,
        }
    }
    let waiting = std::time::Instant::now();
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        if wide_compare_everywhere() {
            // The jobs in the air may have handed pieces on
            // ([`wide_helped`]): this thread runs what waits in the queue
            // while it waits (it holds no copy's lock here).
            drop(n);
            let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            match job {
                Some(job) => job(),
                None => {
                    let n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                    if *n > 0 {
                        let _ = left.1.wait_timeout(n, std::time::Duration::from_micros(200));
                    }
                }
            }
            n = left.0.lock().unwrap_or_else(|e| e.into_inner());
        } else {
            n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
        }
    }
    drop(n);
    if !WIDE_WORKER.get() {
        let now = std::time::Instant::now();
        WIDE_WAITS[0].fetch_add((waiting - started).as_micros() as u64, Ordering::Relaxed);
        WIDE_WAITS[1].fetch_add((now - waiting).as_micros() as u64, Ordering::Relaxed);
        WIDE_WAITS[4].fetch_add(1, Ordering::Relaxed);
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// As [`wide`], for a caller that holds a lock of a copy
/// ([`Shadow::copy_stale`]): it runs the last of `jobs` itself and waits
/// for the others without taking work off the queue, since what other
/// callers put there may want the lock it holds.
fn wide_apart(mut jobs: Vec<Job>) {
    let Some(own) = jobs.pop() else {
        return;
    };
    if jobs.is_empty() {
        own();
        return;
    }
    let workers = workers();
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    workers.more.notify_all();
    own();
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// As [`wide_apart`], from any thread, the kept ones too
/// ([`wide_compare_everywhere`]): `jobs` wait in a queue of their own; a
/// ticket for each but one goes to the kept threads, and a ticket runs
/// jobs of that queue while there are any. This thread runs them too, and
/// then waits only for the jobs other threads have begun. It takes no other
/// work (it may hold a lock that other work wants), and the jobs it waits
/// for take none of its locks and wait for nothing, so the wait ends however
/// busy the kept threads are.
fn wide_helped(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    type Own = Arc<(Mutex<(std::collections::VecDeque<Job>, usize)>, std::sync::Condvar)>;
    let n = jobs.len();
    // The jobs not taken yet, and those not done.
    let own: Own = Arc::new((Mutex::new((jobs.into(), n)), std::sync::Condvar::new()));
    let run_own = |own: &Own| loop {
        let job = own.0.lock().unwrap_or_else(|e| e.into_inner()).0.pop_front();
        let Some(job) = job else { break };
        job();
        let mut state = own.0.lock().unwrap_or_else(|e| e.into_inner());
        state.1 -= 1;
        if state.1 == 0 {
            own.1.notify_all();
        }
    };
    let workers = workers();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for _ in 1..n {
            let own = own.clone();
            queue.push_back(Box::new(move || run_own(&own)));
        }
    }
    workers.more.notify_all();
    run_own(&own);
    let waiting = std::time::Instant::now();
    let mut state = own.0.lock().unwrap_or_else(|e| e.into_inner());
    while state.1 > 0 {
        state = own.1.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    drop(state);
    if !WIDE_WORKER.get() {
        WIDE_WAITS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    WIDE_WAITS[3].fetch_add(n as u64, Ordering::Relaxed);
}

/// Since the last frame-rate line, of the submitting thread's [`wide`]
/// calls: the time it ran jobs itself, the time it then stood waiting for
/// jobs on the kept threads (the slowest of them: the frame line's "copies"
/// counts that time too); of [`wide_helped`]: the submitting thread's wait
/// after its own pieces, and the pieces handed out from any thread. In
/// microseconds, and counts.
pub(crate) static WIDE_WAITS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`WIDE_WAITS`], taken: (own ms, waited ms, helped wait ms, pieces,
/// wide calls), summed.
pub(crate) fn wide_waits_taken() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| WIDE_WAITS[i].swap(0, Ordering::Relaxed))
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// Held by [`take_snapshots`] from the moment it empties [`SNAPS`] until
/// its copies are done, so that a caller that finds [`SNAPS`] empty also
/// knows no other caller is still copying what it took from there.
///
/// Lock order: `Host::submitted` (the only caller, `Host::submit_with`,
/// holds it), then `SNAPPING`, then `SNAPS` (held only to empty it, and
/// released before the copies start), then the locks inside [`wide`].
/// `SNAPS` is a leaf: under it nothing else is locked and nothing is
/// dropped (`Shadow::writing` takes it last, after `pending` and `before`;
/// `Drop for Shadow` takes it alone). Nothing takes `SNAPPING` but
/// `take_snapshots`, which is never called from a job of [`wide`], so a
/// job that [`wide`] runs here (also another caller's) cannot wait for it:
/// a `Shadow` dropped in such a job only takes `SNAPS`.
static SNAPPING: Mutex<()> = Mutex::new(());

/// Host copies dropped while [`SNAPS`] held snapshot ranges of other copies
/// (each of them, before the fix, took and copied those ranges itself, on
/// its own thread, while the submission that queued them went on to the
/// card), and ranges of their own they took out of the queue (none
/// expected: the lists being prepared hold the copies whose ranges are
/// queued).
static DROP_SNAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch. Returns only when every snapshot
/// noted before the call has been taken, also one another caller emptied
/// out of [`SNAPS`] ([`SNAPPING`]).
pub(crate) fn take_snapshots() {
    let _snapping = SNAPPING.lock().unwrap_or_else(|e| e.into_inner());
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// For [`Drop for Shadow`]: takes the ranges that go into the copy's own
/// snapshot `[snapshot, snapshot + len)` (its `before`, an allocation no
/// other copy shares; mappings of two copies could overlap, snapshots
/// cannot) out of [`SNAPS`] and leaves the others for the submission that
/// noted them. A snapshot of a copy that goes is never compared, and its
/// memory goes with it, so its ranges are dropped, not copied. Locks only
/// [`SNAPS`], never [`SNAPPING`]: a copy can be dropped on any thread, also
/// in a job that [`wide`] runs for the holder of [`SNAPPING`], or with
/// other locks held.
fn forget_snapshots(snapshot: usize, len: usize) {
    let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
    if snaps.is_empty() {
        return;
    }
    let before = snaps.len();
    snaps.retain(|&(_, dst, _)| !(snapshot <= dst && dst < snapshot + len));
    let own = before - snaps.len();
    DROP_SNAPS[0].fetch_add(u64::from(!snaps.is_empty()), Ordering::Relaxed);
    DROP_SNAPS[1].fetch_add(own as u64, Ordering::Relaxed);
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let [foreign, own] = [0, 1].map(|i| DROP_SNAPS[i].swap(0, Ordering::Relaxed));
    if foreign + own > 0 {
        tracing::info!(
            "host copies dropped while another submission's snapshots were queued, per frame: {:.2} (each took and copied \
             them on its own thread before the snapshot fix; now left to the submission), {:.2} queued ranges of the \
             dropped copies' own, dropped",
            foreign as f64 / frames,
            own as f64 / frames,
        );
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Since the last frame-rate line: why [`Shadow::merge_under_writes`] could
/// not put the title's bytes in and the flights were settled: the copy is
/// not write-watched; neither the write watch nor the guards could say what
/// the title wrote; more changed runs than allowed (`VICTORY_MERGE_RUNS`);
/// no snapshot to compare with.
static MERGE_WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`MERGE_WHY`], taken.
pub(crate) fn merge_why_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| MERGE_WHY[i].swap(0, Ordering::Relaxed))
}

/// `runs` (in order) with those a gap of `gap` bytes or fewer apart made
/// one run, the gap's bytes included.
fn joined_over(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, n) in runs {
        match out.last_mut() {
            Some(last) if at - (last.0 + last.1) <= gap => last.1 = at + n - last.0,
            _ => out.push((at, n)),
        }
    }
    out
}

/// The gap, in bytes, over which the title bytes put into a copy in the
/// card's memory under flights' shader writes are joined into one run
/// (`VICTORY_MERGE_GAP`, 0 to 64; 0 by default: only the bytes the title
/// changed go up, as before).
///
/// Run 219: the title rewrites some hundred pages of its big buffer a
/// frame while flights that may write that buffer are in the air, and
/// byte by byte the new content differs from the old in 38,000 runs a
/// frame (equal bytes in between, mostly zeros), far over the 512 runs a
/// submission may send, so the flights were settled twice a frame, 50 ms
/// of the submitting thread. Joined over small gaps the same pages are a
/// few runs.
///
/// What it gives up: a gap byte is equal in title memory and on the CPU
/// side of the copy, and goes up with its run. If a flight in the air
/// wrote exactly that byte on the card (a shader store within `gap` bytes
/// between two bytes the title changed in the same frame), the store is
/// overwritten with the old value, and no compare finds it. Exact (0) is
/// the default for that reason.
fn merge_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_MERGE_GAP").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(64)))
}

/// Whether a refresh of a copy in the card's memory stores and sends on
/// only the bytes that differ from the copy's CPU side
/// (`VICTORY_COPY_CHANGED=1`; `alt`: twenty seconds with, twenty without,
/// in turn, each change said in the log). Off by default.
///
/// Why: the write watch and the guards say which pages the title wrote
/// to, 4 KiB or 64 KiB at a time, not which bytes changed. A refresh
/// copied every such page into the copy's CPU side and noted all of it
/// for the card: about 78 MB a frame crossed to the card and their 64 KiB
/// pieces were hashed again there (the layer's "sync" lists, 13 to 20 ms
/// of the card a frame), for pages of which the title had changed a few
/// bytes, or had written the same bytes again. The CPU side holds what
/// the card's side holds outside the ranges shaders are writing (which a
/// refresh leaves alone), so bytes that are equal there need not go.
fn copy_changed() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_COPY_CHANGED").as_deref() {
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
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "copies in the card's memory are refreshed by what differs from now (VICTORY_COPY_CHANGED=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

/// Since the start, with [`copy_changed`]: bytes of title memory read,
/// bytes that went on, their stretches, and the refreshes.
static COPY_CHANGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The chunk a refresh by what differs compares at a time
/// ([`changed_chunks`]): whole chunks go on, so that the compare is the
/// machine's compare of two blocks and a refresh makes a few stretches,
/// not forty (run 254: found byte by byte, the stretches cost the
/// submitting thread more than the card gained). A chunk holds at most
/// this many equal bytes beside a changed one: four times the gap the
/// merges under flights join by, which is why this form is not used for
/// ranges a flight's shaders are writing (they never come here: a refresh
/// leaves them alone, and `Shadow::copy_stale` is given whole pages).
const COPY_CHANGED_CHUNK: usize = 256;

/// The stretches of `now` that differ from `was` (of one length), in
/// whole chunks of `chunk` bytes (the last one shorter), as (offset,
/// bytes) in order, chunks side by side made one stretch.
fn changed_chunks(now: &[u8], was: &[u8], chunk: usize) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut at = 0;
    while at < n {
        let len = chunk.min(n - at);
        if now[at..at + len] != was[at..at + len] {
            match out.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += len,
                _ => out.push((at, len)),
            }
        }
        at += len;
    }
    out
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The step a refresh that compares ([`refresh_compare`]) takes or leaves
/// whole: the kernel's page, which is as fine as its write watch tells.
const CHUNK: usize = 4 << 10;

/// Into `runs`, emptied first: the runs of whole `chunk`-byte steps of
/// `now` (the last step may be shorter) holding a byte that differs from
/// `was` (of one length), as (offset, bytes) in order, steps next to each
/// other joined.
fn changed_chunks_into(now: &[u8], was: &[u8], chunk: usize, runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    let n = now.len().min(was.len());
    let fast = shadow_fast();
    let mut at = 0;
    while at < n {
        let m = chunk.min(n - at);
        if if fast { differs(&now[at..at + m], &was[at..at + m]) } else { now[at..at + m] != was[at..at + m] } {
            match runs.last_mut() {
                Some(last) if last.0 + last.1 == at => last.1 += m,
                _ => runs.push((at, m)),
            }
        }
        at += m;
    }
}

/// Whether two slices of one length differ: with AVX2, 128 bytes a step
/// with no early exit inside a step (a refresh compares 4 KiB steps that
/// mostly match), else the slices' own compare (the C library's `memcmp`,
/// Wine's under Proton). With [`shadow_fast`]; from Vice-Tay #192's AVX2
/// `Shadow::take` (`db28bb8`).
fn differs(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2; the lengths are the same.
        return unsafe { differs_avx2(a, b) };
    }
    a != b
}

/// # Safety
/// AVX2, and two slices of one length.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn differs_avx2(a: &[u8], b: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut i = 0;
    while i + 128 <= n {
        // SAFETY: inside both slices (`i + 128 <= n`).
        let any = unsafe {
            let x0 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(i).cast()), _mm256_loadu_si256(pb.add(i).cast()));
            let x1 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(i + 32).cast()), _mm256_loadu_si256(pb.add(i + 32).cast()));
            let x2 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(i + 64).cast()), _mm256_loadu_si256(pb.add(i + 64).cast()));
            let x3 = _mm256_xor_si256(_mm256_loadu_si256(pa.add(i + 96).cast()), _mm256_loadu_si256(pb.add(i + 96).cast()));
            let x = _mm256_or_si256(_mm256_or_si256(x0, x1), _mm256_or_si256(x2, x3));
            _mm256_testz_si256(x, x) == 0
        };
        if any {
            return true;
        }
        i += 128;
    }
    a[i..n] != b[i..n]
}

#[cfg(test)]
mod differs_tests {
    use super::differs;

    #[test]
    fn differs_says_what_the_slices_compare_says() {
        let was: Vec<u8> = (0..4096u32 + 77).map(|i| (i * 131 + 3) as u8).collect();
        for len in [0usize, 1, 31, 127, 128, 129, 255, 4096, 4096 + 77] {
            let a = &was[..len];
            assert!(!differs(a, a));
            for at in [0usize, 1, 31, 32, 63, 64, 95, 96, 127, 128, 200, 4095, 4096 + 76] {
                if at >= len {
                    continue;
                }
                let mut b = a.to_vec();
                b[at] ^= 0x80;
                assert!(differs(a, &b), "len {len} at {at}");
            }
        }
    }
}

/// Whether a refresh compares the pages the write watch names with the
/// copy before it takes them (`VICTORY_REFRESH_COMPARE=1`; off by
/// default), and takes only the 4 KiB steps that differ
/// ([`Shadow::copy_changed`]). The watch is kept by 64 KiB page and names
/// a page for one byte written, and for our own writes as well: what a
/// landing puts into title memory is in the copy already, and the next
/// refresh took the page again and sent it up to the card.
///
/// In the world, with every copy in the card's memory: 96 to 105 MB a
/// frame of written pages, 11 to 12 MB of them different from the copy
/// (run st-t-rc). The bytes sent up to the card went from 98 MB a frame in
/// 797 ranges (run st-t-k, the same build without the switch) to 11 MB in
/// 494, and the frame from 71.5-73.6 ms to 68.3-72.2. The refresh itself
/// takes as long as before on the submitting thread (16 to 19 ms a frame):
/// a page is read and compared where it was read and written.
pub(crate) fn refresh_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_COMPARE").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of [`Shadow::copy_changed`]: bytes of
/// written pages read and compared, the bytes of them that differed and
/// were taken, and their runs.
static COMPARED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether this thread is one of those kept for the wide jobs.
pub(crate) fn on_wide_worker() -> bool {
    WIDE_WORKER.get()
}

/// The memory of the copies' part hashes made so far
/// (`VICTORY_REFRESH_PREFILTER`).
pub(crate) static PART_TABLE_BYTES: AtomicU64 = AtomicU64::new(0);

/// [`COMPARED`], taken.
pub(crate) fn compared_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| COMPARED[i].swap(0, Ordering::Relaxed))
}

/// With [`refresh_compare`]: whether a refresh with [`WIDE_COMPARE`] bytes
/// or more to compare spreads them over the threads kept for the snapshots
/// (`VICTORY_WIDE_COMPARE=1`; off by default). The compare is bound by one
/// core's memory speed, as the snapshots were ([`wide_back`]).
///
/// `VICTORY_WIDE_COMPARE=2` ([`wide_compare_everywhere`]): also a refresh
/// that runs on one of the kept threads (a copy of a wide refresh,
/// `crate::host`'s `VICTORY_WIDE_REFRESH`, on by default) spreads its
/// compare, by [`wide_helped`]; with `1` such a refresh compares alone.
fn wide_compare() -> bool {
    wide_compare_mode() != 0
}

/// `VICTORY_WIDE_COMPARE`: 0 off, 1 from the submitting thread only, 2 from
/// every thread ([`wide_compare_everywhere`]).
fn wide_compare_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_WIDE_COMPARE").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// Whether a refresh's compare is spread from whichever thread runs it
/// (`VICTORY_WIDE_COMPARE=2`; off by default).
///
/// A submission's refreshes go a copy to a thread (`VICTORY_WIDE_REFRESH`),
/// and a copy's compare ran whole on the thread that took the copy: the
/// kept threads could not hand work on ([`wide_apart`] waits without
/// taking work, and with every kept thread waiting so, nothing would run
/// what they handed on). In the 1080p cell of ge-meeyao-next14-timeline-r1
/// the refreshes compared 128 MB of written pages a frame to take 8 MB, and
/// the submitting thread, at work 57 ms of a 58 ms frame, ran only about 29
/// ms of it: much of the rest it stood waiting for the copy with the most
/// written pages. With the switch the compare is cut into pieces of about
/// [`WIDE_COMPARE_JOB`] bytes on any thread ([`wide_helped`]): the thread
/// that holds the copy runs its own pieces, the others help, and it waits
/// only for pieces already being run. The same steps are read, compared
/// and taken, each by one thread, into the same copy: only who does them
/// changes.
pub(crate) fn wide_compare_everywhere() -> bool {
    wide_compare_mode() == 2
}

/// The bytes of written pages one refresh has to compare from which
/// [`wide_compare`] spreads them, and about how many go to a piece of work.
const WIDE_COMPARE: usize = 1 << 20;
const WIDE_COMPARE_JOB: usize = 256 << 10;

/// `runs` (each `[from, to)`) as pieces of work of about
/// [`WIDE_COMPARE_JOB`] bytes each: long runs cut at 64 KiB page
/// boundaries, short ones together.
fn compare_jobs(runs: &[(usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let mut jobs = Vec::new();
    let mut group: Vec<(usize, usize)> = Vec::new();
    let mut grouped = 0;
    for &(from, to) in runs {
        let mut at = from;
        while at < to {
            // To the page boundary that fills the piece, one page on at least.
            let stop = ((at + WIDE_COMPARE_JOB - grouped) / PAGE * PAGE).max((at / PAGE + 1) * PAGE).min(to);
            group.push((at, stop));
            grouped += stop - at;
            at = stop;
            if grouped >= WIDE_COMPARE_JOB {
                jobs.push(std::mem::take(&mut group));
                grouped = 0;
            }
        }
    }
    if !group.is_empty() {
        jobs.push(group);
    }
    jobs
}

/// What [`take_changed`] did with the stretches it was given: the runs
/// taken into the copy and the stretches that could not be read, both as
/// (address, bytes) in the order met, and the bytes compared.
#[derive(Default)]
struct Taken {
    runs: Vec<(usize, usize)>,
    unread: Vec<(usize, usize)>,
    compared: usize,
}

/// Reads title memory `[at, to)` a 64 KiB page at a time, compares it with
/// the copy's bytes for it at `held`, and puts the 4 KiB steps that differ
/// ([`CHUNK`]) into the copy; what it did is added to `out`. With `parts`
/// (the copy's hashes, [`crate::parthash`]) a whole 4 KiB part whose hash
/// is the one kept is left without a look at the copy
/// ([`take_page_prefiltered`]).
///
/// # Safety
/// `held` is valid for `to - at` bytes that nothing else reads or writes
/// meanwhile.
unsafe fn take_changed(at: usize, to: usize, held: *mut u8, out: &mut Taken, parts: Option<&crate::parthash::PartTable>) {
    let (mut title, mut steps) = COMPARED_ROOM.take();
    title.resize(PAGE, 0);
    let first = at;
    let mut at = at;
    let times = compare_times();
    while at < to {
        let n = (PAGE - at % PAGE).min(to - at);
        let page = &mut title[..n];
        let began = times.then(std::time::Instant::now);
        let read = crate::host::read_into(at as *const u8, page);
        if let Some(began) = began {
            COMPARE_TIMES[0].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if read {
            let began = times.then(std::time::Instant::now);
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at - first), n) };
            match parts {
                Some(parts) => {
                    let stats = take_page_prefiltered(page, held, at, parts, crate::parthash::mode(), &mut steps);
                    for (i, &v) in stats.iter().enumerate() {
                        if v != 0 {
                            crate::parthash::STATS[i].fetch_add(v, Ordering::Relaxed);
                        }
                    }
                }
                None => {
                    changed_chunks_into(page, held, CHUNK, &mut steps);
                    for &(r, m) in &steps {
                        held[r..r + m].copy_from_slice(&page[r..r + m]);
                    }
                }
            }
            for &(r, m) in &steps {
                match out.runs.last_mut() {
                    Some(last) if last.0 + last.1 == at + r => last.1 += m,
                    _ => out.runs.push((at + r, m)),
                }
            }
            out.compared += n;
            if let Some(began) = began {
                COMPARE_TIMES[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        } else {
            out.unread.push((at, n));
        }
        at += n;
    }
    if times {
        COMPARE_TIMES[3].fetch_add(1, Ordering::Relaxed);
    }
    COMPARED_ROOM.set((title, steps));
}

/// [`take_changed`]'s work on one page of title memory at `at` as read
/// (`page`) and the copy's bytes for it (`held`, of one length), with the
/// copy's part hashes: into `steps`, emptied first, the runs (offset,
/// bytes) put into the copy, steps next to each other joined.
///
/// The page is cut at 4 KiB lines of title memory. A whole part is hashed
/// where it lies in the cache; when [`crate::parthash::verdict`] says so it
/// is left as it is (the copy holds these bytes, see the module), else it
/// is compared and taken if it differs as without the hashes, and its hash
/// kept: the copy now holds exactly the bytes hashed. A part the page
/// holds only in part is compared and taken as before, and its hash
/// forgotten if bytes went in. Returns what it did, as
/// [`crate::parthash::STATS`] counts it.
fn take_page_prefiltered(
    page: &[u8],
    held: &mut [u8],
    at: usize,
    parts: &crate::parthash::PartTable,
    mode: crate::parthash::Mode,
    steps: &mut Vec<(usize, usize)>,
) -> [u64; 10] {
    use crate::parthash::{self as ph, PART, Verdict};
    steps.clear();
    let n = page.len().min(held.len());
    let (fast, frame) = (shadow_fast(), crate::frame::current());
    let mut stats = [0u64; 10];
    let push = |steps: &mut Vec<(usize, usize)>, r: usize, m: usize| match steps.last_mut() {
        Some(last) if last.0 + last.1 == r => last.1 += m,
        _ => steps.push((r, m)),
    };
    let mut r = 0;
    while r < n {
        let addr = at + r;
        let m = (PART - addr % PART).min(n - r);
        let (now, was) = (&page[r..r + m], &mut held[r..r + m]);
        let slot = if m == PART { parts.index(addr) } else { None };
        let Some(i) = slot else {
            stats[ph::NOT_WHOLE] += 1;
            if if fast { differs(now, was) } else { now != &was[..] } {
                parts.forget(addr, addr + m);
                was.copy_from_slice(now);
                parts.forget(addr, addr + m);
                push(steps, r, m);
            }
            r += m;
            continue;
        };
        let part: &[u8; PART] = now.try_into().expect("a whole part");
        let hash = ph::hash(part);
        stats[ph::HASHED] += 1;
        let (seen, kept, again) = parts.look(i, frame);
        stats[ph::AGAIN] += u64::from(again);
        let tick = if mode == ph::Mode::Check && kept == Some(hash) { MATCHES.fetch_add(1, Ordering::Relaxed) } else { 0 };
        match ph::verdict(mode, kept, hash, tick) {
            Verdict::Skip => stats[ph::SKIPPED] += 1,
            Verdict::Compare { matched } => {
                stats[if matched {
                    ph::MATCH_COMPARED
                } else if kept.is_some() {
                    ph::OTHER_HASH
                } else {
                    ph::NO_HASH
                }] += 1;
                if if fast { differs(now, was) } else { now != &was[..] } {
                    if matched {
                        stats[ph::WRONG] += 1;
                        let ever = ph::WRONG_EVER.fetch_add(1, Ordering::Relaxed) + 1;
                        if ever <= 16 || ever.is_power_of_two() {
                            tracing::warn!(
                                ever,
                                address = format_args!("{addr:#x}"),
                                "a 4 KiB part of title memory had the hash kept for the copy's bytes and differs from them \
                                 (VICTORY_REFRESH_PREFILTER): taken; with the switch at 1 it would have been left stale"
                            );
                        }
                    }
                    was.copy_from_slice(now);
                    stats[ph::TAKEN] += 1;
                    push(steps, r, m);
                }
                if !parts.keep(i, seen, hash) {
                    stats[ph::NOT_KEPT] += 1;
                }
            }
        }
        r += m;
    }
    stats
}

/// Parts whose hash was the one kept, since the start: numbers the checks
/// of `VICTORY_REFRESH_PREFILTER=check`.
static MATCHES: AtomicU64 = AtomicU64::new(0);

/// Whether refreshes that compare time their reads and compares and sort
/// their bytes by kind (`VICTORY_REFRESH_COMPARE_TIMES=1`; off by default):
/// one line a frame, for sizing [`crate::parthash`].
pub(crate) fn compare_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_COMPARE_TIMES").is_some_and(|v| v == "1"))
}

/// With [`compare_times`], since the last frame-rate line, on all threads:
/// nanoseconds reading title memory, nanoseconds comparing (and hashing)
/// and taking, unused, and stretches compared.
pub(crate) static COMPARE_TIMES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// With [`compare_times`], since the last frame-rate line: bytes of pages
/// taken before and written since, by kind: in copies in the card's memory,
/// in others; of pages the journal knows only whole (guards, our own
/// writes, or `VICTORY_PAGE_PARTS` off), of 4 KiB parts the kernel named;
/// and bytes of pages never taken, copied whole.
pub(crate) static COMPARE_KINDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`COMPARE_TIMES`] and [`COMPARE_KINDS`], taken.
pub(crate) fn compare_times_taken() -> ([u64; 4], [u64; 5]) {
    (
        std::array::from_fn(|i| COMPARE_TIMES[i].swap(0, Ordering::Relaxed)),
        std::array::from_fn(|i| COMPARE_KINDS[i].swap(0, Ordering::Relaxed)),
    )
}

#[cfg(test)]
mod helped_tests {
    use super::{Job, wide, wide_helped};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every kept thread runs a job that hands pieces on and waits for them
    /// (`wide_helped`), and more such jobs wait in the queue than there are
    /// kept threads: each still ends, every piece runs once, and nothing
    /// waits forever (the test fails after 60 s instead of hanging).
    #[test]
    fn pieces_handed_on_from_every_thread_all_run_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let ran = Arc::new(AtomicUsize::new(0));
            let outer: Vec<Job> = (0..24)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        let pieces: Vec<Job> = (0..(i % 7) + 1)
                            .map(|_| {
                                let ran = ran.clone();
                                Box::new(move || {
                                    std::hint::black_box((0..2_000u64).sum::<u64>());
                                    ran.fetch_add(1, Ordering::Relaxed);
                                }) as Job
                            })
                            .collect();
                        wide_helped(pieces);
                    }) as Job
                })
                .collect();
            wide(outer);
            let expected: usize = (0..24).map(|i| (i % 7) + 1).sum();
            tx.send((ran.load(Ordering::Relaxed), expected)).unwrap();
        });
        let (ran, expected) = rx.recv_timeout(std::time::Duration::from_secs(60)).expect("pieces handed on never finished");
        assert_eq!(ran, expected);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{
        CHUNK, PAGE, PIECE, SNAPS, Taken, WIDE_COMPARE_JOB, back_piece, changed_chunks,
        changed_chunks_into, changed_runs, compare_jobs, forget_snapshots, give_back, pooled,
        take_changed, take_page_prefiltered, take_snapshots,
    };
    use crate::parthash::{
        HASHED, MATCH_COMPARED, Mode, NO_HASH, NOT_WHOLE, OTHER_HASH, PART, PartTable, SKIPPED, TAKEN, WRONG,
    };

    /// A page as read and the copy's side: parts are compared and taken
    /// until their hash is kept, then left while the title's bytes keep
    /// their hash; a change of the title's, or of the copy's that is told,
    /// is compared and taken again; one that is not told is what a dry run
    /// finds.
    #[test]
    fn the_prefilter_leaves_only_parts_whose_hash_is_kept() {
        let at = 0x40_0000usize;
        let title: Vec<u8> = (0..PAGE).map(|i| (i * 131 + 3) as u8).collect();
        let mut held = title.clone();
        held[100] ^= 1;
        held[5 * PART + 7] ^= 2;
        let parts = PartTable::new(at, 2 * PAGE);
        let mut steps = Vec::new();
        let st = take_page_prefiltered(&title, &mut held, at, &parts, Mode::On, &mut steps);
        assert_eq!(held, title);
        assert_eq!(steps, vec![(0, PART), (5 * PART, PART)]);
        assert_eq!((st[HASHED], st[NO_HASH], st[TAKEN], st[SKIPPED]), (16, 16, 2, 0));
        // Nothing changed: all left.
        let st = take_page_prefiltered(&title, &mut held, at, &parts, Mode::On, &mut steps);
        assert!(steps.is_empty());
        assert_eq!((st[SKIPPED], st[TAKEN]), (16, 0));
        // The title changes a part.
        let mut title2 = title.clone();
        title2[3 * PART + 9] ^= 0x10;
        let st = take_page_prefiltered(&title2, &mut held, at, &parts, Mode::On, &mut steps);
        assert_eq!(steps, vec![(3 * PART, PART)]);
        assert_eq!((st[OTHER_HASH], st[SKIPPED], st[TAKEN]), (1, 15, 1));
        assert_eq!(held, title2);
        // The copy's side changes outside a compare, as every such write
        // tells it: compared, and the title's bytes taken back.
        parts.forget(at + 7 * PART, at + 7 * PART + 1);
        held[7 * PART] ^= 0xff;
        parts.forget(at + 7 * PART, at + 7 * PART + 1);
        let st = take_page_prefiltered(&title2, &mut held, at, &parts, Mode::On, &mut steps);
        assert_eq!(steps, vec![(7 * PART, PART)]);
        assert_eq!((st[NO_HASH], st[TAKEN]), (1, 1));
        assert_eq!(held, title2);
        // Not told: `On` leaves it (the hash is the bytes before)...
        held[9 * PART] ^= 0xff;
        let st = take_page_prefiltered(&title2, &mut held, at, &parts, Mode::On, &mut steps);
        assert_eq!((st[SKIPPED], st[WRONG]), (16, 0));
        assert_ne!(held, title2);
        // ...and a dry run finds the match that differs, and takes it.
        let st = take_page_prefiltered(&title2, &mut held, at, &parts, Mode::Dry, &mut steps);
        assert_eq!((st[SKIPPED], st[MATCH_COMPARED], st[WRONG], st[TAKEN]), (0, 16, 1, 1));
        assert_eq!(steps, vec![(9 * PART, PART)]);
        assert_eq!(held, title2);
    }

    /// A stretch that starts and ends inside parts: those two are compared
    /// as before, and a part that took bytes so has its hash forgotten.
    #[test]
    fn the_prefilter_compares_parts_not_whole_as_before() {
        let base = 0x40_0000usize;
        let parts = PartTable::new(base, 8 * PART);
        let whole: Vec<u8> = (0..4 * PART).map(|i| (i * 7 + 1) as u8).collect();
        let mut held = whole.clone();
        let mut steps = Vec::new();
        take_page_prefiltered(&whole, &mut held, base, &parts, Mode::On, &mut steps);
        assert!(parts.look(0, 0).1.is_some());
        // From 1000 bytes into part 0 to 1000 bytes into part 3.
        let (from, n) = (1000, 3 * PART);
        let mut title = whole[from..from + n].to_vec();
        title[10] ^= 1; // part 0, not whole here
        title[2 * PART] ^= 1; // part 2, whole
        title[n - 1] ^= 1; // part 3, not whole here
        let mut held_part = held[from..from + n].to_vec();
        let st = take_page_prefiltered(&title, &mut held_part, base + from, &parts, Mode::On, &mut steps);
        assert_eq!(held_part, title);
        assert_eq!((st[NOT_WHOLE], st[HASHED], st[TAKEN]), (2, 2, 1));
        let taken: Vec<(usize, usize)> = steps.clone();
        for (r, m) in [(10usize, 1usize), (2 * PART, 1), (n - 1, 1)] {
            assert!(taken.iter().any(|&(a, b)| a <= r && r + m <= a + b), "{r} in {taken:?}");
        }
        assert!(parts.look(0, 1).1.is_none(), "part 0 took bytes outside a hash");
        assert!(parts.look(3, 1).1.is_none(), "part 3 took bytes outside a hash");
    }

    #[test]
    fn changed_chunks_hold_every_changed_byte() {
        let was: Vec<u8> = (0..2000u32).map(|i| (i * 31 + 7) as u8).collect();
        for changes in [vec![], vec![0usize], vec![1999], vec![255, 256], vec![5, 300, 301, 1024, 1990]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x5A;
            }
            for chunk in [1usize, 64, 256, 4096] {
                let stretches = changed_chunks(&now, &was, chunk);
                let mut put = was.clone();
                for &(at, n) in &stretches {
                    assert!(at % chunk == 0 && n > 0 && at + n <= now.len());
                    put[at..at + n].copy_from_slice(&now[at..at + n]);
                }
                assert_eq!(put, now, "{changes:?} chunk {chunk}");
                // No stretch without a changed byte in each of its chunks, and none touching the next.
                assert!(stretches.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0));
                let chunks: usize = stretches.iter().map(|s| s.1.div_ceil(chunk)).sum();
                let mut changed: Vec<usize> = changes.iter().map(|c| c / chunk).collect();
                changed.dedup();
                assert_eq!(chunks, changed.len(), "{changes:?} chunk {chunk}");
            }
        }
        assert_eq!(changed_chunks(&[1, 2, 3], &[1, 2, 4], 256), [(0, 3)], "a last chunk shorter than the others");
    }

    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }

    /// The tests that queue snapshots, one at a time: the queue is global.
    static QUEUE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn queue_alone() -> std::sync::MutexGuard<'static, ()> {
        QUEUE.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn take_snapshots_flushes_queued_snaps_before_release() {
        let _alone = queue_alone();
        let src = vec![0x5Au8; 64 << 10];
        let mut dst = pooled(32 << 10);
        // SAFETY: `pooled` returns a Vec of at least 32 KiB capacity.
        unsafe { dst.set_len(32 << 10) };
        SNAPS.lock().unwrap_or_else(|e| e.into_inner()).push((
            src.as_ptr() as usize,
            dst.as_mut_ptr() as usize,
            32 << 10,
        ));
        take_snapshots();
        assert!(dst.iter().all(|&b| b == 0x5A));
        assert!(SNAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        give_back(dst);
    }

    /// A `take_snapshots` that finds the queue empty because another
    /// thread emptied it returns only once that thread's copies are done
    /// (review P1-a: the submission went to the card while a dropped copy's
    /// thread was still taking its snapshots).
    #[test]
    fn take_snapshots_waits_for_a_take_on_another_thread() {
        const LEN: usize = 64 << 20;
        let _alone = queue_alone();
        for round in 0..4u8 {
            let src = vec![0xA0 | round; LEN];
            let mut dst = vec![0u8; LEN];
            let entry = (src.as_ptr() as usize, dst.as_mut_ptr() as usize, LEN);
            SNAPS.lock().unwrap_or_else(|e| e.into_inner()).push(entry);
            let other = std::thread::spawn(take_snapshots);
            // Until the other thread has emptied it.
            while SNAPS.lock().unwrap_or_else(|e| e.into_inner()).contains(&entry) {
                std::hint::spin_loop();
            }
            take_snapshots();
            assert!(dst.iter().all(|&b| b == 0xA0 | round), "round {round}: returned before the copy was done");
            other.join().unwrap();
            drop(src);
        }
    }

    /// A dropped copy takes only the ranges into its own snapshot out of
    /// the queue; the others stay for the submission that noted them.
    #[test]
    fn forget_snapshots_leaves_other_copies_ranges() {
        let _alone = queue_alone();
        let src = vec![0x33u8; 8 << 10];
        let mut mine = vec![0u8; 8 << 10];
        let mut theirs = vec![0u8; 8 << 10];
        let (s, m, t) = (src.as_ptr() as usize, mine.as_mut_ptr() as usize, theirs.as_mut_ptr() as usize);
        let entries = [(s, m, 4096), (s + 4096, m + 4096, 4096), (s, t, 4096), (s + 4096, t + 4096, 4096)];
        SNAPS.lock().unwrap_or_else(|e| e.into_inner()).extend(entries);
        forget_snapshots(m, mine.len());
        assert_eq!(*SNAPS.lock().unwrap_or_else(|e| e.into_inner()), entries[2..]);
        // A copy without a snapshot takes nothing.
        forget_snapshots(0, 0);
        assert_eq!(*SNAPS.lock().unwrap_or_else(|e| e.into_inner()), entries[2..]);
        // The ranges left are still taken by the submission.
        take_snapshots();
        assert!(SNAPS.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        assert!(theirs.iter().all(|&b| b == 0x33) && mine.iter().all(|&b| b == 0));
        drop((src, mine, theirs));
    }

    /// The steps taken hold every byte that differs, each is a whole step
    /// (the last one cut at the end), and steps with no change are left.
    #[test]
    fn changed_chunks_are_the_whole_steps_that_differ() {
        let was: Vec<u8> = (0..70u32).map(|i| (i * 13 + 5) as u8).collect();
        let mut runs = vec![(9, 9)];
        for (changes, steps) in [
            (vec![], vec![]),
            (vec![0], vec![(0, 16)]),
            (vec![15, 16], vec![(0, 32)]),
            (vec![3, 40], vec![(0, 16), (32, 16)]),
            (vec![69], vec![(64, 6)]),
            (vec![50, 69], vec![(48, 22)]),
        ] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            changed_chunks_into(&now, &was, 16, &mut runs);
            assert_eq!(runs, steps, "{changes:?}");
            let mut put = was.clone();
            for &(at, n) in &runs {
                put[at..at + n].copy_from_slice(&now[at..at + n]);
            }
            assert_eq!(put, now, "{changes:?}");
        }
    }

    /// The pieces of work hold every byte of the runs once and in order,
    /// cut a run only at 64 KiB page boundaries, and all but the last hold
    /// a piece's worth of bytes and less than a page more.
    #[test]
    fn compare_jobs_cut_the_runs_at_page_boundaries() {
        let runs = [
            (3 * PAGE + 100, 3 * PAGE + 100 + 700_000),
            (40 * PAGE, 40 * PAGE + 10),
            (50 * PAGE, 58 * PAGE),
            (90 * PAGE + 5, 90 * PAGE + 9),
        ];
        let jobs = compare_jobs(&runs);
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for &(a, b) in jobs.iter().flatten() {
            assert!(a < b);
            match joined.last_mut() {
                Some(last) if last.1 == a => {
                    assert_eq!(a % PAGE, 0, "a run is cut at a page boundary");
                    last.1 = b;
                }
                _ => joined.push((a, b)),
            }
        }
        assert_eq!(joined, runs);
        let sizes: Vec<usize> = jobs.iter().map(|job| job.iter().map(|&(a, b)| b - a).sum()).collect();
        assert!(sizes.len() > 2, "{sizes:?}");
        for &size in &sizes[..sizes.len() - 1] {
            assert!((WIDE_COMPARE_JOB..WIDE_COMPARE_JOB + PAGE).contains(&size), "{sizes:?}");
        }
    }

    /// The copy ends as the memory read, nothing is left unread, and what
    /// was taken is the few 4 KiB steps around the bytes that differed:
    /// runs in order, apart from one another, inside the range.
    #[test]
    fn take_changed_takes_the_steps_that_differ() {
        let len = 3 * PAGE + 1000;
        let title: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        let mut held = title.clone();
        // One byte alone, two next to each other, the last one.
        for at in [5000, PAGE - 1, PAGE, len - 1] {
            held[at] ^= 0x41;
        }
        let from = title.as_ptr() as usize;
        let mut out = Taken::default();
        // SAFETY: `held` is this test's own, `len` bytes.
        unsafe { take_changed(from, from + len, held.as_mut_ptr(), &mut out, None) };
        assert_eq!(held, title);
        assert!(out.unread.is_empty());
        assert_eq!(out.compared, len);
        assert!((1..=3).contains(&out.runs.len()), "{:?}", out.runs);
        let mut end = from;
        for (i, &(at, n)) in out.runs.iter().enumerate() {
            assert!(n > 0 && at + n <= from + len);
            assert!(if i == 0 { at >= end } else { at > end }, "{:?}", out.runs);
            end = at + n;
        }
        let taken: usize = out.runs.iter().map(|&(_, n)| n).sum();
        assert!(taken <= 4 * CHUNK, "{taken}");
    }

    /// With the copy's part hashes: the same result, and a second refresh
    /// of unchanged memory takes nothing.
    #[test]
    fn take_changed_with_hashes_takes_the_same_and_then_nothing() {
        let len = 3 * PAGE + 1000;
        let title: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
        let mut held = title.clone();
        for at in [5000, PAGE - 1, PAGE, len - 1] {
            held[at] ^= 0x41;
        }
        let from = title.as_ptr() as usize;
        let parts = PartTable::new(from, len);
        let mut out = Taken::default();
        // SAFETY: `held` is this test's own, `len` bytes.
        unsafe { take_changed(from, from + len, held.as_mut_ptr(), &mut out, Some(&parts)) };
        assert_eq!(held, title);
        assert!(out.unread.is_empty() && !out.runs.is_empty());
        assert_eq!(out.compared, len);
        let mut again = Taken::default();
        // SAFETY: as above.
        unsafe { take_changed(from, from + len, held.as_mut_ptr(), &mut again, Some(&parts)) };
        assert!(again.runs.is_empty(), "{:?}", again.runs);
        assert_eq!(held, title);
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if let Some(table) = self.parts.get() {
            PART_TABLE_BYTES.fetch_sub(table.bytes() as u64, Ordering::Relaxed);
        }
        if wide_back() {
            // Only this copy's own queued snapshots (`forget_snapshots`).
            // It used to take every queued one, also those of the
            // submission another thread was preparing, which then went to
            // the card while they were still being copied: a shader write
            // caught in the snapshot was seen as no change and never got
            // back to title memory.
            let snapshot = self.before.get_mut().unwrap_or_else(|e| e.into_inner()).as_mut().map(|s| s.as_mut_ptr() as usize);
            forget_snapshots(snapshot.unwrap_or(0), if snapshot.is_some() { self.len as usize } else { 0 });
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let (window, plain) = (self.window, self.window_plain);
        let written = self.written.load(Ordering::Relaxed);
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                if plain {
                    WINDOW_PLAIN_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                }
                if written {
                    WINDOW_PLACED[7].fetch_add(1, Ordering::Relaxed);
                }
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// With [`shadow_fast`]: a copy's notes of when it took each page are
/// walked only where they can be stale. Ported from Vice-Tay #192
/// (`db28bb8`, Vladimir-Human: "O(dirty) CopiedPages bitmask"), adapted to
/// our `copy_stale` (no `ranged` captures, our compare-based refresh).
/// `VICTORY_SHADOW_FAST=1`; off by default (every page of the range walked,
/// as before).
///
/// A refresh of `[from, to)` walked every 64 KiB page of it to find the few
/// written since the copy took them: the world's big copies (the 174 MB
/// heap, 1-4 MiB windows) are refreshed thousands of times a frame. When
/// every page of the range was taken before (a bit per page never taken
/// says so 64 pages at a time), the pages the journal names written are
/// the only ones that can be stale, and only those are looked at. The runs
/// found, and the notes left, are those of the full walk (parity tests).
pub(crate) fn shadow_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_FAST").is_some_and(|v| v == "1"))
}

/// Per page of a copy: the write-watch asking after which it was last
/// taken (0: never), and a bit per page never taken.
pub(crate) struct CopiedPages {
    at: Vec<u64>,
    /// Bit `i % 64` of word `i / 64` is set while `at[i] == 0`; the unused
    /// high bits of the last word are clear.
    never: Vec<u64>,
    /// Pages with `at == 0`.
    uncopied: usize,
}

impl CopiedPages {
    pub(crate) fn new(pages: usize) -> Self {
        let words = pages.div_ceil(64);
        let mut never = vec![u64::MAX; words];
        if !pages.is_multiple_of(64) {
            never[words - 1] = (1u64 << (pages % 64)) - 1;
        }
        Self { at: vec![0; pages], never, uncopied: pages }
    }

    fn get(&self, index: usize) -> Option<u64> {
        self.at.get(index).copied()
    }

    fn set(&mut self, index: usize, now: u64) {
        let Some(slot) = self.at.get_mut(index) else {
            return;
        };
        if *slot == 0 && now != 0 {
            self.uncopied -= 1;
            self.never[index / 64] &= !(1u64 << (index % 64));
        } else if *slot != 0 && now == 0 {
            self.uncopied += 1;
            self.never[index / 64] |= 1u64 << (index % 64);
        }
        *slot = now;
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn copied_count(&self) -> usize {
        self.at.len() - self.uncopied
    }

    /// Whether every page index of `lo..=hi` (inside the copy) was taken.
    fn range_all_copied(&self, lo: usize, hi: usize) -> bool {
        if lo > hi || self.uncopied == 0 {
            return true;
        }
        let (first_w, last_w) = (lo / 64, hi / 64);
        let lo_mask = u64::MAX << (lo % 64);
        let hi_mask = u64::MAX >> (63 - hi % 64);
        if first_w == last_w {
            return self.never[first_w] & lo_mask & hi_mask == 0;
        }
        self.never[first_w] & lo_mask == 0
            && self.never[first_w + 1..last_w].iter().all(|&w| w == 0)
            && self.never[last_w] & hi_mask == 0
    }

    /// The first entry of `written` (by page, in order) at or after `page`.
    fn written_from(written: &[(usize, u64)], page: usize) -> usize {
        written.partition_point(|&(p, _)| p < page)
    }

    /// [`stale_pages_in`] of these notes, walking only the pages written
    /// when every page of the range was taken ([`shadow_fast`]).
    fn stale_pages_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
        self.stale_pages_walk(base, a, e, written, shadow_fast())
    }

    fn stale_pages_walk(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)], fast: bool) -> Vec<usize> {
        let Some((first, last)) = self.clip(base, a, e) else {
            return Vec::new();
        };
        if !(fast && self.range_all_copied(first - base, last - base)) {
            return stale_pages_in(base, &self.at, a, e, written);
        }
        written[Self::written_from(written, first)..]
            .iter()
            .take_while(|&&(p, _)| p <= last)
            .filter(|&&(p, w)| w > self.at[p - base])
            .map(|&(p, _)| p)
            .collect()
    }

    /// Whether [`CopiedPages::stale_pages_in`] would find a page.
    fn has_stale_in(&self, base: usize, a: usize, e: usize, written: &[(usize, u64)]) -> bool {
        let Some((first, last)) = self.clip(base, a, e) else {
            return false;
        };
        if !(shadow_fast() && self.range_all_copied(first - base, last - base)) {
            return !stale_pages_in(base, &self.at, a, e, written).is_empty();
        }
        written[Self::written_from(written, first)..]
            .iter()
            .take_while(|&&(p, _)| p <= last)
            .any(|&(p, w)| w > self.at[p - base])
    }

    /// The pages of `[a, e)` inside the copy, first and last; `None` if
    /// none is.
    fn clip(&self, base: usize, a: usize, e: usize) -> Option<(usize, usize)> {
        if a >= e {
            return None;
        }
        let first = (a / PAGE).max(base);
        let end = e.div_ceil(PAGE).min(base + self.at.len());
        (first < end).then(|| (first, end - 1))
    }

    /// The stale runs of `[from, to)` (inside the copy `[start, end)`, whose
    /// first page is `base`) as [`Shadow::copy_stale`] takes them, each
    /// `(from, to, never taken)` in order, noting the pages wholly inside
    /// the range taken at `now`; with `again`, also the pages taken before
    /// and written since, with the asking each was taken at. With `fast`
    /// and every page of the range taken before, only the pages `written`
    /// names are looked at; the answer and the notes are the same.
    #[allow(clippy::too_many_arguments)]
    fn plan_stale(
        &mut self,
        base: usize,
        (start, end): (usize, usize),
        (from, to): (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        fast: bool,
        mut again: Option<&mut Vec<(usize, u64)>>,
    ) -> Vec<(usize, usize, bool)> {
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let (first_page, last) = (from / PAGE, (to - 1) / PAGE);
        let whole = |page: usize| (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
        if fast && self.range_all_copied(first_page - base, last - base) {
            // The run gathered: its first page and the page after its last.
            let mut run: Option<(usize, usize)> = None;
            for &(page, write) in written[Self::written_from(written, first_page)..].iter().take_while(|&&(p, _)| p <= last) {
                let at = self.at[page - base];
                if write <= at {
                    continue;
                }
                if let Some(again) = again.as_deref_mut() {
                    again.push((page, at));
                }
                if whole(page) {
                    self.set(page - base, now);
                }
                run = match run {
                    Some((a, b)) if b == page => Some((a, page + 1)),
                    Some((a, b)) => {
                        runs.push(((a * PAGE).max(from), (b * PAGE).min(to), false));
                        Some((page, page + 1))
                    }
                    None => Some((page, page + 1)),
                };
            }
            if let Some((a, b)) = run {
                runs.push(((a * PAGE).max(from), (b * PAGE).min(to), false));
            }
            return runs;
        }
        let mut writes = written.iter().peekable();
        // The run of stale pages gathered: its first page, and whether the
        // copy never took its pages (those are taken whole, not compared).
        let mut run: Option<(usize, bool)> = None;
        for page in first_page..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = self.at[page - base];
            if at == 0 || write > at {
                let fresh = at == 0;
                if !fresh && let Some(again) = again.as_deref_mut() {
                    again.push((page, at));
                }
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                if whole(page) {
                    self.set(page - base, now);
                }
                match run {
                    Some((_, was)) if was == fresh => {}
                    Some((first, was)) => {
                        runs.push(((first * PAGE).max(from), (page * PAGE).min(to), was));
                        run = Some((page, fresh));
                    }
                    None => run = Some((page, fresh)),
                }
            } else if let Some((first, fresh)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), fresh));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, fresh)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), fresh));
        }
        runs
    }
}

#[cfg(test)]
mod copied_pages_tests {
    use super::{CopiedPages, PAGE, stale_pages_in};

    /// A small generator of ours: the same numbers every run.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn notes(rng: &mut Rng, pages: usize, never: u64) -> CopiedPages {
        let mut c = CopiedPages::new(pages);
        for i in 0..pages {
            if rng.below(100) >= never {
                c.set(i, 1 + rng.below(20));
            }
        }
        c
    }

    #[test]
    fn the_bits_follow_the_notes() {
        let mut c = CopiedPages::new(130);
        assert!(!c.range_all_copied(0, 0) && c.copied_count() == 0);
        for i in 0..130 {
            c.set(i, 5);
        }
        assert!(c.range_all_copied(0, 129) && c.copied_count() == 130);
        c.set(64, 0);
        assert!(!c.range_all_copied(0, 129) && !c.range_all_copied(64, 64) && !c.range_all_copied(63, 65));
        assert!(c.range_all_copied(0, 63) && c.range_all_copied(65, 129));
        c.set(64, 7);
        c.set(200, 7); // Outside: nothing.
        assert!(c.range_all_copied(0, 129) && c.copied_count() == 130);
    }

    #[test]
    fn the_fast_walk_plans_what_the_full_walk_plans() {
        let mut rng = Rng(0x5eed);
        for round in 0..3000 {
            let pages = 1 + rng.below(200) as usize;
            let base = 0x1000 + rng.below(8) as usize;
            // Mostly all taken (the fast walk), sometimes not.
            let never = if round % 3 == 0 { 5 } else { 0 };
            let notes_before = notes(&mut rng, pages, never);
            let start = base * PAGE + rng.below(PAGE as u64) as usize;
            let end = ((base + pages) * PAGE).min(start + pages * PAGE).max(start + 1);
            let from = start + rng.below((end - start) as u64) as usize;
            let to = from + 1 + rng.below((end - from) as u64) as usize;
            // As `crate::watch::writes_into` gives it: the range's pages.
            let mut written: Vec<(usize, u64)> = Vec::new();
            for p in from / PAGE..to.div_ceil(PAGE) {
                if rng.below(4) == 0 {
                    written.push((p, 1 + rng.below(25)));
                }
            }
            let now = 30;
            let mut dense = CopiedPages::new(pages);
            let mut fast = CopiedPages::new(pages);
            for i in 0..pages {
                dense.set(i, notes_before.at[i]);
                fast.set(i, notes_before.at[i]);
            }
            let (mut again_d, mut again_f) = (Vec::new(), Vec::new());
            let runs_d = dense.plan_stale(base, (start, end), (from, to), now, &written, false, Some(&mut again_d));
            let runs_f = fast.plan_stale(base, (start, end), (from, to), now, &written, true, Some(&mut again_f));
            assert_eq!(runs_d, runs_f, "round {round}");
            assert_eq!(again_d, again_f, "round {round}");
            assert_eq!(dense.at, fast.at, "round {round}");
            assert_eq!(dense.never, fast.never, "round {round}");
            assert_eq!(dense.uncopied, fast.uncopied, "round {round}");
            // And the stale pages of a range, both ways.
            let (a, e) = (from, to);
            let want = stale_pages_in(base, &notes_before.at, a, e, &written);
            let mut c = CopiedPages::new(pages);
            for i in 0..pages {
                c.set(i, notes_before.at[i]);
            }
            let fast_found = c.stale_pages_walk(base, a, e, &written, true);
            assert_eq!(want, fast_found, "round {round}");
            assert_eq!(c.has_stale_in(base, a, e, &written), !want.is_empty(), "round {round}");
        }
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// `runs` (from, to, whether the copy never took it), with the runs of
/// pages taken before cut to the 4 KiB parts of each page written since
/// (`pages`: page number and the asking it was taken at, in page order, as
/// those runs hold them; `parts`: a bit for each part, in the same order).
/// Runs never taken stay whole. From VIctory `3ead56e`
/// ([`crate::watch::parts_on`]).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == crate::watch::WHOLE) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, fresh) in runs {
        if fresh {
            out.push((from, to, fresh));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, false)) if *end == a => *end = b,
                    _ => out.push((a, b, false)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 taken before (from the middle of 10's part 1 on),
        // 12 never taken, 14 taken before.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), false),
            (at(12, 0), at(13, 0), true),
            (at(14, 0), at(14, 9) + 7, false),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), false),
                (at(10, 15), at(11, 2), false),
                (at(12, 0), at(13, 0), true),
                (at(14, 9), at(14, 9) + 7, false),
            ]
        );
    }

    #[test]
    fn a_page_with_no_part_written_since_is_left_out() {
        let runs = vec![(3 * PAGE, 5 * PAGE, false)];
        let pages = [(3, 1), (4, 1)];
        assert_eq!(by_parts(runs, &pages, &[0, 1 << 15]), [(5 * PAGE - PAGE / 16, 5 * PAGE, false)]);
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.copied_count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    if shadow_fast() {
        let_go_idle_snapshots();
    }
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// Where the title buffer starts (`crate::census`).
    pub(crate) fn title_start(&self) -> u64 {
        self.start
    }

    /// Whether this is a window of title memory outside buffers (small
    /// title buffers fold into windows), not a title buffer's own copy.
    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.is_not_watched()
    }

    /// Whether ask-ahead (`watch::ask_once` / `watch::ask_ahead`) should skip
    /// `[from, to)`: either permanently not watchable, or deferred as unmapped
    /// with no overlapping commit/remap notification yet.
    pub(crate) fn skip_ask_ahead(&self, from: usize, to: usize) -> bool {
        self.watched.skip_ask_ahead(
            from,
            to,
            crate::queue::presented(),
            crate::watch::deferred_recheck_frames(),
            &crate::guard_reentry::MAPPING_EVENTS,
        )
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// For the stale-copy detector (`crate::stale`): the copy's bytes for
    /// title memory `[address, address + out.len())` into `out`; false in
    /// place (nothing is copied) or outside the copy.
    pub(crate) fn stale_read_copy(&self, address: usize, out: &mut [u8]) -> bool {
        if self.place.is_some() {
            return false;
        }
        let start = self.start as usize;
        if address < start || address + out.len() > start + self.len as usize {
            return false;
        }
        // SAFETY: inside the copy's persistent mapping (`[start, start +
        // len)` maps `data`); the bytes are copied, not borrowed, as the
        // card or another thread may be writing them.
        unsafe { std::ptr::copy_nonoverlapping(self.data.add(address - start).cast_const(), out.as_mut_ptr(), out.len()) };
        true
    }

    /// For the stale-copy detector: the ranges shaders of submissions not
    /// copied back yet may be writing (title addresses), where title memory
    /// is older than the copy by design.
    pub(crate) fn stale_pending(&self) -> Vec<(usize, usize)> {
        if !self.has_pending.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        shadow.watched = crate::guard_reentry::ShadowWatch::new_not_watched();
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        crate::stale::note_read(self, address, len);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(CopiedPages::new(pages as usize)),
            watched: crate::guard_reentry::ShadowWatch::new(),
            pending: Mutex::default(),
            has_pending: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            before: Mutex::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: std::sync::atomic::AtomicBool::new(false),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            window_plain: false,
            place: None,
            parts: std::sync::OnceLock::new(),
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_sourced(list, address, len, crate::page_writes::WriteSource::Other);
    }

    /// Same as [`Shadow::gpu_writes`], tagged with [`crate::page_writes::WriteSource`]
    /// for per-flight page-level GPU-write tracking (`VICTORY_PAGE_WRITES_TRACK=1`).
    pub(crate) fn gpu_writes_sourced(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        source: crate::page_writes::WriteSource,
    ) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        list.defer_gpu_write_sourced(self, address as usize, len as usize, source);
    }

    /// Whether shaders or GPU-side copies were ever declared to write this copy.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// Whether this copy is mapped in place over title memory (`VICTORY_INPLACE`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Updates the copy's reference side (`Card::staging` for card-resident
    /// copies, or `before` snapshot for shared copies) after a GPU-side copy
    /// mirrored `bytes` into title memory at `address` with no conflicting
    /// flights in the air. Called after `Host::card_before` and `take_snapshots`
    /// without marking `Card::dirty`, so landing compares only subsequent GPU
    /// mutations against `bytes`.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let slice = &bytes[self.start as usize + from - address..][..to - from];
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            self.forget_parts(from, to);
            // SAFETY: `[from, to)` lies inside `self.len`, which `self.data`
            // maps. Holding `self.before` excludes `card_merge_relay` on
            // `victory-relay`, and `[address, address + bytes.len())` is in
            // `self.pending`, so no refresh writes these offsets.
            unsafe {
                std::ptr::copy_nonoverlapping(slice.as_ptr(), self.data.add(from), slice.len());
            }
            self.forget_parts(from, to);
        } else if let Some(snapshot) = before.as_mut() {
            // SAFETY: `snapshot` holds `self.len` bytes (`writing`).
            unsafe {
                std::ptr::copy_nonoverlapping(
                    slice.as_ptr(),
                    snapshot.as_mut_ptr().add(from),
                    slice.len(),
                );
            }
        }
        drop(before);
        self.changed(from, to);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // Every way out of here leaves `range` in `pending`.
        self.has_pending.store(true, Ordering::Release);
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                self.forget_parts(at, at + n);
                let piece = back_piece(host, old, &mut title, &mut mask, &mut runs, read);
                self.forget_parts(at, at + n);
                let Some((first, n)) = piece else {
                    continue;
                };
                let at = at + first;
                crate::host::shaders_write(start + at, &title[..n.min(title.len())]);
                crate::watch::writing_ours(start + at, n);
                // Only the GPU's bytes (upstream #2009): the rest of the
                // stretch is the title's as read, and a title write landing
                // there since stays.
                for &(off, len) in &runs {
                    crate::host::write_mapped((start + at + off) as *mut u8, title[off..].as_ptr(), len);
                    written += len;
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Title memory `[address, address + len)` brought up to the copy's
    /// bytes wherever they differ, without a snapshot (`crate::memory`:
    /// pages shaders were seen to store to through raw addresses, a few
    /// frames after, when their work has run). A page first learned written
    /// was not declared when the shaders wrote it, and declaring it later
    /// snapshots the copy, which already holds those bytes: the compare then
    /// finds nothing and they never reached title memory (rt-datapath audit
    /// finding 1). None (nothing done) for a copy in place or in the card's
    /// memory, or while a declared range overlaps (its copy-back is coming);
    /// else the bytes written.
    /// shortcut: a title write to those bytes that landed after the shaders'
    /// is overwritten (no snapshot tells the two apart); for the structure
    /// builder's output the title does not write there.
    pub(crate) fn pull_back(&self, address: u64, len: u64) -> Option<usize> {
        if self.place.is_some() || self.card.is_some() {
            return None;
        }
        let (from, to) = self.inside(address as usize, len as usize);
        if from >= to {
            return Some(0);
        }
        let start = self.start as usize;
        if self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, b)| a < start + to && b > start + from)
        {
            return None;
        }
        let mut title = vec![0u8; to - from];
        if !crate::host::read_into((start + from) as *const u8, &mut title) {
            return None;
        }
        // SAFETY: inside the copy's mapping; read only (shaders of a later
        // flight may be writing it: what they write is pulled next time).
        let copy = unsafe { std::slice::from_raw_parts(self.data.add(from), to - from) };
        const CHUNK: usize = 256;
        let mut written = 0;
        let mut at = 0;
        while at < to - from {
            let n = CHUNK.min(to - from - at);
            if copy[at..at + n] != title[at..at + n] {
                // A run of differing chunks, written at once.
                let mut end = at + n;
                while end < to - from {
                    let m = CHUNK.min(to - from - end);
                    if copy[end..end + m] == title[end..end + m] {
                        break;
                    }
                    end += m;
                }
                let dst = start + from + at;
                crate::host::shaders_write(dst, &copy[at..end]);
                crate::watch::writing_ours(dst, end - at);
                crate::host::write_mapped(dst as *mut u8, copy[at..].as_ptr(), end - at);
                written += end - at;
                at = end;
            } else {
                at += n;
            }
        }
        Some(written)
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = merge_race_on().then(|| title.clone());
        if !merge_piece(now, held, title) {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            return n;
        }
        crate::watch::writing_ours(start + at, n);
        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "pc relay");
        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
        n
    }

    /// With `crate::inplace::back_own` (`VICTORY_BACK_OWN_VIEW=1`): stores
    /// what a merge made of title memory `[at, at + bytes.len())` (inside
    /// one 64 KiB page, as every merged stretch is) through a view of our
    /// own, tells the journal, and notes the page current for this copy if
    /// it was current before: the copy holds the same bytes (the merge put
    /// them into both), so the next refresh need not take the page again.
    /// The guards are not touched: a title write to the page still faults
    /// and is reported at a later asking, which every copy then takes,
    /// this one too. False with nothing done if the switch is off or the
    /// memory cannot be written that way (the caller writes as before).
    fn put_back_own(&self, at: usize, bytes: &[u8]) -> bool {
        /// Since the start: stretches and bytes stored this way, pages
        /// noted current for their copy, stretches written the old way;
        /// and with `VICTORY_BACK_OWN_CHECK=1`: stores the title's own
        /// address did not show afterwards, pages noted current whose
        /// CPU side in the copy differs from title memory, and those of
        /// them whose guard was clean (a hole in the rule: a title write
        /// on its way leaves the guard open).
        static OWN_WRITES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
        static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let check = *CHECK.get_or_init(|| std::env::var_os("VICTORY_BACK_OWN_CHECK").is_some_and(|v| v == "1"));
        if !crate::inplace::back_own() {
            return false;
        }
        let Some(shown) = crate::inplace::write_own(at, bytes) else {
            OWN_WRITES[3].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        if check {
            // The title's own address must show what went in through ours.
            let mut back = vec![0u8; bytes.len()];
            if crate::host::read_into(at as *const u8, &mut back) && back != bytes {
                OWN_WRITES[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        let page = at / PAGE;
        let others: Vec<usize> = shown.iter().map(|&a| a / PAGE).filter(|&p| p != page).collect();
        let (before, now) = crate::watch::wrote_own(page, &others, crate::watch::own_parts(at, bytes.len()));
        // A placed texture there changed with no descriptor written (what
        // `crate::watch::writing` tells the texture table on the old way).
        crate::descriptor::host::remapped(at, bytes.len());
        let base = self.start as usize / PAGE;
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = page.checked_sub(base)
                && let Some(taken) = copied.get(i)
                && taken != 0
                && taken >= before
            {
                copied.set(i, taken.max(now));
                OWN_WRITES[2].fetch_add(1, Ordering::Relaxed);
                // A copy in the card's memory only: its CPU side is never
                // written by the card, so it must equal title memory now.
                if check && self.card.is_some() {
                    let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                    let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
                    if lo < hi {
                        let mut title = vec![0u8; hi - lo];
                        // SAFETY: inside the copy's mapping; read only.
                        let held = unsafe { std::slice::from_raw_parts(self.data.add(lo - start).cast_const(), hi - lo) };
                        if crate::host::read_into(lo as *const u8, &mut title) && title != held {
                            OWN_WRITES[5].fetch_add(1, Ordering::Relaxed);
                            if crate::watch::clean(page) {
                                OWN_WRITES[6].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }
        OWN_WRITES[1].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let n = OWN_WRITES[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(16384) {
            tracing::info!(
                "what shaders wrote, stored through views of our own (VICTORY_BACK_OWN_VIEW=1), since the start: {n} stretches {} MB, {} pages noted current for the copy that wrote them (not copied in again), {} stretches written the old way; with VICTORY_BACK_OWN_CHECK=1: {} stores the title's address did not show, {} pages noted current whose CPU side differs from title memory, {} of those with the guard clean",
                OWN_WRITES[1].load(Ordering::Relaxed) >> 20,
                OWN_WRITES[2].load(Ordering::Relaxed),
                OWN_WRITES[3].load(Ordering::Relaxed),
                OWN_WRITES[4].load(Ordering::Relaxed),
                OWN_WRITES[5].load(Ordering::Relaxed),
                OWN_WRITES[6].load(Ordering::Relaxed)
            );
        }
        true
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            scan_boundary(start, from, at)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| !free.contains(r));
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.has_pending.store(!pending.is_empty(), Ordering::Release);
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        if shadow_fast() {
            return self.has_pending.load(Ordering::Acquire);
        }
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() || self.place.is_some() {
            return false;
        }
        let busy_bytes = crate::guard_reentry::coalesce_ranges(&mut busy);
        if self.watched.is_not_watched() {
            return self.unwatched_has_changes(&busy, busy_bytes);
        }
        let base = start / PAGE;
        let frame = crate::queue::presented();
        let recheck = crate::watch::deferred_recheck_frames();
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| {
            if self.watched.is_still_deferred(a, e, frame, recheck, &crate::guard_reentry::MAPPING_EVENTS) {
                return false;
            }
            match crate::watch::asked(a, e) {
                Some((_, written)) => copied.has_stale_in(base, a, e, &written),
                None => true,
            }
        })
    }

    /// Bounded direct check for an unwatched copy under `VICTORY_LATE_WAIT=1`:
    /// settles only if `busy` exceeds `UNWATCHED_MERGE_MAX_BYTES`, a snapshot
    /// is missing, or title memory actually differs from what the copy held.
    fn unwatched_has_changes(&self, busy: &[(usize, usize)], busy_bytes: usize) -> bool {
        if busy_bytes > crate::guard_reentry::UNWATCHED_MERGE_MAX_BYTES {
            return true;
        }
        let start = self.start as usize;
        let mut title = vec![0u8; PAGE];
        for &(a, e) in busy {
            for page in a / PAGE..e.div_ceil(PAGE) {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title_slice = &mut title[..n];
                let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                if self.card.is_none() && before.is_none() {
                    return true;
                }
                if !crate::host::read_into(lo as *const u8, title_slice) {
                    continue;
                }
                let at = lo - start;
                let differs = if self.card.is_some() {
                    // SAFETY: inside the copy's mapping, read under `self.before`.
                    let held = unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), n) };
                    title_slice != held
                } else {
                    let Some(snapshot) = before.as_ref() else {
                        return true;
                    };
                    // SAFETY: `snapshot` holds `self.len` bytes (`writing`).
                    let held = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(at), n) };
                    title_slice != held
                };
                if differs {
                    return true;
                }
            }
        }
        false
    }

    /// Reads one `[lo, lo + title.len())` page slice of title memory under
    /// `self.before`, compares it with what the copy held, and merges only
    /// changed runs. Returns `Err(2)` when `runs_left` runs out, `Err(3)` when
    /// a non-card copy has no snapshot.
    fn merge_page_slice(
        &self,
        title: &mut [u8],
        lo: usize,
        runs_left: &mut usize,
        merged_any: &mut bool,
    ) -> Result<(), usize> {
        let start = self.start as usize;
        let n = title.len();
        // The lock of the copy's reference (the snapshot, or the CPU's side of
        // a copy in the card's memory), from before title memory is read until
        // the title's bytes are in: with the copy-back on its own thread
        // (`relay`) that thread puts what the card wrote into title memory and
        // into the reference under the same lock, and a page read before such a
        // merge and compared after it would take the card's bytes for the
        // title's.
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if self.card.is_none() && before.is_none() {
            return Err(3);
        }
        // A page that is not there is left as it is, and looked at again next time.
        if !crate::host::read_into(lo as *const u8, title) {
            return Ok(());
        }
        MERGED[0].fetch_add(1, Ordering::Relaxed);
        let at = lo - start;
        if self.card.is_some() {
            // SAFETY: inside the mapping of the copy's CPU side, which only the
            // submitting thread writes (and `self.before` excludes `relay`).
            let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
            let runs = joined_over(changed_runs(title, held), merge_gap());
            if runs.len() > *runs_left {
                return Err(2);
            }
            *runs_left -= runs.len();
            for (r, m) in runs {
                self.forget_parts(at + r, at + r + m);
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                self.forget_parts(at + r, at + r + m);
                self.card_changed(at + r, at + r + m);
                *merged_any = true;
                MERGED[1].fetch_add(1, Ordering::Relaxed);
                MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
            }
        } else {
            let Some(snapshot) = before.as_mut() else {
                return Err(3);
            };
            // SAFETY: the snapshot's allocation holds the copy's bytes at the
            // copy's offsets (`writing`), and these are in a declared range.
            let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
            for (r, m) in changed_runs(title, held) {
                // SAFETY: inside the copy's mapping. The card may be writing
                // the copy beside these bytes; they are written here and
                // nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
                *merged_any = true;
                MERGED[1].fetch_add(1, Ordering::Relaxed);
                MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Bounded direct-compare merge for genuinely unwatched copies or transient
    /// probe failures: compares title memory against what the copy held across
    /// `ranges` up to `UNWATCHED_MERGE_MAX_BYTES`, merging only bytes that
    /// actually changed. Returns `None` when no settle is needed, or
    /// `Some(why_idx)` (`over_budget_why`, `2` over `VICTORY_MERGE_RUNS`, `3`
    /// missing snapshot).
    fn merge_pages_direct(
        &self,
        ranges: &mut Vec<(usize, usize)>,
        runs_left: &mut usize,
        merged_any: &mut bool,
        over_budget_why: usize,
        title: &mut [u8],
    ) -> Option<usize> {
        use crate::guard_reentry::{UNWATCHED_MERGE_MAX_BYTES, UnwatchedMergeOutcome, merge_unwatched_plan};
        match merge_unwatched_plan(
            ranges,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            runs_left,
            title,
            |lo, slice, rl| match self.merge_page_slice(slice, lo, rl, merged_any) {
                Ok(()) => Ok((true, 0, 0)),
                Err(2) => Err(UnwatchedMergeOutcome::SettleOverRuns),
                Err(_) => Err(UnwatchedMergeOutcome::SettleNoSnapshot),
            },
        ) {
            UnwatchedMergeOutcome::Clean | UnwatchedMergeOutcome::Merged { .. } => None,
            UnwatchedMergeOutcome::SettleOverBudget => Some(over_budget_why),
            UnwatchedMergeOutcome::SettleOverRuns => Some(2),
            UnwatchedMergeOutcome::SettleNoSnapshot => Some(3),
        }
    }

    /// Env-gated release diagnostic (`VICTORY_WATCH_LOG=1`) emitted outside all
    /// watch locks on the first `NOT_WATCHED` latch per copy (and up to 64
    /// first-per-copy split-rescued / transient / active-subrange events).
    #[allow(clippy::too_many_arguments)]
    fn log_watch_detail(
        &self,
        site: &'static str,
        event: &'static str,
        from: usize,
        to: usize,
        prev_state: u8,
        detail: &crate::guard_reentry::WatchProbeDetail,
        is_latch: bool,
    ) {
        if !crate::watch::watch_log() {
            return;
        }
        if is_latch {
            if !self.watched.take_first_unwatched_log() {
                return;
            }
        } else {
            static EVENT_LOGS: AtomicU64 = AtomicU64::new(0);
            if !self.watched.take_first_event_log() {
                return;
            }
            if EVENT_LOGS.fetch_add(1, Ordering::Relaxed) >= 64 {
                return;
            }
        }
        let blocks = crate::guard_reentry::format_probe_regions(detail);
        tracing::info!(
            site,
            event,
            copy_id = self.id,
            copy_range = format_args!("{:#x}..{:#x}", self.start, self.start + self.len),
            copy_len = self.len,
            window = self.window,
            carded = self.card.is_some(),
            prev_state = crate::guard_reentry::watch_state_name(prev_state),
            new_state = crate::guard_reentry::watch_state_name(self.watched.state()),
            probed = format_args!("{from:#x}..{to:#x}"),
            aligned = format_args!("{:#x}..{:#x}", detail.probe_start, detail.probe_end),
            known_view = detail.known_view,
            gww_status = detail.gww_status,
            gww_err = detail.gww_err,
            remap_seq = format_args!("{}->{}", detail.remap_before, detail.remap_after),
            remap_overlapped = detail.remap_overlapped,
            partial_watched = detail.partial_watched,
            total_regions = detail.total_regions,
            blocks,
            "shadow watch transition"
        );
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written and the busy span exceeds the direct
    /// compare cap, a snapshot is missing, or `runs_left` ran out. Pages
    /// done before that stay done.
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
        merged_any: &mut bool,
    ) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() || self.place.is_some() {
            return false;
        }
        let _ = crate::guard_reentry::coalesce_ranges(&mut busy);
        let mut title = vec![0u8; PAGE];
        if self.watched.is_not_watched() {
            if let Some(why) = self.merge_pages_direct(&mut busy, runs_left, merged_any, 0, &mut title) {
                MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                return true;
            }
            return false;
        }
        let base = start / PAGE;
        let frame = crate::queue::presented();
        let recheck = crate::watch::deferred_recheck_frames();
        let watch_log = crate::watch::watch_log();
        for (a, e) in busy {
            if self.watched.is_still_deferred(a, e, frame, recheck, &crate::guard_reentry::MAPPING_EVENTS) {
                continue;
            }
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards / region split.
            let seq_before = crate::watch::mapping_seq();
            let prev_state = self.watched.state();
            let mut detail = crate::guard_reentry::WatchProbeDetail::default();
            let mut written = WRITTEN.take();
            let now = match crate::watch::writes_into_detail(
                a,
                e,
                true,
                &mut written,
                watch_log.then_some(&mut detail),
            ) {
                crate::watch::WriteWatchResult::Watched { now, split_rescued } => {
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Watched,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    if split_rescued && watch_log {
                        self.log_watch_detail("merge_under_writes", "split-rescued", a, e, prev_state, &detail, false);
                    }
                    now
                }
                crate::watch::WriteWatchResult::Deferred => {
                    WRITTEN.set(written);
                    if self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::DeferredUnmapped,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    ) == crate::guard_reentry::DeferAction::NewlyDeferred
                    {
                        crate::guard_reentry::record_watch_deferred(1);
                    }
                    // Unmapped (`MEM_FREE` / reserved-only): title CPU has no
                    // mapped bytes here to merge; re-evaluate once mapped.
                    continue;
                }
                crate::watch::WriteWatchResult::Transient => {
                    WRITTEN.set(written);
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Transient,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    crate::guard_reentry::record_watch_transient(1);
                    if watch_log {
                        self.log_watch_detail("merge_under_writes", "transient", a, e, prev_state, &detail, false);
                    }
                    let mut single = vec![(a, e)];
                    if let Some(why) = self.merge_pages_direct(&mut single, runs_left, merged_any, 1, &mut title) {
                        MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    continue;
                }
                crate::watch::WriteWatchResult::NotWatchable { partial_watched } => {
                    WRITTEN.set(written);
                    if partial_watched {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::Transient,
                            seq_before,
                            a,
                            e,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        crate::guard_reentry::record_watch_transient(1);
                        if watch_log {
                            self.log_watch_detail("merge_under_writes", "partial-not-watchable", a, e, prev_state, &detail, false);
                        }
                    } else {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::NotWatchable,
                            seq_before,
                            a,
                            e,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        let after = self.watched.state();
                        if prev_state != crate::guard_reentry::WATCH_NOT_WATCHED
                            && after == crate::guard_reentry::WATCH_NOT_WATCHED
                        {
                            crate::guard_reentry::record_watch_not_watched(1);
                            if watch_log {
                                self.log_watch_detail("merge_under_writes", "became NOT_WATCHED", a, e, prev_state, &detail, true);
                            }
                        } else if after != crate::guard_reentry::WATCH_NOT_WATCHED {
                            crate::guard_reentry::record_watch_transient(1);
                            if watch_log {
                                self.log_watch_detail("merge_under_writes", "active-copy-subrange-not-watchable", a, e, prev_state, &detail, false);
                            }
                        }
                    }
                    let mut single = vec![(a, e)];
                    if let Some(why) = self.merge_pages_direct(&mut single, runs_left, merged_any, 1, &mut title) {
                        MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    continue;
                }
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                copied.stale_pages_in(base, a, e, &written)
            };
            WRITTEN.set(written);
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                if let Err(why) = self.merge_page_slice(&mut title[..hi - lo], lo, runs_left, merged_any) {
                    MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    copied.set(page - base, now);
                }
            }
        }
        false
    }

    /// Computes sorted disjoint intersections of exact refresh `ranges` with
    /// `self.pending`, clamped to `[self.start, self.start + self.len)`.
    /// Never widens outside `self.pending` so PC-memory `snapshot` reads remain
    /// strictly within initialized snapshot bytes.
    fn busy_for_ranges(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.is_empty() {
            return Vec::new();
        }
        let mut busy = Vec::new();
        for &(from, to) in ranges {
            let from = from.max(start);
            let to = to.min(end);
            if from >= to {
                continue;
            }
            for &(a, e) in pending.iter() {
                if a < to && e > from {
                    crate::page_writes::insert_byte_range(&mut busy, a.max(from), e.min(to));
                }
            }
        }
        busy
    }

    /// Records 4 KiB page overlap stats and up to 16 representative hot pages
    /// for `[a, e)` into `crate::page_writes`.
    fn record_hot_bytes(&self, a: usize, e: usize) {
        if a >= e {
            return;
        }
        let p0 = a / crate::page_writes::WRITE_PAGE;
        let p1 = e.div_ceil(crate::page_writes::WRITE_PAGE);
        crate::page_writes::note_gpu_page_overlap((p1 - p0) as u64);
        for p in p0..p1.min(p0 + 16) {
            crate::page_writes::record_hot_overlap(
                self.start,
                self.len,
                p * crate::page_writes::WRITE_PAGE,
            );
        }
    }

    /// Bounded direct check for an unwatched copy under `VICTORY_PAGE_WRITES_TRACK=1`
    /// with `VICTORY_LATE_WAIT=1` (non-exact): settles only if `busy` exceeds
    /// `UNWATCHED_MERGE_MAX_BYTES`, a snapshot is missing, or title memory actually
    /// differs from what the copy held, populating `conflicts` with exact 4 KiB pages.
    fn unwatched_has_changes_tracked(
        &self,
        busy: &[(usize, usize)],
        busy_bytes: usize,
        conflicts: &mut crate::page_writes::PageSet,
    ) -> bool {
        if busy_bytes > crate::guard_reentry::UNWATCHED_MERGE_MAX_BYTES {
            for &(a, e) in busy {
                conflicts.insert_bytes(a, e);
                self.record_hot_bytes(a, e);
            }
            return true;
        }
        let start = self.start as usize;
        let mut title = vec![0u8; PAGE];
        let mut any_conflict = false;
        for &(a, e) in busy {
            for page in a / PAGE..e.div_ceil(PAGE) {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                let title_slice = &mut title[..n];
                let before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                if self.card.is_none() && before.is_none() {
                    drop(before);
                    for &(ba, be) in busy {
                        conflicts.insert_bytes(ba, be);
                        self.record_hot_bytes(ba, be);
                    }
                    return true;
                }
                if !crate::host::read_into(lo as *const u8, title_slice) {
                    continue;
                }
                let at = lo - start;
                let differs = if self.card.is_some() {
                    // SAFETY: inside the copy's mapping, read under `self.before`.
                    let held = unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), n) };
                    title_slice != held
                } else {
                    let Some(snapshot) = before.as_ref() else {
                        drop(before);
                        for &(ba, be) in busy {
                            conflicts.insert_bytes(ba, be);
                            self.record_hot_bytes(ba, be);
                        }
                        return true;
                    };
                    // SAFETY: `snapshot` holds `self.len` bytes (`writing`).
                    let held = unsafe { std::slice::from_raw_parts(snapshot.as_ptr().add(at), n) };
                    title_slice != held
                };
                if differs {
                    conflicts.insert_bytes(lo, hi);
                    self.record_hot_bytes(lo, hi);
                    any_conflict = true;
                }
            }
        }
        any_conflict
    }

    /// Tracked variant of [`Shadow::merge_page_slice`] (`VICTORY_PAGE_WRITES_TRACK=1`):
    /// records 4 KiB page overlap stats, hot overlaps, and conflicting pages into
    /// `conflicts` when returning `Err(2)` (over `VICTORY_MERGE_RUNS`) or `Err(3)`
    /// (missing snapshot).
    fn merge_page_slice_tracked(
        &self,
        title: &mut [u8],
        lo: usize,
        runs_left: &mut usize,
        merged_any: &mut bool,
        conflicts: &mut crate::page_writes::PageSet,
    ) -> Result<(), usize> {
        let start = self.start as usize;
        let n = title.len();
        let hi = lo + n;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if self.card.is_none() && before.is_none() {
            conflicts.insert_bytes(lo, hi);
            self.record_hot_bytes(lo, hi);
            return Err(3);
        }
        if !crate::host::read_into(lo as *const u8, title) {
            return Ok(());
        }
        MERGED[0].fetch_add(1, Ordering::Relaxed);
        let at = lo - start;
        if self.card.is_some() {
            // SAFETY: inside the mapping of the copy's CPU side, which only the
            // submitting thread writes (and `self.before` excludes `relay`).
            let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
            let runs = joined_over(changed_runs(title, held), merge_gap());
            if !runs.is_empty() {
                let mut changed_pages = crate::page_writes::PageSet::new();
                for &(r, m) in &runs {
                    changed_pages.insert_bytes(lo + r, lo + r + m);
                }
                crate::page_writes::note_gpu_page_overlap(changed_pages.page_count() as u64);
                for &(p0, p1) in changed_pages.as_intervals() {
                    for p in p0..p1.min(p0 + 16) {
                        crate::page_writes::record_hot_overlap(
                            self.start,
                            self.len,
                            p * crate::page_writes::WRITE_PAGE,
                        );
                    }
                }
                if runs.len() > *runs_left {
                    conflicts.extend_from(&changed_pages);
                    return Err(2);
                }
                *runs_left -= runs.len();
                for (r, m) in runs {
                    self.forget_parts(at + r, at + r + m);
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                    self.forget_parts(at + r, at + r + m);
                    self.card_changed(at + r, at + r + m);
                    *merged_any = true;
                    MERGED[1].fetch_add(1, Ordering::Relaxed);
                    MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                }
            }
        } else {
            let Some(snapshot) = before.as_mut() else {
                conflicts.insert_bytes(lo, hi);
                self.record_hot_bytes(lo, hi);
                return Err(3);
            };
            // SAFETY: the snapshot's allocation holds the copy's bytes at the
            // copy's offsets (`writing`), and `[lo, hi)` is strictly inside a
            // declared range in `self.pending`.
            let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
            let runs = changed_runs(title, held);
            if !runs.is_empty() {
                let mut changed_pages = crate::page_writes::PageSet::new();
                for &(r, m) in &runs {
                    changed_pages.insert_bytes(lo + r, lo + r + m);
                }
                crate::page_writes::note_gpu_page_overlap(changed_pages.page_count() as u64);
                for &(p0, p1) in changed_pages.as_intervals() {
                    for p in p0..p1.min(p0 + 16) {
                        crate::page_writes::record_hot_overlap(
                            self.start,
                            self.len,
                            p * crate::page_writes::WRITE_PAGE,
                        );
                    }
                }
                for (r, m) in runs {
                    // SAFETY: inside the copy's mapping. The card may be writing
                    // the copy beside these bytes; they are written here and
                    // nothing around them.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            title.as_ptr().add(r),
                            self.data.add(at + r),
                            m,
                        );
                    }
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                    *merged_any = true;
                    MERGED[1].fetch_add(1, Ordering::Relaxed);
                    MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    }

    /// Tracked variant of [`Shadow::merge_pages_direct`] (`VICTORY_PAGE_WRITES_TRACK=1`):
    /// performs bounded direct-compare merging up to `UNWATCHED_MERGE_MAX_BYTES`,
    /// populating `conflicts` on over-budget / over-runs / missing-snapshot settles.
    fn merge_pages_direct_tracked(
        &self,
        ranges: &mut Vec<(usize, usize)>,
        runs_left: &mut usize,
        merged_any: &mut bool,
        over_budget_why: usize,
        title: &mut [u8],
        conflicts: &mut crate::page_writes::PageSet,
    ) -> Option<usize> {
        use crate::guard_reentry::{UNWATCHED_MERGE_MAX_BYTES, UnwatchedMergeOutcome, merge_unwatched_plan};
        match merge_unwatched_plan(
            ranges,
            PAGE,
            UNWATCHED_MERGE_MAX_BYTES,
            runs_left,
            title,
            |lo, slice, rl| match self.merge_page_slice_tracked(slice, lo, rl, merged_any, conflicts) {
                Ok(()) => Ok((true, 0, 0)),
                Err(2) => Err(UnwatchedMergeOutcome::SettleOverRuns),
                Err(_) => Err(UnwatchedMergeOutcome::SettleNoSnapshot),
            },
        ) {
            UnwatchedMergeOutcome::Clean | UnwatchedMergeOutcome::Merged { .. } => None,
            UnwatchedMergeOutcome::SettleOverBudget => {
                for &(a, e) in ranges.iter() {
                    conflicts.insert_bytes(a, e);
                    self.record_hot_bytes(a, e);
                }
                Some(over_budget_why)
            }
            UnwatchedMergeOutcome::SettleOverRuns => Some(2),
            UnwatchedMergeOutcome::SettleNoSnapshot => Some(3),
        }
    }

    /// Tracked variant of [`Shadow::stale_under_writes`] (`VICTORY_PAGE_WRITES_TRACK=1`):
    /// checks exact disjoint refresh `ranges` against `self.pending` without
    /// bounding-box collapse, populates `conflicts` with overlapping 4 KiB pages
    /// for narrow per-flight waits, and records hot-spot/interval counters.
    pub(crate) fn stale_under_writes_tracked(
        &self,
        ranges: &[(usize, usize)],
        conflicts: &mut crate::page_writes::PageSet,
    ) -> bool {
        crate::page_writes::note_cpu_check(ranges.len() as u64);
        let mut busy = self.busy_for_ranges(ranges);
        if busy.is_empty() || self.place.is_some() {
            crate::page_writes::note_settle_avoided(1);
            return false;
        }
        let busy_bytes = crate::guard_reentry::coalesce_ranges(&mut busy);
        if self.watched.is_not_watched() {
            let has_changes = self.unwatched_has_changes_tracked(&busy, busy_bytes, conflicts);
            if !has_changes {
                crate::page_writes::note_settle_avoided(1);
            }
            return has_changes;
        }
        let start = self.start as usize;
        let base = start / PAGE;
        let frame = crate::queue::presented();
        let recheck = crate::watch::deferred_recheck_frames();
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut any_conflict = false;
        for (a, e) in busy {
            if self.watched.is_still_deferred(a, e, frame, recheck, &crate::guard_reentry::MAPPING_EVENTS) {
                continue;
            }
            match crate::watch::asked(a, e) {
                Some((_, written)) => {
                    for page in copied.stale_pages_in(base, a, e, &written) {
                        let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                        if lo < hi {
                            conflicts.insert_bytes(lo, hi);
                            self.record_hot_bytes(lo, hi);
                            any_conflict = true;
                        }
                    }
                }
                None => {
                    conflicts.insert_bytes(a, e);
                    self.record_hot_bytes(a, e);
                    any_conflict = true;
                }
            }
        }
        if !any_conflict {
            crate::page_writes::note_settle_avoided(1);
        }
        any_conflict
    }

    /// Tracked variant of [`Shadow::merge_under_writes`] (`VICTORY_PAGE_WRITES_TRACK=1`):
    /// checks exact disjoint refresh `ranges` against `self.pending` without
    /// collapsing disjoint refreshes across gaps. Keeps watchfix's split-watch /
    /// transient / bounded unwatched-merge semantics while populating `conflicts`
    /// with the exact conflicting 4 KiB pages so the caller waits only for the
    /// flight(s) that wrote those pages.
    pub(crate) fn merge_under_writes_tracked(
        &self,
        ranges: &[(usize, usize)],
        runs_left: &mut usize,
        merged_any: &mut bool,
        conflicts: &mut crate::page_writes::PageSet,
    ) -> TrackedMergeOutcome {
        crate::page_writes::note_cpu_check(ranges.len() as u64);
        let mut busy = self.busy_for_ranges(ranges);
        if busy.is_empty() || self.place.is_some() {
            crate::page_writes::note_settle_avoided(1);
            return TrackedMergeOutcome::Disjoint;
        }
        let _ = crate::guard_reentry::coalesce_ranges(&mut busy);
        let mut title = vec![0u8; PAGE];
        if self.watched.is_not_watched() {
            if let Some(why) = self.merge_pages_direct_tracked(&mut busy, runs_left, merged_any, 0, &mut title, conflicts) {
                MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                return TrackedMergeOutcome::NeedsSettle;
            }
            crate::page_writes::note_settle_avoided(1);
            return TrackedMergeOutcome::CleanOrMerged;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let frame = crate::queue::presented();
        let recheck = crate::watch::deferred_recheck_frames();
        let watch_log = crate::watch::watch_log();
        for (a, e) in busy {
            if self.watched.is_still_deferred(a, e, frame, recheck, &crate::guard_reentry::MAPPING_EVENTS) {
                continue;
            }
            let seq_before = crate::watch::mapping_seq();
            let prev_state = self.watched.state();
            let mut detail = crate::guard_reentry::WatchProbeDetail::default();
            let mut written = WRITTEN.take();
            let now = match crate::watch::writes_into_detail(
                a,
                e,
                true,
                &mut written,
                watch_log.then_some(&mut detail),
            ) {
                crate::watch::WriteWatchResult::Watched { now, split_rescued } => {
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Watched,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    if split_rescued && watch_log {
                        self.log_watch_detail("merge_under_writes_tracked", "split-rescued", a, e, prev_state, &detail, false);
                    }
                    now
                }
                crate::watch::WriteWatchResult::Deferred => {
                    WRITTEN.set(written);
                    if self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::DeferredUnmapped,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    ) == crate::guard_reentry::DeferAction::NewlyDeferred
                    {
                        crate::guard_reentry::record_watch_deferred(1);
                    }
                    continue;
                }
                crate::watch::WriteWatchResult::Transient => {
                    WRITTEN.set(written);
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Transient,
                        seq_before,
                        a,
                        e,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    crate::guard_reentry::record_watch_transient(1);
                    if watch_log {
                        self.log_watch_detail("merge_under_writes_tracked", "transient", a, e, prev_state, &detail, false);
                    }
                    let mut single = vec![(a, e)];
                    if let Some(why) = self.merge_pages_direct_tracked(&mut single, runs_left, merged_any, 1, &mut title, conflicts) {
                        MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                        return TrackedMergeOutcome::NeedsSettle;
                    }
                    continue;
                }
                crate::watch::WriteWatchResult::NotWatchable { partial_watched } => {
                    WRITTEN.set(written);
                    if partial_watched {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::Transient,
                            seq_before,
                            a,
                            e,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        crate::guard_reentry::record_watch_transient(1);
                        if watch_log {
                            self.log_watch_detail("merge_under_writes_tracked", "partial-not-watchable", a, e, prev_state, &detail, false);
                        }
                    } else {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::NotWatchable,
                            seq_before,
                            a,
                            e,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        let after = self.watched.state();
                        if prev_state != crate::guard_reentry::WATCH_NOT_WATCHED
                            && after == crate::guard_reentry::WATCH_NOT_WATCHED
                        {
                            crate::guard_reentry::record_watch_not_watched(1);
                            if watch_log {
                                self.log_watch_detail("merge_under_writes_tracked", "became NOT_WATCHED", a, e, prev_state, &detail, true);
                            }
                        } else if after != crate::guard_reentry::WATCH_NOT_WATCHED {
                            crate::guard_reentry::record_watch_transient(1);
                            if watch_log {
                                self.log_watch_detail("merge_under_writes_tracked", "active-copy-subrange-not-watchable", a, e, prev_state, &detail, false);
                            }
                        }
                    }
                    let mut single = vec![(a, e)];
                    if let Some(why) = self.merge_pages_direct_tracked(&mut single, runs_left, merged_any, 1, &mut title, conflicts) {
                        MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                        return TrackedMergeOutcome::NeedsSettle;
                    }
                    continue;
                }
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                copied.stale_pages_in(base, a, e, &written)
            };
            WRITTEN.set(written);
            for page in stale {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                if let Err(why) = self.merge_page_slice_tracked(&mut title[..hi - lo], lo, runs_left, merged_any, conflicts) {
                    MERGE_WHY[why].fetch_add(1, Ordering::Relaxed);
                    return TrackedMergeOutcome::NeedsSettle;
                }
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    copied.set(page - base, now);
                }
            }
        }
        crate::page_writes::note_settle_avoided(1);
        TrackedMergeOutcome::CleanOrMerged
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _timed = crate::reftime::span(crate::reftime::T::Update);
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        // No shader of a submission not yet copied back writes it.
        if shadow_fast() && !self.has_pending.load(Ordering::Acquire) {
            return self.update_free(from, to);
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if !self.watched.is_not_watched() {
            let frame = crate::queue::presented();
            let recheck = crate::watch::deferred_recheck_frames();
            if self.watched.is_still_deferred(from, to, frame, recheck, &crate::guard_reentry::MAPPING_EVENTS) {
                return 0;
            }
            let seq_before = crate::watch::mapping_seq();
            let prev_state = self.watched.state();
            let watch_log = crate::watch::watch_log();
            let mut detail = crate::guard_reentry::WatchProbeDetail::default();
            let mut written = WRITTEN.take();
            let asking = crate::reftime::span(crate::reftime::T::Ask);
            let outcome = crate::watch::writes_into_detail(
                from,
                to,
                true,
                &mut written,
                watch_log.then_some(&mut detail),
            );
            drop(asking);
            match outcome {
                crate::watch::WriteWatchResult::Watched { now, split_rescued } => {
                    let copied = self.copy_stale(from, to, now, &written);
                    WRITTEN.set(written);
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Watched,
                        seq_before,
                        from,
                        to,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    if split_rescued && watch_log {
                        self.log_watch_detail("update_free", "split-rescued", from, to, prev_state, &detail, false);
                    }
                    self.refresh_check(from, to);
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        add(C::Checked, (to - from) as u64);
                        add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                    }
                    return copied;
                }
                crate::watch::WriteWatchResult::Deferred => {
                    WRITTEN.set(written);
                    let action = self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::DeferredUnmapped,
                        seq_before,
                        from,
                        to,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    if action == crate::guard_reentry::DeferAction::NewlyDeferred {
                        crate::guard_reentry::record_watch_deferred(1);
                    }
                    // Reset `copied` on these unmapped pages so once the range
                    // is committed/mapped and becomes watchable, `copy_stale`
                    // reads them fresh.
                    let base = self.start as usize / PAGE;
                    let mut had_copied = false;
                    {
                        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                        for page in from / PAGE..to.div_ceil(PAGE) {
                            if copied.get(page - base).is_some_and(|at| at != 0) {
                                had_copied = true;
                                copied.set(page - base, 0);
                            }
                        }
                    }
                    if action == crate::guard_reentry::DeferAction::NewlyDeferred || had_copied {
                        self.copy(from, to);
                        return to - from;
                    }
                    return 0;
                }
                crate::watch::WriteWatchResult::Transient => {
                    WRITTEN.set(written);
                    self.watched.record_probe(
                        crate::guard_reentry::ProbeOutcome::Transient,
                        seq_before,
                        from,
                        to,
                        frame,
                        &crate::guard_reentry::MAPPING_EVENTS,
                    );
                    crate::guard_reentry::record_watch_transient(1);
                    if watch_log {
                        self.log_watch_detail("update_free", "transient", from, to, prev_state, &detail, false);
                    }
                }
                crate::watch::WriteWatchResult::NotWatchable { partial_watched } => {
                    WRITTEN.set(written);
                    if partial_watched {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::Transient,
                            seq_before,
                            from,
                            to,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        crate::guard_reentry::record_watch_transient(1);
                        if watch_log {
                            self.log_watch_detail("update_free", "partial-not-watchable", from, to, prev_state, &detail, false);
                        }
                    } else {
                        self.watched.record_probe(
                            crate::guard_reentry::ProbeOutcome::NotWatchable,
                            seq_before,
                            from,
                            to,
                            frame,
                            &crate::guard_reentry::MAPPING_EVENTS,
                        );
                        let after = self.watched.state();
                        if prev_state != crate::guard_reentry::WATCH_NOT_WATCHED
                            && after == crate::guard_reentry::WATCH_NOT_WATCHED
                        {
                            crate::guard_reentry::record_watch_not_watched(1);
                            if watch_log {
                                self.log_watch_detail("update_free", "became NOT_WATCHED", from, to, prev_state, &detail, true);
                            }
                        } else if after != crate::guard_reentry::WATCH_NOT_WATCHED {
                            crate::guard_reentry::record_watch_transient(1);
                            if watch_log {
                                self.log_watch_detail("update_free", "active-copy-subrange-not-watchable", from, to, prev_state, &detail, false);
                            }
                        }
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let compare = refresh_compare();
        let waiting = crate::reftime::span(crate::reftime::T::CopiedWait);
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        drop(waiting);
        let planning = crate::reftime::span(crate::reftime::T::Plan);
        // Pages taken before and written since, in page order, with the
        // asking they were taken at ([`crate::watch::parts_on`]).
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let parts = crate::watch::parts_on();
        let span = (self.start as usize, (self.start + self.len) as usize);
        let mut runs = copied.plan_stale(base, span, (from, to), now, written, shadow_fast(), parts.then_some(&mut again_at));
        // With `VICTORY_REFRESH_COMPARE_TIMES=1`: the bytes of 4 KiB parts
        // the kernel named, of the pages taken before and written since.
        let mut part_bytes = 0;
        if !again_at.is_empty() {
            let parts = crate::watch::parts_written(&again_at);
            if compare_times() {
                part_bytes = parts.iter().filter(|&&p| p != crate::watch::WHOLE).map(|p| p.count_ones() as usize * (PAGE / 16)).sum();
            }
            runs = by_parts(runs, &again_at, &parts);
        }
        drop(planning);
        // The runs to compare, each `[from, to)`, and the bytes taken whole.
        let (mut compared, mut bytes): (Vec<(usize, usize)>, usize) = (Vec::new(), 0);
        let whole = crate::reftime::span(crate::reftime::T::Whole);
        for (a, b, fresh) in runs {
            if compare && !fresh {
                compared.push((a, b));
            } else {
                bytes += self.copy(a, b);
            }
        }
        drop(whole);
        if compare_times() {
            let total: usize = compared.iter().map(|&(a, b)| b - a).sum();
            let part_bytes = part_bytes.min(total);
            COMPARE_KINDS[if self.card.is_some() { 0 } else { 1 }].fetch_add(total as u64, Ordering::Relaxed);
            COMPARE_KINDS[2].fetch_add((total - part_bytes) as u64, Ordering::Relaxed);
            COMPARE_KINDS[3].fetch_add(part_bytes as u64, Ordering::Relaxed);
            COMPARE_KINDS[4].fetch_add(bytes as u64, Ordering::Relaxed);
        }
        if !compared.is_empty() {
            let _comparing = crate::reftime::span(crate::reftime::T::Compare);
            bytes += self.copy_changed_runs(&compared);
        }
        drop(copied);
        bytes
    }

    /// [`Shadow::copy`] of pages the copy took before, with
    /// [`refresh_compare`]: title memory in `runs` (each `[from, to)`, cut
    /// to the buffer) is read and compared with the copy, and only the 4 KiB
    /// steps that differ go into the copy and, for a copy in the card's
    /// memory, up to the card ([`take_changed`]); on several threads with
    /// [`wide_compare`]. Returns the bytes taken.
    fn copy_changed_runs(&self, runs: &[(usize, usize)]) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let runs: Vec<(usize, usize)> =
            runs.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|&(a, b)| a < b).collect();
        let total: usize = runs.iter().map(|&(a, b)| b - a).sum();
        let spread = wide_compare() && total >= WIDE_COMPARE && (wide_compare_everywhere() || !WIDE_WORKER.get());
        let parts = self.part_table();
        let found: Vec<Taken> = if spread {
            let data = self.data as usize;
            // The table outlives the jobs: this waits for them, and the copy
            // is held by the caller.
            let table = parts.map(|t| std::ptr::from_ref(t) as usize);
            let results: Arc<Mutex<Vec<Taken>>> = Arc::default();
            let jobs: Vec<Job> = compare_jobs(&runs)
                .into_iter()
                .map(|stretches| {
                    let results = results.clone();
                    Box::new(move || {
                        let mut out = Taken::default();
                        // SAFETY: the copy's table, alive while this runs (above).
                        let parts = table.map(|t| unsafe { &*(t as *const crate::parthash::PartTable) });
                        for (a, b) in stretches {
                            // SAFETY: inside the mapping, a stretch no other
                            // piece of work has, outside the ranges shaders
                            // are writing (`update`); the caller holds the
                            // copy's pages and waits for this.
                            unsafe { take_changed(a, b, (data + (a - start)) as *mut u8, &mut out, parts) };
                        }
                        results.lock().unwrap_or_else(|e| e.into_inner()).push(out);
                    }) as Job
                })
                .collect();
            if wide_compare_everywhere() { wide_helped(jobs) } else { wide_apart(jobs) }
            std::mem::take(&mut *results.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            let mut out = Taken::default();
            for &(a, b) in &runs {
                // SAFETY: inside the mapping (cut to the buffer above) and
                // outside the ranges shaders are writing (`update`), where
                // only the refreshing thread writes the copy.
                unsafe { take_changed(a, b, self.data.add(a - start), &mut out, parts) };
            }
            vec![out]
        };
        let (mut bytes, mut taken) = (0, 0);
        for out in &found {
            for &(at, n) in &out.runs {
                // After the bytes are in, as `copy` tells of them.
                self.changed(at - start, at - start + n);
                self.card_changed(at - start, at - start + n);
                taken += n;
            }
            for &(at, n) in &out.unread {
                // Not all of it is mapped: as `copy` takes it.
                bytes += self.copy(at, at + n);
            }
            COMPARED[0].fetch_add(out.compared as u64, Ordering::Relaxed);
            COMPARED[2].fetch_add(out.runs.len() as u64, Ordering::Relaxed);
        }
        COMPARED[1].fetch_add(taken as u64, Ordering::Relaxed);
        bytes + taken
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if self.card.is_some() && from < to && copy_changed() && self.copy_changed(from, to) {
            return to - from;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        self.forget_parts(from - start, to - start);
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.forget_parts(from - start, to - start);
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] for a copy in the card's memory, with
    /// [`copy_changed`]: title memory `[from, to)` (inside the buffer) is
    /// read beside the copy's CPU side and only the stretches that differ
    /// are stored there and noted for the card. False with nothing done if
    /// title memory could not be read whole (the caller copies as before).
    fn copy_changed(&self, from: usize, to: usize) -> bool {
        thread_local! {
            static NOW: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, n) = (self.start as usize, to - from);
        NOW.with(|now| {
            let mut now = now.borrow_mut();
            if now.len() < n {
                now.resize(n, 0);
            }
            if !crate::host::read_into(from as *const u8, &mut now[..n]) {
                return false;
            }
            // SAFETY: inside the copy's mapping (`from` and `to` are within
            // the buffer); nothing else writes the CPU side of these bytes
            // while a refresh has them (a refresh is one thread's).
            let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start).cast_const(), n) };
            let stretches = changed_chunks(&now[..n], held, COPY_CHANGED_CHUNK);
            let mut sent = 0;
            for &(at, len) in &stretches {
                self.forget_parts(from - start + at, from - start + at + len);
                // SAFETY: as above; the stretch lies inside both.
                unsafe { std::ptr::copy_nonoverlapping(now.as_ptr().add(at), self.data.add(from - start + at), len) };
                self.forget_parts(from - start + at, from - start + at + len);
                // After the bytes are in: a snapshot taken meanwhile is not current.
                self.changed(from - start + at, from - start + at + len);
                self.card_changed(from - start + at, from - start + at + len);
                sent += len;
            }
            COPY_CHANGED[0].fetch_add(n as u64, Ordering::Relaxed);
            COPY_CHANGED[1].fetch_add(sent as u64, Ordering::Relaxed);
            COPY_CHANGED[2].fetch_add(stretches.len() as u64, Ordering::Relaxed);
            let calls = COPY_CHANGED[3].fetch_add(1, Ordering::Relaxed) + 1;
            if calls.is_multiple_of(65536) {
                tracing::info!(
                    "copies in the card's memory, refreshed by what differs (VICTORY_COPY_CHANGED=1), since the start: {calls} refreshes read {} MB of title memory the title had written to; {} MB of it differed from the copy and went on to the card, in {} stretches",
                    COPY_CHANGED[0].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[1].load(Ordering::Relaxed) >> 20,
                    COPY_CHANGED[2].load(Ordering::Relaxed)
                );
            }
            true
        })
    }

    /// With `VICTORY_REFRESH_PREFILTER` and the compare
    /// ([`refresh_compare`]), of a copy in the card's memory: its part
    /// hashes, made now if not yet. `None` for other copies: their side is
    /// the buffer the card writes, which no hash could follow.
    fn part_table(&self) -> Option<&crate::parthash::PartTable> {
        if self.card.is_none() || crate::parthash::mode() == crate::parthash::Mode::Off || !refresh_compare() {
            return None;
        }
        Some(self.parts.get_or_init(|| {
            let table = crate::parthash::PartTable::new(self.start as usize, self.len as usize);
            PART_TABLE_BYTES.fetch_add(table.bytes() as u64, Ordering::Relaxed);
            table
        }))
    }

    /// The copy's CPU side changes at offsets `[from, to)` outside a
    /// compare: the hashes kept for those parts are forgotten. Called
    /// before such a write and again after it ([`crate::parthash`]).
    fn forget_parts(&self, from: usize, to: usize) {
        if let Some(table) = self.parts.get() {
            let start = self.start as usize;
            table.forget(start + from, start + to);
        }
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
        if !card.queued.swap(true, Ordering::AcqRel) {
            CARD_QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push(std::ptr::from_ref(self) as usize);
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        // The CPU's side changes below, in one branch or the other.
        self.forget_parts(at, at + n);
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            let as_read = merge_race_on().then(|| title.clone());
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                crate::host::shaders_write(start + at, &title[..]);
                crate::watch::writing_ours(start + at, n);
                merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card");
                crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                written = n;
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        self.forget_parts(at, at + n);
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        // The stretch as read: what the card did not change is the
        // title's, and may have been written again since.
        let as_read = (mapped && merge_race_on()).then(|| title.clone());
        let mut changed = false;
        self.forget_parts(at, at + n);
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        self.forget_parts(at, at + n);
        if !mapped || !changed {
            return 0;
        }
        crate::host::shaders_write(start + at, &title[..]);
        if self.put_back_own(start + at, &title[..]) {
            return n;
        }
        crate::watch::writing_ours(start + at, n);
        merge_race(as_read.as_deref(), (self.start, self.len), start + at, &title[..], "card relay");
        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
        n
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read shared by the asks that find the copy made (nearly all of them):
/// the title's recording threads and the submitting thread ask thousands
/// of times a frame, and stood in each other's way on one lock (run int-b:
/// waiting for it in `lookup` was 6% of a recording thread's samples).
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_shared() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers_shared()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> =
        buffers_shared().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// For the stale-copy detector (`crate::stale`): every copy alive in the
/// tables, title buffers' and windows'.
pub(crate) fn live_copies() -> Vec<Arc<Shadow>> {
    let mut out: Vec<Arc<Shadow>> = buffers_shared().values().filter_map(|e| e.shadow.clone()).collect();
    out.extend(LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().cloned());
    out
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false, None).map(|(shadow, _)| shadow)
}

/// The existing host copy covering `[address, address + len)`, if one was
/// already created (checks registered title buffers first, then existing
/// `LOOSE` windows when not in a registered buffer or when a small registered
/// buffer qualifies for `VICTORY_FOLD_BUFFERS`, without allocating).
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let loose_range: Option<(u64, u64)> = {
        let map = buffers_shared();
        match map
            .range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= end)
        {
            Some((_, Entry { shadow: Some(shadow), .. })) => return Some(shadow.clone()),
            Some((k, e)) => {
                let buf_len = e.end.saturating_sub(k.0);
                let size = buf_len.next_multiple_of(1 << 16);
                let big = cards() && size >= card_limits().0;
                (!big && fold_buffers() && size <= window()).then_some((k.0, e.end))
            }
            None => Some((address, end)),
        }
    };
    let (loose_start, loose_end) = loose_range?;
    let named = window_of(loose_start, loose_end, window());
    let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = map.get(&named) {
        return Some(shadow.clone());
    }
    let ask_named = window_of(address, end, window());
    if ask_named != named
        && let Some(shadow) = map.get(&ask_named)
    {
        return Some(shadow.clone());
    }
    let there = map
        .range(..=(address, u64::MAX))
        .rev()
        .take(64)
        .map(|(key, _)| *key);
    if let Some(key) = holder(there, address, end) {
        return map.get(&key).cloned();
    }
    None
}

/// Materializes a destination `Shadow` via [`find`] only when `[address,
/// address + len)` lies inside a standalone registered title buffer of at most
/// `max_buf_len` bytes that has no already-shadowed enclosing buffer. Avoids
/// allocating large unused shadows for staging buffers and prevents creating
/// overlapping shadows inside an already-shadowed heap, while allowing small
/// standalone destinations of GPU-to-GPU copies to stay on the GPU on their
/// very first copy.
pub(crate) fn find_small_registered(address: u64, len: u64, max_buf_len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let small = {
        let map = buffers_shared();
        let mut covering = map
            .range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .filter(|(_, e)| e.end >= end);
        let (k, e) = covering.next()?;
        if e.shadow.is_some() || e.end.saturating_sub(k.0) > max_buf_len {
            return None;
        }
        // Refuse if an enclosing registered buffer (e.g. the 174 MiB shared
        // heap) already owns a host shadow over this address range.
        !covering.any(|(_, outer)| outer.shadow.is_some())
    };
    if !small {
        return None;
    }
    find(address, len)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true, None).map(|(shadow, _)| shadow)
}

type ExactRange<'a> = dyn Fn(u64) -> Option<(u64, u64)> + 'a;

/// Selects a descriptor's whole backing or, when its offset requires it,
/// its own byte range. The flag says that the descriptor starts at element
/// zero of the latter. Select before allocating an otherwise unused copy.
pub(crate) fn find_or_exact(
    address: u64,
    len: u64,
    range: impl Fn(u64) -> Option<(u64, u64)>,
) -> Option<(Arc<Shadow>, bool)> {
    if crate::inplace::level() != 0 {
        // A placed buffer can add a bias to its offset after opening the
        // heap. Use the actual backing when in-place placement is enabled.
        let shadow = find(address, len)?;
        return Some(match exact_for(Some(&range), shadow.offset(address)) {
            Some(own) => (own, true),
            None => (shadow, false),
        });
    }
    lookup(address, len, false, Some(&range))
}

fn exact_for(range: Option<&ExactRange<'_>>, offset: u64) -> Option<Arc<Shadow>> {
    let (start, bytes) = range?(offset)?;
    exact(start, bytes)
}

fn lookup(
    address: u64,
    len: u64,
    any: bool,
    range: Option<&ExactRange<'_>>,
) -> Option<(Arc<Shadow>, bool)> {
    let end = address.checked_add(len.max(1))?;
    // The copy is there for nearly every ask: found under the shared lock.
    {
        let map = buffers_shared();
        let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
        match found {
            Some((_, Entry { shadow: Some(shadow), .. })) => return Some((shadow.clone(), false)),
            // To be made: below, alone.
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any, range, WindowKind::Plain);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any, range, WindowKind::Plain);
    };
    let entry = map.get_mut(&key)?;
    if let Some(own) = exact_for(range, address - key.0) {
        return Some((own, true));
    }
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && size >= card_limits().0;
        // Folded (`VICTORY_FOLD_BUFFERS`, on unless 0): a buffer small enough
        // for one window takes the window the title's own memory around it is
        // already copied into, instead of a second copy of the same bytes.
        // Two copies of one range made every submission that refreshed one
        // while a flight's shaders wrote the other wait for the card to
        // drain (neptune: 179.2 -> 160.1 ms a frame, settles 4.5 -> 1.0).
        // From viyourmom `a540bb8`.
        if !big
            && fold_buffers()
            && size <= window()
            && let Some((window, _)) = loose(key.0, entry.end, false, false, None, WindowKind::Buffers)
        {
            WINDOW_PLACED[if window.carded() { 5 } else { 6 }].fetch_add(1, Ordering::Relaxed);
            if FOLDED.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's copy is its window's (VICTORY_FOLD_BUFFERS)"
                );
            }
            entry.shadow = Some(window);
            return entry.shadow.clone().map(|shadow| (shadow, false));
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone().map(|shadow| (shadow, false));
        }
        let (buffer, data) = host()?.shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                crate::census::copy_made(key.0, len);
                let card = Card {
                    staging: buffer,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    queued: std::sync::atomic::AtomicBool::new(false),
                    size,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            note_carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone().map(|shadow| (shadow, false))
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// Whether a buffer that fits in one window takes the window of the title's
/// memory it lies in as its copy, rather than a copy of its own (on by
/// default; `VICTORY_FOLD_BUFFERS=0` gives every buffer its own copy, as
/// before). From viyourmom `a540bb8`, measured in Neptune's world.
fn fold_buffers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FOLD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Buffers that took a window as their copy since the start
/// ([`fold_buffers`]).
pub(crate) static FOLDED: AtomicU64 = AtomicU64::new(0);

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Copies of title memory outside buffers, by (start, length).
/// Read shared by the asks that find their window there, as [`BUFFERS`] is.
static LOOSE: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());

fn loose(
    address: u64,
    end: u64,
    unsized_ask: bool,
    any: bool,
    range: Option<&ExactRange<'_>>,
    kind: WindowKind,
) -> Option<(Arc<Shadow>, bool)> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // The window the ask takes, among those `map` holds.
    let pick = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // A window that is there (nearly every ask): under the shared lock.
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let (start, len) = pick(&map);
        if let Some(own) = exact_for(range, address - start) {
            return Some((own, true));
        }
        if let Some(shadow) = map.get(&(start, len)) {
            note(shadow);
            return Some((shadow.clone(), false));
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    // Chosen again: another thread may have made one meanwhile.
    let (start, len) = pick(&map);
    if let Some(own) = exact_for(range, address - start) {
        return Some((own, true));
    }
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some((shadow.clone(), false));
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        map.insert((start, len), shadow.clone());
        return Some((shadow, false));
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len, kind) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                queued: std::sync::atomic::AtomicBool::new(false),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.window_plain = card.is_some() && kind == WindowKind::Plain;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        note_carded(&shadow);
    }
    note(&shadow);
    map.insert((start, len), shadow.clone());
    Some((shadow, false))
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `own_bytes`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    if len == 0 {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_OWN_COPY=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_place_tests {
    use super::{WindowKind, WindowPlace, window_place};

    const MB: u64 = 1 << 20;
    const W: u64 = 4 * MB;

    /// A window fits while the windows on the card and it stay within the
    /// number, the last byte included.
    #[test]
    fn a_window_goes_to_the_card_up_to_the_number() {
        let at = |alive| window_place(W, WindowKind::Buffers, alive, 0, 64 * MB, None, None, 97);
        assert_eq!(at(0), WindowPlace::Card);
        assert_eq!(at(60 * MB), WindowPlace::Card);
        assert_eq!(at(60 * MB + 1), WindowPlace::Full);
        assert_eq!(at(64 * MB), WindowPlace::Full);
    }

    /// Plain windows stop at their part; windows that hold title buffers
    /// take the rest; without a part plain windows take all of it.
    #[test]
    fn plain_windows_keep_to_their_part() {
        let place = |kind, alive, plain, part| window_place(W, kind, alive, plain, 64 * MB, part, None, 97);
        assert_eq!(place(WindowKind::Plain, 16 * MB, 16 * MB, Some(16 * MB)), WindowPlace::PlainFull);
        assert_eq!(place(WindowKind::Plain, 16 * MB, 12 * MB, Some(16 * MB)), WindowPlace::Card);
        assert_eq!(place(WindowKind::Buffers, 16 * MB, 16 * MB, Some(16 * MB)), WindowPlace::Card);
        assert_eq!(place(WindowKind::Plain, 56 * MB, 56 * MB, None), WindowPlace::Card);
        // The whole number is the first test, for both kinds.
        assert_eq!(place(WindowKind::Plain, 64 * MB, 0, Some(16 * MB)), WindowPlace::Full);
        assert_eq!(place(WindowKind::Plain, 0, 0, Some(0)), WindowPlace::PlainFull);
    }

    /// The card's budget: a window may take the card up to the line, and
    /// with no budget known only the numbers count.
    #[test]
    fn the_card_keeps_its_budget_line() {
        let budget = 10_000 * MB;
        let place = |used, hundredths| {
            window_place(W, WindowKind::Buffers, 0, 0, 1024 * MB, None, Some((budget, used)), hundredths)
        };
        assert_eq!(place(budget / 100 * 97 - W, 97), WindowPlace::Card);
        assert_eq!(place(budget / 100 * 97 - W + 1, 97), WindowPlace::NoRoom);
        assert_eq!(place(budget / 100 * 80 - W + 1, 80), WindowPlace::NoRoom);
        assert_eq!(place(budget / 100 * 80, 97), WindowPlace::Card);
        assert_eq!(window_place(W, WindowKind::Plain, 0, 0, 1024 * MB, None, None, 97), WindowPlace::Card);
    }
}

#[cfg(test)]
mod window_tests {
    use super::{WINDOW, cover, grid, holder, longest_tail, tail_of, window_of};

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(test)]
mod card_merge_tests {
    use super::{Card, Shadow};
    use std::sync::Mutex;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;

    /// A plain buffer on the software adapter: what a copy's `buffer` and
    /// its card's `staging` are; the merge never touches them.
    fn warp_buffer() -> Option<ID3D12Resource> {
        // SAFETY: plain DXGI and D3D12 creation calls on the software adapter.
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
            let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
            let device = device?;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 64 << 10,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .ok()?;
            buffer
        }
    }

    /// The mixed landing the fetch inside flights must survive, on a real
    /// copy in the card's memory and its merge (`Shadow::card_merge_relay`):
    /// flights 5, 6, 7 in the air; 5 lands the old way with the queue's
    /// count at 7; the title wrote a byte that went up in send 7 into a
    /// piece flight 6's shaders write; 6 then lands from its own slot, which
    /// holds that byte as it was before send 7. The notes of sends are
    /// dropped as `card_dirty` drops them, below the mark the old-way fetch
    /// sets (`crate::host::fallback_fetched_mark`): with the mark at the
    /// landed plans' send the title's byte survives and the shader's write
    /// lands; with the mark at the fetch's count (as before the fix) the
    /// title's byte is put back to the card's older one.
    #[test]
    fn a_title_byte_sent_after_a_flight_survives_its_slot() {
        let (Some(buffer), Some(staging)) = (warp_buffer(), warp_buffer()) else {
            return;
        };
        const LEN: usize = 64 << 10;
        let (title_byte, shader_byte) = (100usize, 200usize);
        let content: Vec<u8> = (0..LEN).map(|i| (i * 7 + 3) as u8).collect();
        let land = |mark: u64| -> Vec<u8> {
            let mut title = content.clone();
            let mut side = content.clone();
            // The title's byte, refreshed into the CPU's side and sent up in send 7.
            title[title_byte] ^= 0x5a;
            side[title_byte] = title[title_byte];
            let mut shadow = Shadow::new(buffer.clone(), side.as_mut_ptr(), 0, title.as_ptr() as u64, LEN as u64);
            shadow.card = Some(Card {
                staging: staging.clone(),
                before: Mutex::new(None),
                dirty: Mutex::default(),
                sent: Mutex::new(vec![(title_byte, title_byte + 1, 7)]),
                queued: std::sync::atomic::AtomicBool::new(false),
                // 0: no card bytes counted (`Drop` takes them off again).
                size: 0,
            });
            // As `card_dirty` with the mark set by the old-way fetch.
            if let Some(card) = &shadow.card {
                card.sent.lock().unwrap().retain(|s| s.2 > mark);
            }
            // Flight 6's slot: the card's bytes behind its lists, before send 7.
            let mut slot = content.clone();
            slot[shader_byte] ^= 0xc3;
            let written = shadow.card_merge_relay(0, &slot, 6, &mut Vec::new());
            assert!(written > 0);
            drop(shadow);
            title
        };
        let fixed = land(crate::host::fallback_fetched_mark(true, 7, Some(5)));
        assert_eq!(fixed[title_byte], content[title_byte] ^ 0x5a, "the title's byte was lost");
        assert_eq!(fixed[shader_byte], content[shader_byte] ^ 0xc3, "the shader's write did not land");
        // The mark at the fetch's count: the note of send 7 is gone and the
        // older card byte is taken for a shader's write.
        let before = land(7);
        assert_eq!(before[title_byte], content[title_byte]);
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers_shared()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
