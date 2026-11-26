//! The pass that uploads textures picked by index, on a thread of its own
//! (`VICTORY_HEAP_WORKER=1`; off by default; needs `VICTORY_LATE_WAIT`).
//!
//! [`crate::draw::State::heap_textures`] runs on whichever thread of the
//! title records the frame's first shader that picks textures by index: it
//! asks what of each due texture is mapped, makes the host texture, makes a
//! staging buffer and records the copy, up to 250 ms of every frame while a
//! backlog waits, and the threads waiting for that list wait with it. The
//! detiling of what it recorded then runs on the thread that submits. With
//! the switch the pass runs here, and the recording thread only wakes it.
//!
//! What keeps the picture as it was:
//! - the uploads are recorded into host lists of ours ([`Batch`]), which the
//!   next submission of the title's runs ahead of its own lists
//!   ([`take_ready`]): texture states are settled by submission order, as
//!   between any two lists;
//! - a texture's host slot is given its view at that submission, not before
//!   ([`Publish`]): until then shaders see what the slot showed, never a
//!   texture without its contents. (A host texture may be placed in memory
//!   another texture had: `crate::placed`.) A slot the title wrote again
//!   meanwhile is left to the write's own turn in the queue;
//! - the detiling done here is checked at submission as any texture's is:
//!   memory the title wrote in between is read again;
//! - a title texture the pass works on is held ([`crate::resource::hold`]),
//!   and so is the title's heap;
//! - the uploads before the title's decoration bake, which must be there
//!   for that draw, still run on the recording thread; the worker makes way
//!   for them ([`urgent`]).
// shortcut: what a submission shows for a texture is up to a frame later
// than when the recording thread did it all; with a backlog it is earlier,
// since the pass has the whole frame instead of a slice of it.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::descriptor::Heap;
use crate::host::HostList;
use crate::object::This;

struct WorkerUpload {
    dst: crate::resource::Held,
    alias_src: Option<crate::resource::Held>,
    rec_gen: u64,
}

thread_local! {
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
    static WORKER_MADE: RefCell<Vec<crate::resource::Held>> = const { RefCell::new(Vec::new()) };
    static WORKER_UPLOADS: RefCell<Vec<WorkerUpload>> = const { RefCell::new(Vec::new()) };
}

#[cfg(test)]
static TEST_FAIL_SURVIVOR_FRESH_LIST: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
fn set_test_fail_survivor_fresh_list(fail: bool) {
    TEST_FAIL_SURVIVOR_FRESH_LIST.store(fail, Relaxed);
}

fn alloc_survivor_list() -> Option<HostList> {
    #[cfg(test)]
    if TEST_FAIL_SURVIVOR_FRESH_LIST.load(Relaxed) {
        return None;
    }
    crate::list::fresh_list()
}

/// Whether this thread is currently executing a worker pass (`heap_worker`).
pub(crate) fn in_worker() -> bool {
    IN_WORKER.get()
}

/// Records an upload or alias copy added to the worker's currently open list so
/// submission can check whether a title GPU write superseded it before the list
/// ran (and retain any alias source across superseded reconstruction).
pub(crate) fn note_worker_upload(
    this: This,
    alias_src: Option<crate::resource::Held>,
    gpu_write_gen: u64,
) {
    if !IN_WORKER.get() {
        return;
    }
    WORKER_UPLOADS.with(|u| {
        let mut uploads = u.borrow_mut();
        if let Some(entry) = uploads.iter_mut().find(|u| u.dst.ptr() == this) {
            if alias_src.is_some() {
                entry.alias_src = alias_src;
            }
            entry.rec_gen = entry.rec_gen.min(gpu_write_gen);
        } else if let Some(held) = crate::resource::hold(this) {
            uploads.push(WorkerUpload {
                dst: held,
                alias_src,
                rec_gen: gpu_write_gen,
            });
        }
    });
}

/// Records a texture whose host copy was created by the worker during the
/// current iteration so its publication wait stays active until its upload list
/// is ordered onto the submission queue.
pub(crate) fn note_made_texture(this: This) {
    let already = WORKER_MADE.with(|m| m.borrow().iter().any(|h| h.ptr() == this));
    if !already && let Some(held) = crate::resource::hold(this) {
        WORKER_MADE.with(|m| m.borrow_mut().push(held));
    }
}

/// Clears any thread-local `WORKER_MADE` textures if a worker iteration did not
/// attach them to a `Batch` before returning or continuing.
pub(crate) fn abandon_worker_made() {
    WORKER_UPLOADS.with(|u| u.borrow_mut().clear());
    let made = WORKER_MADE.with(|m| std::mem::take(&mut *m.borrow_mut()));
    for held in made {
        crate::resource::clear_ahead_pending(held.ptr());
        crate::descriptor::texture_made(held.ptr() as usize);
    }
}

struct WorkerScope(bool);

impl Drop for WorkerScope {
    fn drop(&mut self) {
        abandon_worker_made();
        IN_WORKER.set(self.0);
    }
}

#[cfg(test)]
pub(crate) fn with_worker_scope<T>(f: impl FnOnce() -> T) -> T {
    let _scope = WorkerScope(IN_WORKER.replace(true));
    f()
}

/// Whether the pass runs on its own thread now.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WORKER").is_some_and(|v| v == "1")) && crate::host::late()
}

/// For the frame line, since the last one: nanoseconds the worker was at
/// work, of them detiling, lists given to submissions, textures published,
/// slots the title had written again, and textures in those lists whose
/// detiling was not done here.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One upload list holds at most this much texture memory, or this many
/// milliseconds of work, so that its textures show soon.
const LIST_BYTES: u64 = 48 << 20;
const LIST_MS: u128 = 40;

/// A view to give a host slot once its texture's upload is in the queue:
/// the title's heap, the slot, the record's handle, and the record's key as
/// it was when the upload was recorded.
pub(crate) struct Publish {
    heap: usize,
    index: u32,
    handle: u64,
    key: u64,
    _held: Option<crate::resource::Held>,
}

/// Holds a reference to a title heap.
pub(crate) struct HeldHeap(This);
// SAFETY: a reference counted title object, of which only the count and the
// parts behind locks are touched.
unsafe impl Send for HeldHeap {}
// SAFETY: methods on the underlying heap synchronize internally and its COM
// refcount uses atomics.
unsafe impl Sync for HeldHeap {}

impl HeldHeap {
    pub(crate) fn new(heap: &Heap) -> Self {
        let this = std::ptr::from_ref(heap).cast();
        crate::object::add_ref(this);
        HeldHeap(this)
    }

    /// Holds `this` alive if it is a registered shader-visible heap with at
    /// least one live COM reference.
    #[cfg(windows)]
    pub(crate) fn from_alive(this: This) -> Option<Self> {
        crate::descriptor::shader_heap_alive(this)
    }

    /// Holds `this` alive when the caller already holds `SHADER_HEAPS.read()`.
    #[cfg(windows)]
    pub(crate) fn from_alive_under_shader_heaps(this: This) -> Option<Self> {
        crate::object::add_ref_alive(this).then_some(HeldHeap(this))
    }

    pub(crate) fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

/// Acquires a [`HeldHeap`] keep-alive token for `heap`.
pub(crate) fn hold_heap(heap: &Heap) -> HeldHeap {
    HeldHeap::new(heap)
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_boxed::<Heap>(self.0);
    }
}

/// A closed upload list, and what is published when it is submitted.
struct Ready {
    list: HostList,
    publish: Vec<Publish>,
    made_textures: Vec<crate::resource::Held>,
    uploads: Vec<WorkerUpload>,
    _heap: HeldHeap,
}
// SAFETY: D3D12 objects are free-threaded; the list is closed and touched
// by nobody until it is taken out.
unsafe impl Send for Ready {}

/// Closed worker upload lists and their pending slot publications, taken under
/// the host submission lock and published only once prior GPU flights settle.
pub(crate) struct PendingReady(Vec<Ready>);

impl PendingReady {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

static READY: Mutex<Vec<Ready>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a pass on the worker's thread records into: one upload list after
/// the other, made when first needed.
pub(crate) struct Batch {
    heap: This,
    list: Option<HostList>,
    publish: Vec<Publish>,
    made_textures: Vec<crate::resource::Held>,
    uploads: Vec<WorkerUpload>,
    bytes: u64,
    began: std::time::Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            list: None,
            publish: Vec::new(),
            made_textures: Vec::new(),
            uploads: Vec::new(),
            bytes: 0,
            began: std::time::Instant::now(),
        }
    }

    /// The open upload list.
    pub(crate) fn list(&mut self) -> Option<&HostList> {
        if self.list.is_none() {
            self.list = crate::list::fresh_list();
            self.began = std::time::Instant::now();
        }
        self.list.as_ref()
    }

    /// Attaches textures created on this worker thread during the current
    /// iteration to the open upload list so their descriptors stay waiting
    /// until this batch is submitted.
    pub(crate) fn take_worker_made(&mut self) {
        WORKER_MADE.with(|m| self.made_textures.extend(m.borrow_mut().drain(..)));
        WORKER_UPLOADS.with(|u| self.uploads.extend(u.borrow_mut().drain(..)));
    }

    /// Slot `index` (its record at `handle`, then with `key`) shows its
    /// texture when the open list is submitted, keeping `held` alive until
    /// publication completes.
    pub(crate) fn publish(
        &mut self,
        index: u32,
        handle: u64,
        key: u64,
        held: Option<crate::resource::Held>,
    ) {
        self.publish.push(Publish {
            heap: self.heap as usize,
            index,
            handle,
            key,
            _held: held,
        });
    }

    /// `bytes` more of texture memory in the open list, which is closed
    /// and handed over when it holds enough.
    pub(crate) fn uploaded(&mut self, bytes: u64) {
        self.bytes += bytes;
        if self.bytes >= LIST_BYTES || self.began.elapsed().as_millis() >= LIST_MS {
            self.flush();
        }
    }

    /// Detiles what the open list uploads, closes it and hands it to the
    /// next submission.
    fn flush(&mut self) {
        self.bytes = 0;
        let publish = std::mem::take(&mut self.publish);
        let made_textures = std::mem::take(&mut self.made_textures);
        let mut uploads = std::mem::take(&mut self.uploads);
        WORKER_UPLOADS.with(|u| uploads.extend(u.borrow_mut().drain(..)));
        let Some(list) = self.list.take() else {
            for held in made_textures {
                crate::resource::clear_ahead_pending(held.ptr());
                crate::descriptor::texture_made(held.ptr() as usize);
            }
            return;
        };
        let started = std::time::Instant::now();
        let left = list.refresh_textures_ahead();
        STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        STATS[5].fetch_add(left, Relaxed);
        list.close();
        let heap = HeldHeap::new(crate::descriptor::heap(self.heap));
        lock(&READY).push(Ready {
            list,
            publish,
            made_textures,
            uploads,
            _heap: heap,
        });
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Takes any closed upload lists ready from the worker without publishing
/// their slots yet (the caller publishes them under the submission lock after
/// settling prior flights).
pub(crate) fn take_pending() -> PendingReady {
    #[cfg(not(test))]
    if JOB.get().is_none() {
        return PendingReady(Vec::new());
    }
    PendingReady(std::mem::take(&mut *lock(&READY)))
}

/// Releases `pending`'s texture-creation gates, publishes its host slots while
/// keeping `_heap` and `_held` alive, and returns `(lists, held_guards,
/// heap_guards)` where both guard vectors must stay alive through
/// `descriptor::make_waiting()` and upload submission.
#[cfg(test)]
pub(crate) fn publish_pending(
    pending: PendingReady,
) -> (Vec<HostList>, Vec<crate::resource::Held>, Vec<HeldHeap>) {
    let (lists, held_guards, heap_guards, _) = publish_pending_with_uploads(pending);
    (lists, held_guards, heap_guards)
}

/// Releases `pending`'s texture-creation gates (unless survivor reconstruction
/// failed), publishes its host slots while keeping `_heap` and `_held` alive,
/// and returns `(lists, held_guards, heap_guards, uploaded_addrs)`.
pub(crate) fn publish_pending_with_uploads(
    pending: PendingReady,
) -> (
    Vec<HostList>,
    Vec<crate::resource::Held>,
    Vec<HeldHeap>,
    std::collections::HashSet<usize>,
) {
    if pending.0.is_empty() {
        return (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            std::collections::HashSet::new(),
        );
    }
    STATS[2].fetch_add(pending.0.len() as u64, Relaxed);
    let mut lists = Vec::with_capacity(pending.0.len());
    let mut held_guards = Vec::new();
    let mut heap_guards = Vec::with_capacity(pending.0.len());
    let mut ahead_uploaded = std::collections::HashSet::new();
    for r in pending.0 {
        let ready_heap = r._heap;
        let superseded = r.uploads.iter().any(|u| {
            crate::texture::gpu_write_gen(u.dst.ptr() as usize) > u.rec_gen
        });
        let mut failed_survivors = std::collections::HashSet::new();
        if superseded {
            let survivor_list = alloc_survivor_list();
            let mut batch_uploaded = Vec::new();
            for u in r.uploads {
                let tex = u.dst.ptr();
                let addr = tex as usize;
                if crate::texture::gpu_write_gen(addr) > u.rec_gen {
                    held_guards.push(u.dst);
                    if let Some(src) = u.alias_src {
                        held_guards.push(src);
                    }
                    continue;
                }
                let ok = match survivor_list.as_ref() {
                    Some(fl) => {
                        let ok = if let Some(ref src_held) = u.alias_src {
                            crate::texture::alias(fl, tex, src_held)
                        } else if crate::texture::host_wrote(addr) {
                            true
                        } else if let Some(ht) = crate::resource::host_copy(tex)
                            && crate::texture::title_written(&ht.texture)
                        {
                            let was_staged = crate::texture::is_staged(tex);
                            let ok = crate::texture::upload_checked(fl, tex, &ht.texture);
                            if !was_staged {
                                crate::texture::unstage(tex);
                            }
                            ok
                        } else {
                            false
                        };
                        if ok {
                            crate::list::ensure_state(fl, tex, 0xC0);
                            batch_uploaded.push(addr);
                        }
                        ok
                    }
                    None => false,
                };
                if !ok && !crate::texture::host_wrote(addr) {
                    failed_survivors.insert(addr);
                }
                held_guards.push(u.dst);
                if let Some(src) = u.alias_src {
                    held_guards.push(src);
                }
            }
            if let Some(fl) = survivor_list {
                if !batch_uploaded.is_empty() {
                    fl.refresh_textures_ahead();
                    fl.close();
                    lists.push(fl);
                    ahead_uploaded.extend(batch_uploaded);
                } else {
                    crate::list::recycle(vec![crate::list::Detached::ours(fl)], &[0]);
                }
            }
            crate::list::recycle(vec![crate::list::Detached::ours(r.list)], &[0]);
        } else {
            for u in r.uploads {
                ahead_uploaded.insert(u.dst.ptr() as usize);
                held_guards.push(u.dst);
                if let Some(src) = u.alias_src {
                    held_guards.push(src);
                }
            }
            lists.push(r.list);
        }
        for h in r.made_textures {
            let addr = h.ptr() as usize;
            if !failed_survivors.contains(&addr) {
                crate::resource::clear_ahead_pending(h.ptr());
                crate::descriptor::texture_made(addr);
            }
            held_guards.push(h);
        }
        for p in r.publish {
            let publish_heap = if p.heap == ready_heap.0 as usize {
                None
            } else {
                HeldHeap::from_alive(p.heap as This)
            };
            let heap = publish_heap.as_ref().unwrap_or(&ready_heap).heap();
            let target_failed = !failed_survivors.is_empty() && {
                let held_hit = p
                    ._held
                    .as_ref()
                    .is_some_and(|h| failed_survivors.contains(&(h.ptr() as usize)));
                if held_hit {
                    true
                } else if p._held.is_none() {
                    crate::descriptor::view(p.handle).is_some_and(|v| match v {
                        crate::descriptor::View::Shader(r, _) => failed_survivors.contains(&r),
                        crate::descriptor::View::Placed(false, res_words, desc)
                            if res_words[0] != 1 =>
                        {
                            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                            crate::resource::texture_at_made(address, &res_words)
                                .is_some_and(|r| failed_survivors.contains(&(r as usize)))
                        }
                        _ => false,
                    })
                } else {
                    false
                }
            };
            if target_failed {
                if let Some(host) = heap.host() {
                    host.requeue_texture_slot(p.index, crate::frame::current());
                }
            } else if let Some(host) = heap.host() {
                let shown = host.publish(p.index, p.handle, p.key);
                STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
            }
            if let Some(h) = publish_heap {
                heap_guards.push(h);
            }
            if let Some(h) = p._held {
                held_guards.push(h);
            }
        }
        heap_guards.push(ready_heap);
    }
    (lists, held_guards, heap_guards, ahead_uploaded)
}

/// The heap the next pass is over, and what wakes the worker.
struct Job {
    heap: Mutex<Option<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
/// Held by whoever runs the pass.
static PASS: Mutex<()> = Mutex::new(());
/// A recording thread waits for [`PASS`].
static URGENT: AtomicBool = AtomicBool::new(false);

/// A pass over `heap` is due (once a frame). False if there is no worker:
/// the caller runs the pass itself.
pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job { heap: Mutex::new(None), wake: Condvar::new() });
        match std::thread::Builder::new().name("victory-heap".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!("textures picked by index are uploaded by a thread of their own (VICTORY_HEAP_WORKER)");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for textures picked by index");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    *lock(&job.heap) = Some(HeldHeap::new(heap));
    job.wake.notify_one();
    true
}

/// Takes the pass from the worker for the caller, which cannot wait for a
/// later submission: what the worker has recorded so far is handed over
/// first, so the caller's list runs behind it.
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    URGENT.store(true, Relaxed);
    let pass = lock(&PASS);
    URGENT.store(false, Relaxed);
    pass
}

/// Whether the worker is to stop where it is ([`urgent`]).
pub(crate) fn make_way() -> bool {
    URGENT.load(Relaxed)
}

fn worker() {
    let Some(job) = JOB.get() else {
        return;
    };
    loop {
        let heap = {
            let mut next = lock(&job.heap);
            loop {
                match next.take() {
                    Some(heap) => break heap,
                    None => next = job.wake.wait(next).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let started = std::time::Instant::now();
        {
            let _scope = WorkerScope(IN_WORKER.replace(true));
            let _pass = lock(&PASS);
            let heap = heap.heap();
            if let Some(host) = heap.host() {
                let mut batch = Batch::new(heap);
                crate::draw::State::heap_textures(crate::draw::Into::Ahead(&mut batch), heap, host);
            }
        }
        STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        // Whoever wants the pass now has it first.
        while make_way() {
            std::thread::yield_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Condvar, Mutex};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    /// Serialize `heap_worker::tests` because they share process-global `READY`,
    /// `WAITING`, `MADE_LATE`, and descriptor test hooks.
    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn worker_texture_stays_waiting_until_submitted_and_survives_release() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };
        let vh = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let h0 = heap.handle(0).expect("slot 0");
        let h1 = heap.handle(1).expect("slot 1");
        let host_heap = heap.host().expect("host heap");

        let tex = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // Write non-zero texels so `texture::upload` + deferred `Staging::refresh` read live backing memory.
        let tex_data = crate::resource::test_texture_data(tex);
        assert!(!tex_data.is_null());
        // SAFETY: `test_filled_texture(4, 4, R8G8B8A8)` allocates at least 64 bytes.
        unsafe { std::ptr::write_bytes(tex_data, 0x5A, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), h0);
        crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), h1);
        host_heap.mirror(0, h0, false);
        assert!(!host_heap.made(0), "slot 0 must wait while texture has no host copy");

        with_worker_scope(|| {
            let mut batch = Batch::new(heap);
            let list = batch.list().expect("worker upload list");
            let ht = crate::resource::host_copy(tex).expect("host copy");
            crate::texture::upload(list, tex, &ht.texture);
            batch.take_worker_made();
            let (_, key1) = crate::descriptor::view_and_key(h1).expect("slot 1 view");
            let held = crate::resource::hold(tex);
            assert!(held.is_some());
            batch.publish(1, h1, key1, held);
        });

        // P1-1a: non-worker thread still sees texture waiting and make_waiting() does not expose slot 0 yet.
        assert!(crate::resource::host_waits(tex));
        crate::descriptor::make_waiting();
        assert!(!host_heap.made(0), "waiting slot 0 stayed unmade before upload submission");
        assert!(!host_heap.made(1), "published slot 1 stayed unmade in READY before submit");

        // P1-2: releasing title ref while Ready still holds Held keeps resource alive.
        crate::resource::test_release_resource(tex);
        assert!(crate::resource::hold(tex).is_some(), "Held kept released texture alive in Ready");

        // Publish on submission: clears gate, makes slot 1, and lets make_waiting() make slot 0.
        let pending = take_pending();
        assert!(!pending.is_empty());
        let (lists, guards, heap_guards) = publish_pending(pending);
        assert_eq!(lists.len(), 1);
        assert!(host_heap.made(1), "slot 1 published at submission");
        assert!(!crate::resource::host_waits(tex));
        crate::descriptor::make_waiting();
        assert!(host_heap.made(0), "slot 0 made after publish_pending + make_waiting");

        drop((guards, heap_guards));
        assert!(
            crate::resource::hold(tex).is_some(),
            "Step::Texture must keep released texture alive until submission reset"
        );
        let refs: Vec<&HostList> = lists.iter().collect();
        host.execute(&refs);
        // SAFETY: live device query after deferred `Staging::refresh` and texture upload.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        let order: Vec<usize> = (0..lists.len()).collect();
        crate::list::recycle(
            lists.into_iter().map(crate::list::Detached::ours).collect(),
            &order,
        );
        assert!(
            crate::resource::hold(tex).is_none(),
            "last Held released after list recycle/reset"
        );
        crate::descriptor::test_release_heap(vh);
    }

    #[test]
    fn worker_placed_and_object_textures_block_write_sync_and_draw_mirrors_until_submit() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_SHADER_RESOURCE_VIEW_DESC,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };
        // SAFETY: private write-watched descriptor heap page and 4 KiB placed texture memory.
        let heap_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        };
        assert!(!heap_mem.is_null());
        let tex_mem = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!tex_mem.is_null());
        // SAFETY: 4x4 RGBA8 = 64 bytes within `tex_mem`.
        unsafe { std::ptr::write_bytes(tex_mem.cast::<u8>(), 0xAB, 64) };

        let vh = crate::descriptor::test_create_heap(0, 8, heap_mem as u64, 4096);
        let heap = crate::descriptor::heap(vh);
        let host_heap = heap.host().expect("host heap");
        let obj_tex = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: `obj_tex` backing holds at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(obj_tex), 0x3C, 64) };

        let res_words = crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        // SAFETY: layout-identical 40-byte SRV description.
        let srv10: [u32; 10] =
            unsafe { std::ptr::from_ref(&srv).cast::<[u32; 10]>().read_unaligned() };
        let mut view_words = [0u32; 16];
        view_words[..10].copy_from_slice(&srv10);
        let addr = tex_mem as u64;
        view_words[10] = addr as u32;
        view_words[11] = (addr >> 32) as u32;

        let handles: Vec<u64> = (0..6).map(|i| heap.handle(i).expect("slot")).collect();
        crate::descriptor::create_placed_srv(std::ptr::null(), &res_words, &view_words, handles[0]);
        crate::descriptor::create_srv(std::ptr::null(), obj_tex, std::ptr::null(), handles[1]);
        assert!(!host_heap.made(0));
        assert!(!host_heap.made(1));

        let dyn0 = host_heap.dynamic(2).expect("dynamic slots");
        let vh_addr = vh as usize;
        let obj_addr = obj_tex as usize;

        with_worker_scope(|| {
            let mut batch = Batch::new(heap);
            let list = batch.list().expect("worker upload list");

            let (view0, key0) = crate::descriptor::view_and_key(handles[0]).expect("slot 0 view");
            let placed_view = crate::descriptor::host::placed_texture(&view0).expect("placed_texture");
            let crate::descriptor::View::Shader(placed_res, _) = placed_view else {
                panic!("expected placed View::Shader");
            };
            let placed_r = placed_res as This;
            let ht0 = crate::resource::host_resource(placed_r).expect("placed host resource");
            crate::texture::upload(list, placed_r, &ht0);
            batch.take_worker_made();
            batch.publish(0, handles[0], key0, crate::resource::hold(placed_r));

            let ht1 = crate::resource::host_copy(obj_tex).expect("object host resource");
            crate::texture::upload(batch.list().expect("worker upload list"), obj_tex, &ht1.texture);
            batch.take_worker_made();
            let (view1, key1) = crate::descriptor::view_and_key(handles[1]).expect("slot 1 view");
            batch.publish(1, handles[1], key1, crate::resource::hold(obj_tex));

            assert!(crate::resource::is_ahead_pending(placed_r) == false, "in_worker must see false");
            assert!(crate::resource::is_ahead_pending(obj_tex) == false, "in_worker must see false");

            // While worker batch is still open, test all non-worker mirror paths on an outer thread.
            let h2 = handles[2];
            let h3 = handles[3];
            let h4 = handles[4];
            let h5 = handles[5];
            let h0 = handles[0];
            let h1 = handles[1];
            let view0_c = view0.clone();
            let view1_c = view1.clone();
            std::thread::scope(|s| {
                s.spawn(move || {
                    let outer_heap = crate::descriptor::heap(vh_addr as This);
                    let outer_host = outer_heap.host().expect("outer host heap");
                    let obj = obj_addr as This;

                    // 1. Descriptor write mirror (`for_draw = false`) must defer both.
                    crate::descriptor::create_placed_srv(std::ptr::null(), &res_words, &view_words, h2);
                    crate::descriptor::create_srv(std::ptr::null(), obj, std::ptr::null(), h3);
                    assert!(!outer_host.made(2), "placed write mirror stayed unmade");
                    assert!(!outer_host.made(3), "object write mirror stayed unmade");
                    assert!(!outer_host.keeps(2));
                    assert!(!outer_host.keeps(3));

                    // 2. Raw copy + `sync_heaps()` must defer both.
                    // SAFETY: copying 12-byte record headers across valid descriptor slots on write-watched page.
                    unsafe {
                        let p2 = (h2 as *const [u32; 3]).read_unaligned();
                        (h4 as *mut [u32; 3]).write_unaligned(p2);
                        let p3 = (h3 as *const [u32; 3]).read_unaligned();
                        (h5 as *mut [u32; 3]).write_unaligned(p3);
                    }
                    crate::descriptor::sync_heaps();
                    assert!(!outer_host.made(4), "placed sync_heaps stayed unmade");
                    assert!(!outer_host.made(5), "object sync_heaps stayed unmade");
                    assert!(!outer_host.keeps(4));
                    assert!(!outer_host.keeps(5));

                    // 3. Draw-time mirrors (`for_draw = true`) must also defer while ahead_pending.
                    let _ = outer_host.mirror(2, h2, true);
                    let _ = outer_host.mirror(3, h3, true);
                    let _ = outer_host.mirror(4, h4, true);
                    let _ = outer_host.mirror(5, h5, true);
                    for i in 2..=5 {
                        assert!(!outer_host.made(i), "draw-time mirror slot {i} must stay unmade");
                        assert!(!outer_host.keeps(i), "draw-time mirror slot {i} kept null");
                    }

                    // 4. Dynamic table slots (`make_at`) must stay null while ahead_pending.
                    assert!(outer_host.make_at(dyn0, &view0_c).is_some());
                    assert!(outer_host.make_at(dyn0 + 1, &view1_c).is_some());
                    assert!(!outer_host.keeps(dyn0), "placed dynamic slot stayed null");
                    assert!(!outer_host.keeps(dyn0 + 1), "object dynamic slot stayed null");

                    // 5. Waiting slots 0 and 1 stay unmade even if `make_waiting()` runs early.
                    let _ = outer_host.mirror(0, h0, true);
                    let _ = outer_host.mirror(1, h1, true);
                    crate::descriptor::make_waiting();
                    assert!(!outer_host.made(0));
                    assert!(!outer_host.made(1));
                })
                .join()
                .unwrap();
            });
            drop(batch);
        });

        let pending = take_pending();
        assert_eq!(pending.0.len(), 1);
        let (lists, guards, heap_guards) = publish_pending(pending);
        crate::descriptor::make_waiting();

        for i in 0..=5 {
            assert!(host_heap.made(i), "slot {i} must be populated after publish + make_waiting");
            assert!(host_heap.keeps(i), "slot {i} must hold host texture after publish + make_waiting");
        }
        drop((guards, heap_guards));

        let refs: Vec<&HostList> = lists.iter().collect();
        host.execute(&refs);
        // SAFETY: live device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        let order: Vec<usize> = (0..lists.len()).collect();
        crate::list::recycle(
            lists.into_iter().map(crate::list::Detached::ours).collect(),
            &order,
        );
        crate::resource::test_release_resource(obj_tex);
        crate::descriptor::test_release_heap(vh);
        // SAFETY: heap was released/unregistered above; leave `tex_mem` mapped since `PLACED_TEXTURES` keeps `placed_r`.
        unsafe { VirtualFree(heap_mem, 0, MEM_RELEASE) };
    }

    #[test]
    fn released_waiting_texture_in_made_late_does_not_uaf_on_make_waiting() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(_host) = crate::host::test_host() else {
            return;
        };
        let vh = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let h0 = heap.handle(0).expect("slot 0");
        let h1 = heap.handle(1).expect("slot 1");
        let host_heap = heap.host().expect("host heap");

        let tex = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), h0);
        host_heap.mirror(0, h0, false);
        assert!(!host_heap.made(0));

        // Simulate `texture_made` pushed into `MADE_LATE`, then title releases and frees `tex`
        // before `make_waiting()` runs. `forget` removes from `MADE_LATE`/`WAITING`, and a
        // later stale `texture_made(tex as usize)` entry is still rejected safely via `hold()`.
        crate::descriptor::texture_made(tex as usize);
        crate::resource::test_release_resource(tex);
        assert!(crate::resource::hold(tex).is_none(), "texture must be released");
        assert!(!crate::resource::is_ahead_pending(tex));
        crate::descriptor::make_waiting();

        // Also test an orphaned address explicitly injected into `MADE_LATE` + released object.
        let tex2 = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        crate::descriptor::create_srv(std::ptr::null(), tex2, std::ptr::null(), h1);
        host_heap.mirror(1, h1, false);
        crate::resource::test_release_resource(tex2);
        crate::descriptor::texture_made(tex2 as usize);
        assert!(!crate::resource::is_ahead_pending(tex2));
        crate::descriptor::make_waiting();
        assert!(!host_heap.made(0));
        assert!(!host_heap.made(1));

        crate::descriptor::test_release_heap(vh);
    }

    #[test]
    fn worker_creation_interleaving_defers_without_poisoning_made_key() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_SHADER_RESOURCE_VIEW_DESC,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };
        // SAFETY: private 4 KiB placed texture memory.
        let tex_mem =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!tex_mem.is_null());
        // SAFETY: 4x4 RGBA8 = 64 bytes within `tex_mem`.
        unsafe { std::ptr::write_bytes(tex_mem.cast::<u8>(), 0x7E, 64) };

        let vh = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let host_heap = heap.host().expect("host heap");
        let h0 = heap.handle(0).expect("slot 0");
        let h1 = heap.handle(1).expect("slot 1");

        let obj_tex = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: `obj_tex` backing holds at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(obj_tex), 0x4D, 64) };
        let res_words =
            crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        // SAFETY: layout-identical 40-byte SRV description.
        let srv10: [u32; 10] =
            unsafe { std::ptr::from_ref(&srv).cast::<[u32; 10]>().read_unaligned() };
        let mut view_words = [0u32; 16];
        view_words[..10].copy_from_slice(&srv10);
        let addr = tex_mem as u64;
        view_words[10] = addr as u32;
        view_words[11] = (addr >> 32) as u32;

        // Seed slots without calling `mirror` on `h0`/`h1` before releasing stale hooks.
        crate::descriptor::create_srv(std::ptr::null(), obj_tex, std::ptr::null(), h0);
        crate::descriptor::create_placed_srv(std::ptr::null(), &res_words, &view_words, h1);
        assert!(!host_heap.made(0));
        assert!(!host_heap.made(1));

        // Phase A: Worker creates placed wrapper in `texture_at` BEFORE `host_resource`.
        // Verify another thread already observes `is_ahead_pending == true` and
        // `host_resource_for_view == Err(true)` immediately after `texture_at`.
        let vh_addr = vh as usize;
        let obj_addr = obj_tex as usize;

        // Synchronizer: phase 0 = wait hook entry on slot 0, phase 1 = worker created obj_tex + placed_r, phase 2 = proceed.
        #[derive(Default)]
        struct Gate {
            stage: u8,
        }
        let gate = Arc::new((Mutex::new(Gate::default()), Condvar::new()));
        let gate_hook = gate.clone();
        crate::descriptor::host::set_test_before_make_hook(Some(Arc::new(move |slot| {
            if slot != 0 {
                return;
            }
            let (lock, cv) = &*gate_hook;
            let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
            if g.stage != 0 {
                return;
            }
            g.stage = 1;
            cv.notify_all();
            while g.stage < 2 {
                g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        })));

        std::thread::scope(|s| {
            let gate_draw = gate.clone();
            let draw_thread = s.spawn(move || {
                let outer_heap = crate::descriptor::heap(vh_addr as This);
                let outer_host = outer_heap.host().expect("outer host heap");
                // Draw-time mirror enters `mirror_words_locked` while `ahead_pending` is false,
                // then pauses inside `TEST_BEFORE_MAKE_HOOK(0)` until worker sets `ahead_pending = true`.
                let res = outer_host.mirror_for_draw(0, h0);
                assert!(
                    matches!(res, Some((_, Some(_)))),
                    "raced draw-time mirror must report deferred_tex=Some(_)"
                );
                assert!(
                    !outer_host.made(0),
                    "deferred slot 0 must NOT poison `made[0] = key`"
                );
                assert!(!outer_host.keeps(0), "deferred slot 0 kept null");

                // Also test placed texture race when `texture_at` happened on worker right before `host_resource`.
                let (lock, cv) = &*gate_draw;
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                g.stage = 3;
                cv.notify_all();
                while g.stage < 4 {
                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                drop(g);
                let res1 = outer_host.mirror_for_draw(1, h1);
                assert!(matches!(res1, Some((_, Some(_)))));
                assert!(!outer_host.made(1), "slot 1 stayed unmade while placed texture is ahead_pending");
                assert!(!outer_host.keeps(1));
            });

            // Wait until `draw_thread` passed the initial `ahead_pending` check on slot 0.
            {
                let (lock, cv) = &*gate;
                let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                while g.stage < 1 {
                    g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }

            with_worker_scope(|| {
                let heap = crate::descriptor::heap(vh_addr as This);
                let mut batch = Batch::new(heap);
                let list = batch.list().expect("worker list");
                let ht = crate::resource::host_copy(obj_addr as This).expect("obj host copy");
                crate::texture::upload(list, obj_addr as This, &ht.texture);
                batch.take_worker_made();
                let (_, key0) = crate::descriptor::view_and_key(h0).expect("slot 0 view");
                batch.publish(0, h0, key0, crate::resource::hold(obj_addr as This));

                // Resume `draw_thread` while `obj_tex` is `ahead_pending` inside `make_checked`.
                {
                    let (lock, cv) = &*gate;
                    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    g.stage = 2;
                    cv.notify_all();
                    while g.stage < 3 {
                        g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                }

                // Now create placed wrapper in `texture_at` BEFORE `host_resource`.
                let (view1, key1) = crate::descriptor::view_and_key(h1).expect("slot 1 view");
                let placed_view = crate::descriptor::host::placed_texture(&view1).expect("placed_texture");
                let crate::descriptor::View::Shader(placed_res, _) = placed_view else {
                    panic!("expected View::Shader");
                };
                let placed_r = placed_res as This;
                let placed_addr = placed_r as usize;
                // Verify an outer thread sees `is_ahead_pending` + `Err(true)` BEFORE `host_resource` runs on worker.
                s.spawn(move || {
                    let r = placed_addr as This;
                    assert!(crate::resource::is_ahead_pending(r));
                    assert!(matches!(crate::resource::host_resource_for_view(r), Err(true)));
                })
                .join()
                .unwrap();
                assert!(
                    matches!(crate::resource::host_resource_for_view(placed_r), Ok(_)),
                    "inside worker must see texture"
                );

                let ht1 = crate::resource::host_resource(placed_r).expect("placed host copy");
                crate::texture::upload(batch.list().expect("worker list"), placed_r, &ht1);
                batch.take_worker_made();
                batch.publish(1, h1, key1, crate::resource::hold(placed_r));

                {
                    let (lock, cv) = &*gate;
                    let mut g = lock.lock().unwrap_or_else(|e| e.into_inner());
                    g.stage = 4;
                    cv.notify_all();
                }
                drop(batch);
            });
            draw_thread.join().unwrap();
        });
        crate::descriptor::host::set_test_before_make_hook(None);

        let pending = take_pending();
        assert_eq!(pending.0.len(), 1);
        let (lists, guards, heap_guards) = publish_pending(pending);
        crate::descriptor::make_waiting();
        assert!(host_heap.made(0) && host_heap.keeps(0), "slot 0 repaired after publish");
        assert!(host_heap.made(1) && host_heap.keeps(1), "slot 1 repaired after publish");
        drop((guards, heap_guards));

        let refs: Vec<&HostList> = lists.iter().collect();
        host.execute(&refs);
        // SAFETY: live device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        let order: Vec<usize> = (0..lists.len()).collect();
        crate::list::recycle(
            lists.into_iter().map(crate::list::Detached::ours).collect(),
            &order,
        );
        crate::resource::test_release_resource(obj_tex);
        crate::descriptor::test_release_heap(vh);
        let _ = tex_mem;
    }

    #[test]
    fn deferred_dynamic_table_slot_repairs_at_submission_after_worker_publish() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, D3D12_SHADER_RESOURCE_VIEW_DESC,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_TEX2D_SRV,
        };
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };
        // SAFETY: private 4 KiB placed texture memory.
        let tex_mem =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!tex_mem.is_null());
        // SAFETY: 4x4 RGBA8 = 64 bytes within `tex_mem`.
        unsafe { std::ptr::write_bytes(tex_mem.cast::<u8>(), 0x6C, 64) };

        let vh = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let host_heap = heap.host().expect("host heap");

        let cb_buf = crate::resource::test_uav_buffer(256);
        let (cb_ptr, _) = crate::resource::buffer_bytes(cb_buf).expect("cb buffer bytes");
        // SAFETY: zero-init 256-byte CBV backing.
        unsafe { std::ptr::write_bytes(cb_ptr, 0x11, 256) };
        let obj_tex = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: `obj_tex` backing holds at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(obj_tex), 0x29, 64) };

        let res_words =
            crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        // SAFETY: layout-identical 40-byte SRV description.
        let srv10: [u32; 10] =
            unsafe { std::ptr::from_ref(&srv).cast::<[u32; 10]>().read_unaligned() };
        let mut view_words = [0u32; 16];
        view_words[..10].copy_from_slice(&srv10);
        let addr = tex_mem as u64;
        view_words[10] = addr as u32;
        view_words[11] = (addr >> 32) as u32;

        // Title descriptor table at slots 0..3: CBV at 0, placed SRV at 1, object SRV at 2.
        let h_cbv = heap.handle(0).expect("slot 0");
        let h_placed = heap.handle(1).expect("slot 1");
        let h_obj = heap.handle(2).expect("slot 2");
        let cbv_desc = [cb_ptr as u32, (cb_ptr as u64 >> 32) as u32, 256, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_desc, h_cbv);
        crate::descriptor::create_placed_srv(std::ptr::null(), &res_words, &view_words, h_placed);
        crate::descriptor::create_srv(std::ptr::null(), obj_tex, std::ptr::null(), h_obj);

        let used = [
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 1,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];

        let list_early = host.new_list().expect("early list");
        let list_after = host.new_list().expect("after list");
        let mut state_early = crate::draw::State::default();
        let mut state_after = crate::draw::State::default();
        state_early.set_heaps(&[vh]);
        state_early.set_table(false, 0, h_cbv);
        state_after.set_heaps(&[vh]);
        state_after.set_table(false, 0, h_cbv);

        let gate = Arc::new((Mutex::new(0u8), Condvar::new()));
        let vh_addr = vh as usize;
        let obj_addr = obj_tex as usize;

        let (dyn_early_base, dyn_after_base) = std::thread::scope(|s| {
            let gate_w = gate.clone();
            let worker_thread = s.spawn(move || {
                with_worker_scope(|| {
                    let w_heap = crate::descriptor::heap(vh_addr as This);
                    let w_obj = obj_addr as This;
                    let mut batch = Batch::new(w_heap);
                    let wlist = batch.list().expect("worker list");

                    let (view_p, key_p) = crate::descriptor::view_and_key(h_placed).expect("placed view");
                    let placed_srv =
                        crate::descriptor::host::placed_texture(&view_p).expect("placed_texture");
                    let crate::descriptor::View::Shader(placed_res, _) = placed_srv else {
                        panic!("expected placed View::Shader");
                    };
                    let placed_r = placed_res as This;
                    let ht_p = crate::resource::host_resource(placed_r).expect("placed host");
                    crate::texture::upload(wlist, placed_r, &ht_p);
                    batch.take_worker_made();
                    batch.publish(1, h_placed, key_p, crate::resource::hold(placed_r));

                    let ht_o = crate::resource::host_copy(w_obj).expect("object host");
                    crate::texture::upload(batch.list().expect("worker list"), w_obj, &ht_o.texture);
                    batch.take_worker_made();
                    let (_, key_o) = crate::descriptor::view_and_key(h_obj).expect("obj view");
                    batch.publish(2, h_obj, key_o, crate::resource::hold(w_obj));

                    // Signal main thread that both textures are `ahead_pending` inside open `batch`.
                    let (lock, cv) = &*gate_w;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *st = 1;
                    cv.notify_all();
                    while *st < 2 {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    drop(batch);
                });
            });

            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                while *st < 1 {
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }

            // Record both dynamic tables on the outer thread while `batch` is still open.
            let early_made = state_early.tables(&list_early, &used, &[], false);
            assert_eq!(early_made.len(), 1);
            let e_base = early_made[0].1 / 32;
            let after_made = state_after.tables(&list_after, &used, &[], false);
            assert_eq!(after_made.len(), 1);
            let a_base = after_made[0].1 / 32;
            assert!(!host_heap.keeps(e_base + 1) && !host_heap.keeps(e_base + 2));
            assert!(!host_heap.keeps(a_base + 1) && !host_heap.keeps(a_base + 2));

            // 1. Submit `list_early` BEFORE `batch` flushes: slots must stay null during execute.
            list_early.close();
            host.execute(&[&list_early]);
            assert!(!host_heap.keeps(e_base + 1));
            assert!(!host_heap.keeps(e_base + 2));
            // SAFETY: live device query.
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

            // 2. Wake worker to flush `batch` into `READY`, then execute `list_after`.
            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                *st = 2;
                cv.notify_all();
            }
            worker_thread.join().unwrap();
            (e_base, a_base)
        });

        list_after.close();
        host.execute(&[&list_after]);
        assert!(
            host_heap.keeps(dyn_after_base + 1),
            "placed dynamic SRV slot {} must be repaired at submission",
            dyn_after_base + 1
        );
        assert!(
            host_heap.keeps(dyn_after_base + 2),
            "object dynamic SRV slot {} must be repaired at submission",
            dyn_after_base + 2
        );
        // SAFETY: live device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let _ = dyn_early_base;
        state_early.tables_done();
        state_after.tables_done();
        drop(list_early);
        drop(list_after);
        crate::resource::test_release_resource(cb_buf);
        crate::resource::test_release_resource(obj_tex);
        crate::descriptor::test_release_heap(vh);
    }

    #[test]
    fn deferred_draws_preserve_copy_barriers_race_publication_and_retain_heaps() {
        use victory_shader::{ResourceType, RootType, UsedResource};

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };

        let vh = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap = crate::descriptor::heap(vh);
        let host_heap = heap.host().expect("host heap");

        let tex_a = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_b = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_c = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        for tex in [tex_a, tex_b, tex_c] {
            // SAFETY: each 4x4 RGBA8 filled texture holds at least 64 bytes.
            unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex), 0x4E, 64) };
        }

        let h_a = heap.handle(0).expect("slot 0");
        let h_b = heap.handle(1).expect("slot 1");
        let h_c = heap.handle(2).expect("slot 2");
        crate::descriptor::create_srv(std::ptr::null(), tex_a, std::ptr::null(), h_a);
        crate::descriptor::create_srv(std::ptr::null(), tex_b, std::ptr::null(), h_b);
        crate::descriptor::create_srv(std::ptr::null(), tex_c, std::ptr::null(), h_c);

        let used_srv = [UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];

        let list_copy_first = host.new_list().expect("copy-first list");
        let list_draw_first = host.new_list().expect("draw-first list");
        let list_race = host.new_list().expect("race list");

        let mut state_a = crate::draw::State::default();
        let mut state_b = crate::draw::State::default();
        let mut state_c = crate::draw::State::default();
        state_a.set_heaps(&[vh]);
        state_a.set_table(false, 0, h_a);
        state_b.set_heaps(&[vh]);
        state_b.set_table(false, 0, h_b);
        state_c.set_heaps(&[vh]);
        state_c.set_table(false, 0, h_c);

        // Prepare `tex_a`, `tex_b`, and `tex_c` on the worker while keeping the
        // batch open so all three are `ahead_pending` during (a).
        let gate = Arc::new((Mutex::new(0u8), Condvar::new()));
        let vh_addr = vh as usize;
        let tex_addrs = [tex_a as usize, tex_b as usize, tex_c as usize];
        let handles = [h_a, h_b, h_c];

        std::thread::scope(|s| {
            let gate_w = gate.clone();
            let worker = s.spawn(move || {
                with_worker_scope(|| {
                    let w_heap = crate::descriptor::heap(vh_addr as This);
                    let mut batch = Batch::new(w_heap);
                    for (slot, (&addr, &handle)) in tex_addrs.iter().zip(handles.iter()).enumerate() {
                        let tex = addr as This;
                        let ht = crate::resource::host_copy(tex).expect("host copy");
                        crate::texture::upload(batch.list().expect("worker list"), tex, &ht.texture);
                        batch.take_worker_made();
                        let (_, key) = crate::descriptor::view_and_key(handle).expect("view");
                        batch.publish(slot as u32, handle, key, crate::resource::hold(tex));
                    }
                    let (lock, cv) = &*gate_w;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    *st = 1;
                    cv.notify_all();
                    while *st < 2 {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    drop(batch);
                });
            });

            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                while *st < 1 {
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }

            // (a) Copy-then-deferred-draw and deferred-draw-then-copy preserve intra-list states.
            crate::list::ensure_state(&list_copy_first, tex_a, 0x800);
            assert_eq!(list_copy_first.state_pair(tex_a), Some((0x800, 0x800)));
            state_a.tables(&list_copy_first, &used_srv, &[], false);
            assert_eq!(
                list_copy_first.state_pair(tex_a),
                Some((0x800, 0xC0)),
                "copy-then-deferred-draw must transition last state to SHADER_RESOURCE"
            );
            list_copy_first.close();

            state_b.tables(&list_draw_first, &used_srv, &[], false);
            assert_eq!(
                list_draw_first.state_pair(tex_b),
                Some((0xC0, 0xC0)),
                "deferred draw must record initial SHADER_RESOURCE state"
            );
            crate::list::ensure_state(&list_draw_first, tex_b, 0x800);
            assert_eq!(
                list_draw_first.state_pair(tex_b),
                Some((0xC0, 0x800)),
                "deferred-draw-then-copy must advance last state to COPY_SOURCE"
            );
            list_draw_first.close();

            // Wake worker so READY holds the closed upload batch without publishing yet.
            {
                let (lock, cv) = &*gate;
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                *st = 2;
                cv.notify_all();
            }
            worker.join().unwrap();
        });

        // (c-1) While `tex_a` has `RepairHold` pinned onto `list_copy_first`, `let_go_idle`
        // cannot evict its host copy. (Release extra descriptor slot ref isn't held yet since
        // shared slot 0 stays null while deferred; `RepairHold` alone must block eviction once published.)
        // First capture published upload lists during (b) race hook!
        struct SyncPublished(
            Option<(Vec<HostList>, Vec<crate::resource::Held>, Vec<HeldHeap>)>,
        );
        // SAFETY: `Ready` guarantees D3D12 command lists inside pending uploads are
        // free-threaded and unreferenced elsewhere while staged for this test hook.
        unsafe impl Send for SyncPublished {}

        let published_during_race = Arc::new(Mutex::new(SyncPublished(None)));
        let published_ref = published_during_race.clone();
        crate::descriptor::host::set_test_after_mirror_for_draw_hook(Some(Arc::new(
            move |index| {
                if index == 2 {
                    let pending = take_pending();
                    let (lists, guards, heap_guards) = publish_pending(pending);
                    crate::descriptor::make_waiting();
                    published_ref.lock().unwrap_or_else(|e| e.into_inner()).0 =
                        Some((lists, guards, heap_guards));
                }
            },
        )));

        // (b) Trigger `State::table_entry` for shared slot 2 (`tex_c`): hook publishes READY and runs
        // `make_waiting()` mid-call right after `mirror_for_draw` drops `made`.
        state_c.tables(&list_race, &used_srv, &[], false);
        crate::descriptor::host::set_test_after_mirror_for_draw_hook(None);

        assert!(
            host_heap.made(2) && host_heap.keeps(2),
            "shared slot 2 must be populated by concurrent make_waiting during race"
        );
        assert_eq!(
            list_race.state_pair(tex_c),
            Some((0xC0, 0xC0)),
            "State::table_entry must still record SHADER_RESOURCE via deferred_tex when published mid-call"
        );
        list_race.close();

        let (lists, guards, heap_guards) = published_during_race
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .take()
            .expect("race hook must capture published READY");
        assert!(!lists.is_empty());

        let mut all_refs: Vec<&HostList> = lists.iter().collect();
        all_refs.push(&list_copy_first);
        all_refs.push(&list_draw_first);
        all_refs.push(&list_race);
        host.execute(&all_refs);
        // SAFETY: live device query after prelude + copy + deferred draw barriers on RTX 5070.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // Clear shared descriptor slots so `host_heap` no longer holds extra `Arc<HostTexture>`
        // references, allowing isolated testing of `hold_for_repair` blocking `test_let_go_idle`.
        let vh_ret = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_ret = crate::descriptor::heap(vh_ret);
        let ret_hold = hold_heap(heap_ret);
        crate::descriptor::test_release_heap(vh_ret);
        // Title COM ref released while `HeldHeap` remains alive: `release_dynamic` and `sync_heaps`
        // must still operate safely, then stop touching it once `ret_hold` drops.
        crate::descriptor::release_dynamic(vh_ret as usize, 0, 1);
        crate::descriptor::sync_heaps();
        drop(ret_hold);
        crate::descriptor::release_dynamic(vh_ret as usize, 0, 1);
        crate::descriptor::sync_heaps();
        crate::descriptor::make_waiting();

        let tex_rep = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture holds at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_rep), 0x3A, 64) };
        let _ = crate::resource::host_resource(tex_rep).expect("host resource");
        assert!(crate::resource::test_has_host_copy(tex_rep));

        let rep_guard = crate::resource::hold_for_repair(tex_rep).expect("repair hold");
        crate::resource::test_let_go_idle(tex_rep);
        assert!(
            crate::resource::test_has_host_copy(tex_rep),
            "hold_for_repair must block let_go_idle eviction while repair guard is held"
        );
        drop(rep_guard);
        crate::resource::test_let_go_idle(tex_rep);
        assert!(
            !crate::resource::test_has_host_copy(tex_rep),
            "dropping repair guard must allow test_let_go_idle eviction"
        );
        crate::resource::test_release_resource(tex_rep);

        state_a.tables_done();
        state_b.tables_done();
        state_c.tables_done();
        drop((guards, heap_guards));
        drop((list_copy_first, list_draw_first, list_race));
        let order: Vec<usize> = (0..lists.len()).collect();
        crate::list::recycle(
            lists.into_iter().map(crate::list::Detached::ours).collect(),
            &order,
        );
        for tex in [tex_a, tex_b, tex_c] {
            crate::resource::test_release_resource(tex);
        }
        crate::descriptor::test_release_heap(vh);
    }

    #[cfg(windows)]
    #[test]
    fn worker_open_upload_yields_to_title_gpu_write_and_retains_repairs_and_heaps() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        use windows::Win32::Graphics::Direct3D12::*;

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };

        // Drain any leftover pending work from prior tests so assertions remain isolated.
        drain_pending_for_test(host);

        // (a) Open worker upload batch holds both `tex_overwritten` (0x11) and
        // `tex_survivor` (0x77). While that batch list is still open, a title
        // GPU copy writes 0xCC into `tex_overwritten` and executes. When the
        // worker batch later flushes and the next submission runs, the
        // superseded list must yield so `tex_overwritten` keeps 0xCC while
        // `tex_survivor` still receives its 0x77 worker upload.
        let vh_a = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_a = crate::descriptor::heap(vh_a);

        let tex_src =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_overwritten =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_survivor =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: each 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe {
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_src), 0xCC, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_overwritten), 0x11, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_survivor), 0x77, 64);
        }

        let ht_src = crate::resource::host_copy(tex_src).expect("src host copy");
        let list_src = host.new_list().expect("src upload list");
        crate::texture::upload(&list_src, tex_src, &ht_src.texture);
        crate::list::ensure_state(&list_src, tex_src, 0xC0);
        list_src.refresh_textures_ahead();
        list_src.close();
        host.execute(&[&list_src]);

        let ht_over = crate::resource::host_copy(tex_overwritten).expect("overwritten host copy");
        let ht_surv = crate::resource::host_copy(tex_survivor).expect("survivor host copy");
        let open_batch = with_worker_scope(|| {
            let mut batch = Batch::new(heap_a);
            let list = batch.list().expect("worker upload list");
            crate::texture::upload(list, tex_overwritten, &ht_over.texture);
            crate::texture::upload(list, tex_survivor, &ht_surv.texture);
            crate::list::ensure_state(list, tex_overwritten, 0xC0);
            crate::list::ensure_state(list, tex_survivor, 0xC0);
            batch.take_worker_made();
            batch
        });

        // Title GPU copy runs while `open_batch` is still open (unflushed).
        let list_gpu = host.new_list().expect("title gpu write list");
        assert!(
            crate::list::record_copy_resource(&list_gpu, tex_overwritten, tex_src),
            "title GPU copy_resource into tex_overwritten must succeed"
        );
        crate::list::ensure_state(&list_gpu, tex_overwritten, 0xC0);
        list_gpu.close();
        host.execute(&[&list_gpu]);

        // Now worker closes/flushes its open list into READY, and the next submission runs.
        drop(open_batch);
        let list_next = host.new_list().expect("subsequent submission list");
        list_next.close();
        host.execute(&[&list_next]);
        // SAFETY: live device query after superseded worker flush + survivor execution.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let assert_tex_bytes = |tex: This, expected: u8, label: &str| {
            let readback_heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let readback_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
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
            let mut readback: Option<ID3D12Resource> = None;
            // SAFETY: creating a plain 1 KiB readback buffer on the live host device.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &readback_heap,
                        D3D12_HEAP_FLAG_NONE,
                        &readback_desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut readback,
                    )
                    .expect("create readback buffer");
            }
            let readback = readback.expect("readback buffer");
            let host_img = crate::resource::host_resource(tex).expect("host image");
            let (_, before) = crate::resource::host_transition(tex, 0x800).expect("transition");
            let back = host.new_list().expect("readback list");
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::ManuallyDrop::new(Some(host_img.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            // SAFETY: open command list, live resources, valid 4x4 RGBA8 layout.
            unsafe {
                back.list.ResourceBarrier(&[crate::host::transition(
                    host_img,
                    D3D12_RESOURCE_STATES(before as i32),
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                back.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            back.close();
            host.execute(&[&back]);
            // SAFETY: host.execute waited for GPU completion.
            assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
            let mut mapped = std::ptr::null_mut();
            // SAFETY: 1024-byte readback buffer mapped after fence wait.
            let bytes = unsafe {
                readback
                    .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped))
                    .expect("map readback");
                std::slice::from_raw_parts(mapped.cast::<u8>(), 1024)
            };
            for row in 0..4 {
                let at = row * 256;
                assert!(
                    bytes[at..at + 16].iter().all(|&b| b == expected),
                    "{label} row {row} expected {expected:#x}, got {:02x?}",
                    &bytes[at..at + 16]
                );
            }
            // SAFETY: mapped with empty write range; unmap readback before drop.
            unsafe { readback.Unmap(0, None) };
            std::mem::forget(dst.pResource);
            std::mem::forget(src.pResource);
        };

        assert_tex_bytes(tex_overwritten, 0xCC, "tex_overwritten must retain GPU copy 0xCC");
        assert_tex_bytes(tex_survivor, 0x77, "tex_survivor must receive worker upload 0x77");

        for tex in [tex_src, tex_overwritten, tex_survivor] {
            crate::resource::test_release_resource(tex);
        }
        crate::descriptor::test_release_heap(vh_a);

        // (b) `mirror_for_draw` + `TEST_AFTER_MIRROR_FOR_DRAW_HOOK` mid-call publication +
        // `test_release_resource(tex_dying)`: `RepairHold` returned by `mirror_for_draw`
        // keeps `tex_dying` alive into `readable_deferred` and until list reset.
        let vh_b = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_b = crate::descriptor::heap(vh_b);
        let h_dying = heap_b.handle(0).expect("slot 0");
        let _ = heap_b.host().expect("host heap b");
        let tex_dying =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_dying), 0x55, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex_dying, std::ptr::null(), h_dying);

        with_worker_scope(|| {
            let mut batch = Batch::new(heap_b);
            let list = batch.list().expect("worker list b");
            let ht = crate::resource::host_copy(tex_dying).expect("host copy dying");
            crate::texture::upload(list, tex_dying, &ht.texture);
            batch.take_worker_made();
            let (_, key_dying) = crate::descriptor::view_and_key(h_dying).expect("view dying");
            batch.publish(0, h_dying, key_dying, crate::resource::hold(tex_dying));
        });

        let tex_dying_addr = tex_dying as usize;
        let race_ran = Arc::new(AtomicBool::new(false));
        let race_ran_hook = Arc::clone(&race_ran);
        crate::descriptor::host::set_test_after_mirror_for_draw_hook(Some(Arc::new(move |slot| {
            if slot == 0 && !race_ran_hook.swap(true, std::sync::atomic::Ordering::AcqRel) {
                let pending = take_pending();
                let (lists, guards, heap_guards) = publish_pending(pending);
                if let Some(h) = crate::host::host() {
                    let refs: Vec<&HostList> = lists.iter().collect();
                    h.execute(&refs);
                }
                let order: Vec<usize> = (0..lists.len()).collect();
                crate::list::recycle(
                    lists.into_iter().map(crate::list::Detached::ours).collect(),
                    &order,
                );
                drop((guards, heap_guards));
                crate::resource::test_release_resource(tex_dying_addr as This);
            }
        })));

        let used_srv = [UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let list_b = host.new_list().expect("draw list b");
        let mut state_b = crate::draw::State::default();
        state_b.set_heaps(&[vh_b]);
        state_b.set_table(false, 0, h_dying);
        state_b.tables(&list_b, &used_srv, &[], false);
        crate::descriptor::host::set_test_after_mirror_for_draw_hook(None);

        assert!(race_ran.load(std::sync::atomic::Ordering::Acquire), "mirror hook must run");
        assert!(
            crate::resource::hold(tex_dying).is_some(),
            "RepairHold deferred onto list_b must keep tex_dying alive across mid-call release"
        );
        list_b.close();
        host.execute(&[&list_b]);
        // SAFETY: live device query after deferred repair execution.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        state_b.tables_done();
        drop(list_b);
        assert!(
            crate::resource::hold(tex_dying).is_none(),
            "tex_dying must release cleanly once list_b carrying RepairHold is dropped"
        );
        crate::descriptor::test_release_heap(vh_b);

        // (c1) Sole `HeldHeap` retention across `publish_pending` until guards drop.
        let vh_c1 = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_c1 = crate::descriptor::heap(vh_c1);
        let _ = heap_c1.host().expect("host heap c1");
        let h_c1 = heap_c1.handle(0).expect("slot c1");
        let tex_c1 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_c1), 0x22, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex_c1, std::ptr::null(), h_c1);
        with_worker_scope(|| {
            let mut batch = Batch::new(heap_c1);
            let list = batch.list().expect("worker list c1");
            let ht = crate::resource::host_copy(tex_c1).expect("host copy c1");
            crate::texture::upload(list, tex_c1, &ht.texture);
            batch.take_worker_made();
            let (_, key_c1) = crate::descriptor::view_and_key(h_c1).expect("view c1");
            batch.publish(0, h_c1, key_c1, crate::resource::hold(tex_c1));
        });
        crate::descriptor::test_release_heap(vh_c1);
        assert!(
            HeldHeap::from_alive(vh_c1).is_some(),
            "Ready._heap must hold sole COM ref after title releases vh_c1"
        );
        let (lists_c1, guards_c1, heap_guards_c1) = publish_pending(take_pending());
        assert!(!heap_guards_c1.is_empty());
        assert!(
            HeldHeap::from_alive(vh_c1).is_some(),
            "publish_pending heap_guards must keep sole HeldHeap alive before submission settles"
        );
        let refs_c1: Vec<&HostList> = lists_c1.iter().collect();
        host.execute(&refs_c1);
        let order_c1: Vec<usize> = (0..lists_c1.len()).collect();
        crate::list::recycle(
            lists_c1.into_iter().map(crate::list::Detached::ours).collect(),
            &order_c1,
        );
        drop((guards_c1, heap_guards_c1));
        assert!(
            HeldHeap::from_alive(vh_c1).is_none(),
            "sole HeldHeap must drop once submission guards are released"
        );
        crate::resource::test_release_resource(tex_c1);

        // (c2) End-to-end `execute_late` -> `Sent::ahead_lease` -> `Flight::ahead_lease` -> `land()`.
        let vh_c2 = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_c2 = crate::descriptor::heap(vh_c2);
        let _ = heap_c2.host().expect("host heap c2");
        let h_c2 = heap_c2.handle(0).expect("slot c2");
        let tex_c2 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_c2), 0x44, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex_c2, std::ptr::null(), h_c2);
        with_worker_scope(|| {
            let mut batch = Batch::new(heap_c2);
            let list = batch.list().expect("worker list c2");
            let ht = crate::resource::host_copy(tex_c2).expect("host copy c2");
            crate::texture::upload(list, tex_c2, &ht.texture);
            batch.take_worker_made();
            let (_, key_c2) = crate::descriptor::view_and_key(h_c2).expect("view c2");
            batch.publish(0, h_c2, key_c2, crate::resource::hold(tex_c2));
        });
        crate::descriptor::test_release_heap(vh_c2);
        assert!(
            HeldHeap::from_alive(vh_c2).is_some(),
            "Ready._heap must hold sole COM ref before execute_late"
        );
        let list_c2 = host.new_list().expect("late list c2");
        list_c2.close();
        host.execute_late(vec![crate::list::Detached::ours(list_c2)], vec![0]);
        host.execute(&[]);
        // SAFETY: live device query after settling execute_late flight and landing ahead_lease.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert!(
            HeldHeap::from_alive(vh_c2).is_none(),
            "Flight::ahead_lease must drop once flight settles and land() recycles it"
        );
        crate::resource::test_release_resource(tex_c2);
    }

    #[cfg(windows)]
    #[test]
    fn partial_gpu_write_mid_publish_and_alias_source_release_stay_sound() {
        use victory_shader::{ResourceType, RootType, UsedResource};
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };

        drain_pending_for_test(host);

        // (a) Partial CopyTextureRegion while an initial worker upload batch is open:
        // the first partial GPU write must upload untouched title texels first so
        // unaffected texels retain 0x55 while (0..2,0..2) becomes 0xCC and (3,3) becomes
        // 0x99, and the open worker batch must yield without overwriting GPU writes while
        // still delivering unaffected survivor `tex_surv` (0x77).
        let vh_a = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_a = crate::descriptor::heap(vh_a);
        let tex_src_c =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_src_9 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_dst =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_surv =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: each 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe {
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_src_c), 0xCC, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_src_9), 0x99, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_dst), 0x55, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_surv), 0x77, 64);
        }

        for src_tex in [tex_src_c, tex_src_9] {
            let ht = crate::resource::host_copy(src_tex).expect("src host copy");
            let list = host.new_list().expect("src upload list");
            crate::texture::upload(&list, src_tex, &ht.texture);
            crate::list::ensure_state(&list, src_tex, 0xC0);
            list.refresh_textures_ahead();
            list.close();
            host.execute(&[&list]);
        }

        let ht_dst = crate::resource::host_copy(tex_dst).expect("dst host copy");
        let ht_surv = crate::resource::host_copy(tex_surv).expect("surv host copy");
        let open_batch = with_worker_scope(|| {
            let mut batch = Batch::new(heap_a);
            let list = batch.list().expect("worker upload list");
            crate::texture::upload(list, tex_dst, &ht_dst.texture);
            crate::texture::upload(list, tex_surv, &ht_surv.texture);
            crate::list::ensure_state(list, tex_dst, 0xC0);
            crate::list::ensure_state(list, tex_surv, 0xC0);
            batch.take_worker_made();
            batch
        });

        let box_2x2: [u32; 6] = [0, 0, 0, 2, 2, 1];
        let list_p1 = host.new_list().expect("partial copy 1");
        crate::list::record_copy_texture_region(
            &list_p1,
            crate::list::CopyLocation::subresource(tex_dst, 0),
            0,
            0,
            0,
            crate::list::CopyLocation::subresource(tex_src_c, 0),
            &box_2x2,
        );
        crate::list::ensure_state(&list_p1, tex_dst, 0xC0);
        list_p1.close();
        host.execute(&[&list_p1]);

        let box_1x1: [u32; 6] = [0, 0, 0, 1, 1, 1];
        let list_p2 = host.new_list().expect("partial copy 2");
        crate::list::record_copy_texture_region(
            &list_p2,
            crate::list::CopyLocation::subresource(tex_dst, 0),
            3,
            3,
            0,
            crate::list::CopyLocation::subresource(tex_src_9, 0),
            &box_1x1,
        );
        crate::list::ensure_state(&list_p2, tex_dst, 0xC0);
        list_p2.close();
        host.execute(&[&list_p2]);

        drop(open_batch);
        let list_p3 = host.new_list().expect("flush pending");
        list_p3.close();
        host.execute(&[&list_p3]);
        // SAFETY: live device query after partial writes + superseded flush.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        let dst_bytes = read_tex_pixels_4x4(host, tex_dst);
        for y in 0..4usize {
            for x in 0..4usize {
                let at = y * 256 + x * 4;
                let expect = if x < 2 && y < 2 {
                    0xCC
                } else if x == 3 && y == 3 {
                    0x99
                } else {
                    0x55
                };
                assert_eq!(
                    &dst_bytes[at..at + 4],
                    &[expect; 4],
                    "tex_dst pixel ({x},{y}) expected {expect:#x}"
                );
            }
        }
        let surv_bytes = read_tex_pixels_4x4(host, tex_surv);
        for y in 0..4usize {
            let at = y * 256;
            assert!(
                surv_bytes[at..at + 16].iter().all(|&b| b == 0x77),
                "tex_surv row {y} must receive 0x77"
            );
        }

        for tex in [tex_src_c, tex_src_9, tex_dst, tex_surv] {
            crate::resource::test_release_resource(tex);
        }
        crate::descriptor::test_release_heap(vh_a);

        // (b1) Mid-publication race inside `hold_ahead_pending_for_repair` for a dynamic table
        // slot: falling through `ahead_pending` clearance must materialize the real SRV instead
        // of caching a null descriptor.
        let vh_b1 = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap_b1 = crate::descriptor::heap(vh_b1);
        let host_b1 = heap_b1.host().expect("host heap b1");
        let cb_buf = crate::resource::test_uav_buffer(256);
        let cb_ptr = crate::resource::test_texture_data(cb_buf) as u64;
        let h_cbv = heap_b1.handle(0).expect("cbv slot");
        let h_srv = heap_b1.handle(1).expect("srv slot");
        let cbv_desc = [cb_ptr as u32, (cb_ptr >> 32) as u32, 256, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_desc, h_cbv);
        let tex_b1 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_b1), 0x66, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex_b1, std::ptr::null(), h_srv);

        with_worker_scope(|| {
            let mut batch = Batch::new(heap_b1);
            let list = batch.list().expect("worker list b1");
            let ht = crate::resource::host_copy(tex_b1).expect("worker host copy b1");
            crate::texture::upload(list, tex_b1, &ht.texture);
            batch.take_worker_made();
            let (_, key) = crate::descriptor::view_and_key(h_srv).expect("view b1");
            batch.publish(1, h_srv, key, crate::resource::hold(tex_b1));
        });

        let race_b1_ran = Arc::new(AtomicBool::new(false));
        let race_b1_cb = Arc::clone(&race_b1_ran);
        let tex_b1_addr = tex_b1 as usize;
        crate::resource::set_test_on_hold_ahead_pending_hook(Some(Arc::new(move |addr| {
            if addr == tex_b1_addr && !race_b1_cb.swap(true, std::sync::atomic::Ordering::AcqRel) {
                let pending = take_pending();
                let (lists, guards, heap_guards) = publish_pending(pending);
                if let Some(h) = crate::host::host() {
                    let refs: Vec<&HostList> = lists.iter().collect();
                    h.execute(&refs);
                }
                let order: Vec<usize> = (0..lists.len()).collect();
                crate::list::recycle(
                    lists.into_iter().map(crate::list::Detached::ours).collect(),
                    &order,
                );
                drop((guards, heap_guards));
            }
        })));

        let used_dyn = [
            UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let list_b1 = host.new_list().expect("draw list b1");
        let mut state_b1 = crate::draw::State::default();
        state_b1.set_heaps(&[vh_b1]);
        state_b1.set_table(false, 0, h_cbv);
        let made_b1 = state_b1.tables(&list_b1, &used_dyn, &[], false);
        crate::resource::set_test_on_hold_ahead_pending_hook(None);

        assert!(race_b1_ran.load(std::sync::atomic::Ordering::Acquire), "b1 hook must run");
        assert_eq!(made_b1.len(), 1);
        assert_ne!(made_b1[0].1, u32::MAX, "dynamic table must not fail/drop");
        let dyn_first = made_b1[0].1 / 32;
        assert!(
            host_b1.test_has_kept(dyn_first + 1),
            "dynamic SRV slot must materialize real view when publication races hold acquisition"
        );
        list_b1.close();
        host.execute(&[&list_b1]);
        state_b1.tables_done();
        drop(list_b1);
        crate::resource::test_release_resource(tex_b1);
        crate::resource::test_release_resource(cb_buf);
        crate::descriptor::test_release_heap(vh_b1);

        // (b2) Mid-publication race inside `hold_ahead_pending_for_repair` for a mirrored title
        // slot: falling through must materialize the real view before marking `made[0]`.
        let vh_b2 = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_b2 = crate::descriptor::heap(vh_b2);
        let host_b2 = heap_b2.host().expect("host heap b2");
        let h_mir = heap_b2.handle(0).expect("mir slot");
        let tex_b2 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_b2), 0x88, 64) };
        crate::descriptor::create_srv(std::ptr::null(), tex_b2, std::ptr::null(), h_mir);

        with_worker_scope(|| {
            let mut batch = Batch::new(heap_b2);
            let list = batch.list().expect("worker list b2");
            let ht = crate::resource::host_copy(tex_b2).expect("worker host copy b2");
            crate::texture::upload(list, tex_b2, &ht.texture);
            batch.take_worker_made();
            let (_, key) = crate::descriptor::view_and_key(h_mir).expect("view b2");
            batch.publish(0, h_mir, key, crate::resource::hold(tex_b2));
        });

        let race_b2_ran = Arc::new(AtomicBool::new(false));
        let race_b2_cb = Arc::clone(&race_b2_ran);
        let race_b2_worker: Arc<std::sync::Mutex<Option<std::thread::JoinHandle<()>>>> =
            Arc::new(std::sync::Mutex::new(None));
        let race_b2_worker_cb = Arc::clone(&race_b2_worker);
        let tex_b2_addr = tex_b2 as usize;
        crate::resource::set_test_on_hold_ahead_pending_hook(Some(Arc::new(move |addr| {
            if addr == tex_b2_addr && !race_b2_cb.swap(true, std::sync::atomic::Ordering::AcqRel) {
                // `mirror_for_draw` holds `host_b2.made`, which `host_b2.publish` inside
                // `publish_pending` also locks; publish on a concurrent thread so it clears
                // `ahead_pending` mid-check and completes `host.publish` once `made` drops.
                let jh = std::thread::spawn(|| {
                    let pending = take_pending();
                    let (lists, guards, heap_guards) = publish_pending(pending);
                    if let Some(h) = crate::host::host() {
                        let refs: Vec<&HostList> = lists.iter().collect();
                        h.execute(&refs);
                    }
                    let order: Vec<usize> = (0..lists.len()).collect();
                    crate::list::recycle(
                        lists.into_iter().map(crate::list::Detached::ours).collect(),
                        &order,
                    );
                    drop((guards, heap_guards));
                });
                *race_b2_worker_cb.lock().unwrap_or_else(|e| e.into_inner()) = Some(jh);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while crate::resource::is_ahead_pending(addr as This) {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out waiting for publish_pending to clear ahead_pending"
                    );
                    std::thread::yield_now();
                }
            }
        })));

        let mirrored = host_b2.mirror_for_draw(0, h_mir);
        crate::resource::set_test_on_hold_ahead_pending_hook(None);
        if let Some(jh) = race_b2_worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            jh.join().expect("race_b2 worker join");
        }
        assert!(race_b2_ran.load(std::sync::atomic::Ordering::Acquire), "b2 hook must run");
        assert!(
            matches!(mirrored, Some((_, None))),
            "mirrored slot must materialize rather than stay deferred after publication"
        );
        assert!(host_b2.made(0), "mirrored slot must be marked made");
        assert!(
            host_b2.test_has_kept(0),
            "mirrored title slot must keep a real SRV rather than null when publication wins"
        );
        crate::resource::test_release_resource(tex_b2);
        crate::descriptor::test_release_heap(vh_b2);

        // (c) `alias_of` returns retained `Held` source across title release, and `texture::alias`
        // keeps host D3D12 COM objects alive across GPU execution.
        let tex_uav_src =
            crate::resource::test_uav_texture(4, 4, DXGI_FORMAT_R32_UINT.0 as u32);
        assert!(
            crate::resource::host_resource(tex_uav_src).is_some(),
            "source UAV host texture must exist"
        );
        let src_addr = crate::resource::test_texture_data(tex_uav_src) as u64;
        let placed_words =
            crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_alias =
            crate::resource::texture_at(src_addr, &placed_words).expect("placed alias texture");
        assert!(
            crate::resource::host_resource(tex_alias).is_some(),
            "placed alias host texture must exist"
        );
        let held_src =
            crate::resource::alias_of(tex_alias).expect("alias_of must retain live source");
        crate::resource::test_release_resource(tex_uav_src);
        let list_alias = host.new_list().expect("alias list");
        assert!(crate::texture::alias(&list_alias, tex_alias, &held_src));
        drop(held_src);
        assert!(
            crate::resource::hold(tex_uav_src).is_none(),
            "source title Resource must drop once sole Held token is released"
        );
        list_alias.close();
        host.execute(&[&list_alias]);
        // SAFETY: live device query after alias copy with kept D3D12 resources.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        drop(list_alias);
        assert!(crate::resource::alias_of(tex_alias).is_none());
    }

    #[cfg(windows)]
    fn drain_pending_for_test(host: &crate::host::Host) {
        let leftover = take_pending();
        if !leftover.is_empty() {
            let (lists, guards, heap_guards) = publish_pending(leftover);
            let refs: Vec<&HostList> = lists.iter().collect();
            host.execute(&refs);
            let order: Vec<usize> = (0..lists.len()).collect();
            crate::list::recycle(
                lists.into_iter().map(crate::list::Detached::ours).collect(),
                &order,
            );
            drop((guards, heap_guards));
        }
    }

    #[cfg(windows)]
    fn read_tex_pixels_4x4(host: &crate::host::Host, tex: This) -> Vec<u8> {
        use windows::Win32::Graphics::Direct3D12::*;
        let readback_heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let readback_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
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
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: creating plain 1 KiB readback buffer on live device.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &readback_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &readback_desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut readback,
                )
                .expect("create readback");
        }
        let readback = readback.expect("readback buffer");
        let host_img = crate::resource::host_resource(tex).expect("host image");
        let (_, before) = crate::resource::host_transition(tex, 0x800).expect("transition");
        let back = host.new_list().expect("readback list");
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 4,
                        Height: 4,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(host_img.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: open command list, live resources.
        unsafe {
            back.list.ResourceBarrier(&[crate::host::transition(
                host_img,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            back.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        }
        back.close();
        host.execute(&[&back]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: 1024-byte readback buffer mapped after fence wait.
        let out = unsafe {
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 1024 }), Some(&mut mapped))
                .expect("map readback");
            std::slice::from_raw_parts(mapped.cast::<u8>(), 1024).to_vec()
        };
        // SAFETY: unmap readback buffer before drop.
        unsafe { readback.Unmap(0, None) };
        std::mem::forget(dst.pResource);
        std::mem::forget(src.pResource);
        out
    }

    #[cfg(windows)]
    #[test]
    fn r7_stale_views_submission_order_partial_writes_and_alias_survivor() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM,
        };

        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = crate::host::test_host() else {
            return;
        };
        drain_pending_for_test(host);

        // (a) Stale resource release immediately after cloning `View`s must never dereference freed pointers
        // inside `make_at` -> `null_for` -> `buffer_bytes`, `is_texture_view`, `buffer_range`, `clamped_buffer_range`,
        // `title_fills`, `copy_state`, `texture_memory`, `buffer_bytes`, or `ambient`.
        let vh_a = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap_a = crate::descriptor::heap(vh_a);
        let host_a = heap_a.host().expect("host heap a");
        let tex_a =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let buf_a = crate::resource::test_uav_buffer(256);
        let buf_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 64,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let buf_uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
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
        // SAFETY: 40-byte D3D12 view descriptions laid out identically to `[u32; 10]`.
        let buf_srv_words: [u32; 10] =
            unsafe { std::ptr::from_ref(&buf_srv_desc).cast::<[u32; 10]>().read_unaligned() };
        // SAFETY: 40-byte D3D12 UAV description laid out identically to `[u32; 10]`.
        let buf_uav_words: [u32; 10] =
            unsafe { std::ptr::from_ref(&buf_uav_desc).cast::<[u32; 10]>().read_unaligned() };
        let h_tex_srv = heap_a.handle(0).expect("tex srv slot");
        let h_tex_uav = heap_a.handle(1).expect("tex uav slot");
        let h_buf_srv = heap_a.handle(2).expect("buf srv slot");
        let h_buf_uav = heap_a.handle(3).expect("buf uav slot");
        crate::descriptor::create_srv(std::ptr::null(), tex_a, std::ptr::null(), h_tex_srv);
        crate::descriptor::create_uav(std::ptr::null(), tex_a, std::ptr::null(), std::ptr::null(), h_tex_uav);
        crate::descriptor::create_srv(std::ptr::null(), buf_a, &buf_srv_words, h_buf_srv);
        crate::descriptor::create_uav(std::ptr::null(), buf_a, std::ptr::null(), &buf_uav_words, h_buf_uav);
        let v_tex_srv = crate::descriptor::view(h_tex_srv).expect("cloned tex srv");
        let v_tex_uav = crate::descriptor::view(h_tex_uav).expect("cloned tex uav");
        let v_buf_srv = crate::descriptor::view(h_buf_srv).expect("cloned buf srv");
        let v_buf_uav = crate::descriptor::view(h_buf_uav).expect("cloned buf uav");
        crate::resource::test_release_resource(tex_a);
        crate::resource::test_release_resource(buf_a);

        assert!(host_a.make_at(4, &v_tex_srv).is_none());
        assert!(host_a.make_at(5, &v_tex_uav).is_none());
        assert!(host_a.make_at(6, &v_buf_srv).is_none());
        assert!(host_a.make_at(7, &v_buf_uav).is_none());
        assert!(!crate::descriptor::host::is_texture_view(&v_tex_srv));
        assert!(crate::descriptor::host::buffer_range(&v_buf_srv).is_none());
        assert!(crate::descriptor::host::clamped_buffer_range(&v_buf_uav).is_none());
        assert!(!crate::resource::title_fills(tex_a));
        assert!(crate::resource::copy_state(tex_a).is_none());
        assert!(crate::resource::texture_memory(tex_a).is_none());
        assert!(crate::resource::buffer_bytes(buf_a).is_none());
        let list_amb = host.new_list().expect("ambient stale check list");
        assert!(!crate::ambient::raise(&list_amb, tex_a, Some(tex_a)));
        assert!(!crate::ambient::hold(&list_amb, tex_a));
        drop(list_amb);
        crate::descriptor::test_release_heap(vh_a);

        // (b) Out-of-order recording vs submission (and discarded first list) for partial GPU writes:
        // initialization upload and `HOST_WRITTEN` transitions must follow submission order.
        let tex_src_c =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_src_9 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled textures back at least 64 bytes.
        unsafe {
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_src_c), 0xCC, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_src_9), 0x99, 64);
        }
        for src in [tex_src_c, tex_src_9] {
            let ht = crate::resource::host_copy(src).expect("src host copy");
            let l = host.new_list().expect("src upload list");
            crate::texture::upload(&l, src, &ht.texture);
            crate::list::ensure_state(&l, src, 0xC0);
            l.refresh_textures_ahead();
            l.close();
            host.execute(&[&l]);
        }

        // (b1) Record A then B on `tex_b1`, submit B only and reset/discard A.
        let tex_b1 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_b1), 0x55, 64) };
        let box_2x2: [u32; 6] = [0, 0, 0, 2, 2, 1];
        let box_1x1: [u32; 6] = [0, 0, 0, 1, 1, 1];

        let list_a1 = host.new_list().expect("b1 list a");
        crate::list::record_copy_texture_region(
            &list_a1,
            crate::list::CopyLocation::subresource(tex_b1, 0),
            0,
            0,
            0,
            crate::list::CopyLocation::subresource(tex_src_c, 0),
            &box_2x2,
        );
        crate::list::ensure_state(&list_a1, tex_b1, 0xC0);
        list_a1.close();

        let list_b1 = host.new_list().expect("b1 list b");
        crate::list::record_copy_texture_region(
            &list_b1,
            crate::list::CopyLocation::subresource(tex_b1, 0),
            3,
            3,
            0,
            crate::list::CopyLocation::subresource(tex_src_9, 0),
            &box_1x1,
        );
        crate::list::ensure_state(&list_b1, tex_b1, 0xC0);
        list_b1.close();

        assert!(
            !crate::texture::host_wrote(tex_b1 as usize),
            "recording partial copies must not mark HOST_WRITTEN before submission"
        );
        host.execute(&[&list_b1]);
        list_a1.reset();
        let b1_bytes = read_tex_pixels_4x4(host, tex_b1);
        for y in 0..4usize {
            for x in 0..4usize {
                let at = y * 256 + x * 4;
                let expect = if x == 3 && y == 3 { 0x99 } else { 0x55 };
                assert_eq!(
                    &b1_bytes[at..at + 4],
                    &[expect; 4],
                    "b1 pixel ({x},{y}) expected {expect:#x}"
                );
            }
        }
        crate::resource::test_release_resource(tex_b1);

        // (b2) Record A then B on `tex_b2`, submit B first (via execute_late), then submit A second.
        let tex_b2 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(crate::resource::test_texture_data(tex_b2), 0x55, 64) };
        let list_a2 = host.new_list().expect("b2 list a");
        crate::list::record_copy_texture_region(
            &list_a2,
            crate::list::CopyLocation::subresource(tex_b2, 0),
            0,
            0,
            0,
            crate::list::CopyLocation::subresource(tex_src_c, 0),
            &box_2x2,
        );
        crate::list::ensure_state(&list_a2, tex_b2, 0xC0);
        list_a2.close();

        let list_b2 = host.new_list().expect("b2 list b");
        crate::list::record_copy_texture_region(
            &list_b2,
            crate::list::CopyLocation::subresource(tex_b2, 0),
            3,
            3,
            0,
            crate::list::CopyLocation::subresource(tex_src_9, 0),
            &box_1x1,
        );
        crate::list::ensure_state(&list_b2, tex_b2, 0xC0);
        list_b2.close();

        host.execute_late(vec![crate::list::Detached::ours(list_b2)], vec![0]);
        host.execute(&[&list_a2]);
        let b2_bytes = read_tex_pixels_4x4(host, tex_b2);
        for y in 0..4usize {
            for x in 0..4usize {
                let at = y * 256 + x * 4;
                let expect = if x < 2 && y < 2 {
                    0xCC
                } else if x == 3 && y == 3 {
                    0x99
                } else {
                    0x55
                };
                assert_eq!(
                    &b2_bytes[at..at + 4],
                    &[expect; 4],
                    "b2 pixel ({x},{y}) expected {expect:#x}"
                );
            }
        }
        crate::resource::test_release_resource(tex_b2);
        crate::resource::test_release_resource(tex_src_c);
        crate::resource::test_release_resource(tex_src_9);

        // (c1) Superseded worker batch retaining an alias survivor after source title release:
        // reconstruction must copy `[0xEF, 0xBE, 0xAD, 0xDE]` via the retained `Held` source.
        let vh_c1 = crate::descriptor::test_create_heap(0, 4, 0, 0);
        let heap_c1 = crate::descriptor::heap(vh_c1);
        let host_c1 = heap_c1.host().expect("host heap c1");
        let h_alias = heap_c1.handle(0).expect("alias slot");
        let tex_fill = crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R32_UINT.0 as u32);
        let fill_ptr = crate::resource::test_texture_data(tex_fill).cast::<u32>();
        for i in 0..16usize {
            // SAFETY: 4x4 R32_UINT filled texture holds 16 u32 pixels.
            unsafe { fill_ptr.add(i).write_unaligned(0xDEAD_BEEF) };
        }
        let ht_fill = crate::resource::host_copy(tex_fill).expect("fill host copy");
        let list_up_fill = host.new_list().expect("fill upload list");
        crate::texture::upload(&list_up_fill, tex_fill, &ht_fill.texture);
        crate::list::ensure_state(&list_up_fill, tex_fill, 0xC0);
        list_up_fill.refresh_textures_ahead();
        list_up_fill.close();
        host.execute(&[&list_up_fill]);

        let tex_uav_src = crate::resource::test_uav_texture(4, 4, DXGI_FORMAT_R32_UINT.0 as u32);
        let list_init_uav = host.new_list().expect("init uav src list");
        assert!(crate::list::record_copy_resource(&list_init_uav, tex_uav_src, tex_fill));
        crate::list::ensure_state(&list_init_uav, tex_uav_src, 0xC0);
        list_init_uav.close();
        host.execute(&[&list_init_uav]);
        drop(list_init_uav);
        crate::resource::test_release_resource(tex_fill);

        let uav_addr = crate::resource::test_texture_data(tex_uav_src) as u64;
        let alias_words =
            crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_alias =
            crate::resource::texture_at(uav_addr, &alias_words).expect("placed alias survivor");
        let tex_sup =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_sup_src =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled textures back at least 64 bytes.
        unsafe {
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_sup), 0x22, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_sup_src), 0xEE, 64);
        }
        let ht_sup_src = crate::resource::host_copy(tex_sup_src).expect("sup src copy");
        let list_sup_src = host.new_list().expect("sup src upload");
        crate::texture::upload(&list_sup_src, tex_sup_src, &ht_sup_src.texture);
        crate::list::ensure_state(&list_sup_src, tex_sup_src, 0xC0);
        list_sup_src.refresh_textures_ahead();
        list_sup_src.close();
        host.execute(&[&list_sup_src]);

        let srv_alias = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
        };
        // SAFETY: 40-byte SRV desc matching `[u32; 10]`.
        let srv_alias10: [u32; 10] =
            unsafe { std::ptr::from_ref(&srv_alias).cast::<[u32; 10]>().read_unaligned() };
        let mut alias_view_words = [0u32; 16];
        alias_view_words[..10].copy_from_slice(&srv_alias10);
        alias_view_words[10] = uav_addr as u32;
        alias_view_words[11] = (uav_addr >> 32) as u32;
        crate::descriptor::create_placed_srv(std::ptr::null(), &alias_words, &alias_view_words, h_alias);

        let ht_sup = crate::resource::host_copy(tex_sup).expect("sup copy");
        let open_batch_c1 = with_worker_scope(|| {
            let mut batch = Batch::new(heap_c1);
            let list = batch.list().expect("worker alias list");
            let held_src = crate::resource::alias_of(tex_alias).expect("live alias source");
            assert!(crate::texture::alias(list, tex_alias, &held_src));
            crate::texture::upload(list, tex_sup, &ht_sup.texture);
            crate::list::ensure_state(list, tex_alias, 0xC0);
            crate::list::ensure_state(list, tex_sup, 0xC0);
            batch.take_worker_made();
            let (_, key_alias) = crate::descriptor::view_and_key(h_alias).expect("alias view");
            batch.publish(0, h_alias, key_alias, crate::resource::hold(tex_alias));
            batch
        });

        crate::resource::test_release_resource(tex_uav_src);
        assert!(
            crate::resource::alias_of(tex_alias).is_some(),
            "Batch::uploads alias_src must keep released source alive until superseded reconstruction"
        );
        let list_over = host.new_list().expect("supersede tex_sup");
        assert!(crate::list::record_copy_resource(&list_over, tex_sup, tex_sup_src));
        crate::list::ensure_state(&list_over, tex_sup, 0xC0);
        list_over.close();
        host.execute(&[&list_over]);
        drop(list_over);
        drop(open_batch_c1);

        let list_pub_c1 = host.new_list().expect("publish reconstructed alias");
        list_pub_c1.close();
        host.execute(&[&list_pub_c1]);
        drop(list_pub_c1);
        assert!(
            crate::resource::alias_of(tex_alias).is_none(),
            "released alias source must drop once reconstructed batch and lease finish"
        );
        assert!(host_c1.made(0), "reconstructed alias slot must be published");
        assert!(host_c1.test_has_kept(0), "reconstructed alias slot must keep view");
        let alias_bytes = read_tex_pixels_4x4(host, tex_alias);
        for y in 0..4usize {
            for x in 0..4usize {
                let at = y * 256 + x * 4;
                assert_eq!(
                    &alias_bytes[at..at + 4],
                    &[0xEF, 0xBE, 0xAD, 0xDE],
                    "c1 alias pixel ({x},{y}) must match GPU source"
                );
            }
        }
        crate::resource::test_release_resource(tex_sup);
        crate::resource::test_release_resource(tex_sup_src);
        crate::descriptor::test_release_heap(vh_c1);

        // (c2) Failed `fresh_list()` during superseded survivor reconstruction must preserve `ahead_pending`,
        // skip premature slot publication, requeue the slot, and recover on the next worker pass.
        struct ResetFailFreshList;
        impl Drop for ResetFailFreshList {
            fn drop(&mut self) {
                set_test_fail_survivor_fresh_list(false);
            }
        }
        let _reset_fail_guard = ResetFailFreshList;

        let vh_c2 = crate::descriptor::test_create_heap(0, 8, 0, 0);
        let heap_c2 = crate::descriptor::heap(vh_c2);
        let host_c2 = heap_c2.host().expect("host heap c2");
        let h_fail = heap_c2.handle(1).expect("fail slot");

        let tex_fail_backing =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let fail_addr = crate::resource::test_texture_data(tex_fail_backing) as u64;
        // SAFETY: 4x4 RGBA8 filled texture backs at least 64 bytes.
        unsafe { std::ptr::write_bytes(fail_addr as *mut u8, 0x77, 64) };
        let fail_res_words =
            crate::resource::test_placed_texture_words(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let mut fail_view_words = [0u32; 16];
        fail_view_words[..10].copy_from_slice(&srv_alias10);
        fail_view_words[10] = fail_addr as u32;
        fail_view_words[11] = (fail_addr >> 32) as u32;
        crate::descriptor::create_placed_srv(std::ptr::null(), &fail_res_words, &fail_view_words, h_fail);

        let tex_sup2 =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        let tex_sup2_src =
            crate::resource::test_filled_texture(4, 4, DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32);
        // SAFETY: 4x4 RGBA8 filled textures back at least 64 bytes.
        unsafe {
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_sup2), 0x33, 64);
            std::ptr::write_bytes(crate::resource::test_texture_data(tex_sup2_src), 0xDD, 64);
        }
        let ht_sup2_src = crate::resource::host_copy(tex_sup2_src).expect("sup2 src copy");
        let list_sup2_src = host.new_list().expect("sup2 src upload");
        crate::texture::upload(&list_sup2_src, tex_sup2_src, &ht_sup2_src.texture);
        crate::list::ensure_state(&list_sup2_src, tex_sup2_src, 0xC0);
        list_sup2_src.refresh_textures_ahead();
        list_sup2_src.close();
        host.execute(&[&list_sup2_src]);

        let ht_sup2 = crate::resource::host_copy(tex_sup2).expect("sup2 copy");
        let (tex_fail, open_batch_c2) = with_worker_scope(|| {
            let mut batch = Batch::new(heap_c2);
            let list = batch.list().expect("worker fail list");
            let tex_fail =
                crate::resource::texture_at(fail_addr, &fail_res_words).expect("placed fail tex");
            let ht_fail = crate::resource::host_resource(tex_fail).expect("fail host resource");
            crate::texture::upload(list, tex_fail, &ht_fail);
            crate::texture::upload(list, tex_sup2, &ht_sup2.texture);
            crate::list::ensure_state(list, tex_fail, 0xC0);
            crate::list::ensure_state(list, tex_sup2, 0xC0);
            batch.take_worker_made();
            let (_, key_fail) = crate::descriptor::view_and_key(h_fail).expect("fail view");
            batch.publish(1, h_fail, key_fail, crate::resource::hold(tex_fail));
            (tex_fail, batch)
        });
        assert!(crate::resource::is_ahead_pending(tex_fail));

        let list_over2 = host.new_list().expect("supersede tex_sup2");
        assert!(crate::list::record_copy_resource(&list_over2, tex_sup2, tex_sup2_src));
        crate::list::ensure_state(&list_over2, tex_sup2, 0xC0);
        list_over2.close();
        host.execute(&[&list_over2]);
        drop(list_over2);
        drop(open_batch_c2);

        set_test_fail_survivor_fresh_list(true);
        let list_fail_pub = host.new_list().expect("publish fails fresh_list");
        list_fail_pub.close();
        host.execute(&[&list_fail_pub]);
        set_test_fail_survivor_fresh_list(false);

        assert!(
            crate::resource::is_ahead_pending(tex_fail),
            "ahead_pending must remain set when survivor reconstruction fails fresh_list"
        );
        assert!(
            !host_c2.made(1) && !host_c2.test_has_kept(1),
            "slot 1 must remain unpublished when survivor upload could not be reconstructed"
        );

        // Next worker pass picks up the requeued slot, re-attaches `ahead_pending`, uploads, and publishes.
        with_worker_scope(|| {
            let mut batch = Batch::new(heap_c2);
            crate::draw::State::heap_textures(crate::draw::Into::Ahead(&mut batch), heap_c2, &host_c2);
        });
        let list_recover = host.new_list().expect("recover requeued fail slot");
        list_recover.close();
        host.execute(&[&list_recover]);
        assert!(
            !crate::resource::is_ahead_pending(tex_fail),
            "ahead_pending must clear after recovery worker pass publishes"
        );
        assert!(host_c2.made(1), "slot 1 must be made after recovery");
        assert!(host_c2.test_has_kept(1), "slot 1 must keep SRV after recovery");
        let fail_bytes = read_tex_pixels_4x4(host, tex_fail);
        for y in 0..4usize {
            let at = y * 256;
            assert!(
                fail_bytes[at..at + 16].iter().all(|&b| b == 0x77),
                "c2 recovered tex_fail row {y} must contain 0x77"
            );
        }

        crate::resource::test_release_resource(tex_fail_backing);
        crate::resource::test_release_resource(tex_sup2);
        crate::resource::test_release_resource(tex_sup2_src);
        crate::descriptor::test_release_heap(vh_c2);
    }
}
