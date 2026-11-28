//! What a list defers to its submission: copies, fills, refreshes and
//! read-backs, upload and scratch memory, card budgets and indirect
//! arguments.
//!
//! Split out of `host.rs` only to keep each file under the repository's
//! file size limit (`cargo xtask policy`); the code is unchanged.

use super::*;

impl HostList {
    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.invalidate_cbv_cache_range(dst as usize, (dst as usize).saturating_add(len));
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(
        &self,
        dst: *mut u8,
        src: *const u8,
        len: usize,
        source: crate::gpu_copy::FillSource,
    ) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, source));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders or GPU copies of the list write `[address, address + len)` of a
    /// buffer's host copy: copied back into title memory once the list has run,
    /// tagged with [`crate::page_writes::WriteSource`] for `VICTORY_PAGE_WRITES_TRACK=1`.
    pub(crate) fn defer_gpu_write_sourced(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        source: crate::page_writes::WriteSource,
    ) {
        self.invalidate_cbv_cache_range(address, address.saturating_add(len));
        self.deferred()
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len, source));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// Whether the list, once it has run, stores at `address` a value of
    /// `bytes` bytes or more for which `holds` says yes (one of its
    /// bottom-of-pipe writes, as [`late_met`] reads them of a flight).
    pub(crate) fn will_write(&self, address: usize, bytes: usize, holds: impl Fn(u64) -> bool) -> bool {
        self.deferred()
            .writes
            .iter()
            .any(|(at, what, n)| *at == address && *n >= bytes && matches!(what, crate::queue::Written::Value(v) if holds(*v)))
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`]: the host upload buffer, the offset in it, and the
    /// mapped CPU pointer.
    pub(super) fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (s.chunks[s.current].0.data, s.chunks[s.current].0.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                for k in 0..3 {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    pub(super) fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    pub(super) fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    pub(super) fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 8);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = host()?.uav_buffer(alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    pub(super) fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// The list's buffers for `crate::indirect::window_check`.
    pub(crate) fn window_check(&self) -> Option<&crate::indirect::WindowCheck> {
        self.window_check.get_or_init(crate::indirect::WindowCheck::new).as_ref()
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        if crate::gpu_copy::cbv_cache_mode().uses_list_cache() {
            self.cbv_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        self.deferred().copies.push(Step::Run(Box::new(work)));
        self.deferred().refreshed.clear();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// Defers publishing a title descriptor slot until this list's GPU
    /// submission fence has completed (`VICTORY_SHOW_NEW_LATER=1`).
    pub(crate) fn defer_publish(&self, publish: crate::descriptor::host::ListPublish) {
        self.deferred().publishes.push(publish);
    }

    /// Whether any resource transitions, deferred uploads/copies, or alias
    /// copies have been recorded into this internal command list.
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || !self.deferred().copies.is_empty()
            || !self.aliases.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// A copy source owned exclusively by this list until reset or dropped after
    /// its last execution. Concurrent frames prepare their movie planes separately.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Detiles the textures the list uploads now, ahead of its submission
    /// ([`crate::texture::Staging::refresh_ahead`]); how many were left.
    pub(crate) fn refresh_textures_ahead(&self) -> u64 {
        let textures: Vec<_> = self
            .deferred()
            .copies
            .iter()
            .filter_map(|step| match step {
                Step::Texture(staging) => Some(staging.clone()),
                _ => None,
            })
            .collect();
        textures.iter().filter(|staging| !staging.refresh_ahead()).count() as u64
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    pub(super) fn run_deferred(
        &self,
        batch: &mut Batch,
        air: &[(usize, usize)],
        air_gpu_copied: &[(usize, usize, usize)],
    ) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let track_writes = crate::gpu_copy::enabled();
        let deferred = self.deferred();
        let copies = &deferred.copies;
        for (idx, step) in copies.iter().enumerate() {
            let (us, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    // Flush pending refreshes and textures before timing this
                    // copy: `flush()` already bills `Shadow::update` into
                    // `PREPARING[0]` and `Staging::refresh` into `PREPARING[2]`.
                    batch.title_wrote(dst, len);
                    let started = std::time::Instant::now();
                    blocked_copy_runs(dst, src, len);
                    #[cfg(feature = "diagnostics")]
                    if !crate::gpu_copy::blocked_copy_log() {
                        fill_check::copy_runs(dst, src, len);
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    (started.elapsed().as_micros() as u64, len)
                }
                Step::GpuCopy(g) => {
                    let src_end = g.src.saturating_add(g.len);
                    let dst_end = g.dst.saturating_add(g.len);
                    let src_air = touches(air, g.src, src_end);
                    let dst_air = touches(air, g.dst, dst_end);
                    let src_unmirrored = crate::gpu_copy::touches_unmirrored(air_gpu_copied, g.src, src_end)
                        || batch.touches_unmirrored(g.src, src_end);
                    let dst_unmirrored = crate::gpu_copy::touches_unmirrored(air_gpu_copied, g.dst, dst_end)
                        || batch.touches_unmirrored(g.dst, dst_end);
                    let src_same_sub_shader =
                        batch.same_sub_written.iter().any(|&(a, b)| a < src_end && g.src < b);
                    let free = !g.from_wc_uncompared
                        && !src_air
                        && !dst_air
                        && !src_unmirrored
                        && !dst_unmirrored
                        && !src_same_sub_shader;
                    if free {
                        batch.title_wrote(g.dst, g.len);
                    }
                    let started = std::time::Instant::now();
                    if g.from_scratch.is_some() {
                        blocked_copy_runs(g.dst, g.src, g.len);
                    }
                    let (placed, mirrored) = g.prepare(free, air, &batch.same_sub_written);
                    if let Some(bytes) = placed {
                        batch.placed.push((g.shadow.clone(), g.dst, bytes));
                    }
                    if !mirrored {
                        if crate::gpu_copy::diag_log() {
                            use crate::gpu_copy::DeferredReasons as DR;
                            let mut bits = 0u8;
                            if g.from_wc_uncompared {
                                bits |= DR::WC_UNCOMPARED;
                            }
                            if src_air {
                                bits |= DR::SRC_AIR;
                            }
                            if dst_air {
                                bits |= DR::DST_AIR;
                            }
                            if src_unmirrored {
                                bits |= DR::SRC_UNMIRRORED;
                            }
                            if dst_unmirrored {
                                bits |= DR::DST_UNMIRRORED;
                            }
                            if src_same_sub_shader {
                                bits |= DR::SRC_SAME_SUB;
                            }
                            if free {
                                bits |= DR::DST_UNMAPPED;
                            }
                            let reasons = DR(bits);
                            if let Some(n) =
                                crate::gpu_copy::note_deferred_copy(g.src, g.dst, g.len, reasons)
                            {
                                let (dst_span_start, dst_span_len) = g.shadow.span();
                                tracing::info!(
                                    distinct = n,
                                    frame = crate::frame::current(),
                                    src = format_args!("{:#x}", g.src),
                                    dst = format_args!("{:#x}", g.dst),
                                    len = g.len,
                                    dst_mod256 = format_args!("{:#x}", g.dst & 0xff),
                                    reasons = %reasons.format(),
                                    from_carded = g.from_carded,
                                    to_carded = g.to_carded,
                                    from_scratch = g.from_scratch.is_some(),
                                    same_buffer = g.same_buffer,
                                    dst_shadow_start = format_args!("{dst_span_start:#x}"),
                                    dst_shadow_len = format_args!("{dst_span_len:#x}"),
                                    "VICTORY_GPU_COPIES_LOG: deferred-to-relay GPU copy"
                                );
                            }
                        }
                        batch.unmirrored_gpu_copied.push((
                            g.shadow.clone(),
                            g.dst,
                            dst_end,
                        ));
                    }
                    if track_writes {
                        let range = (g.dst, dst_end);
                        if batch.same_sub_written.last() != Some(&range) {
                            batch.same_sub_written.push(range);
                        }
                    }
                    let bytes_moved = if free || g.from_scratch.is_some() { g.len } else { 0 };
                    (started.elapsed().as_micros() as u64, bytes_moved)
                }
                &Step::Fill(dst, src, len, _) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                        fill_check::runs(src, len);
                    }
                    copy_fill(dst as *mut u8, src as *const u8, len);
                    (started.elapsed().as_micros() as u64, len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len, _) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    if track_writes {
                        let own_copy = matches!(
                            copies.get(idx + 1),
                            Some(Step::GpuCopy(g)) if g.dst == *address && g.len == *len
                        );
                        if !own_copy {
                            batch.same_sub_written.push((*address, address.saturating_add(*len)));
                        }
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if batch.texture_due(staging) {
                        if wide_textures() {
                            batch.textures_due.push(staging.clone());
                        } else {
                            staging.refresh();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    let us = started.elapsed().as_micros() as u64;
                    PREPARING[2].fetch_add(us, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    crate::framelog::add(crate::framelog::T::RefreshUs, us);
                    continue;
                }
                &Step::CbvCheckSnapshot(check_idx) => {
                    if let Some(check) = deferred.cbv_checks.get(check_idx) {
                        let end = check.address.saturating_add(check.len);
                        let mut cpu_src = vec![0u8; check.len];
                        copy_mapped(cpu_src.as_mut_ptr(), check.address as *const u8, check.len, false);
                        let src_gpu_written = check.shadow_wc_uncompared
                            || touches(air, check.address, end)
                            || crate::gpu_copy::touches_unmirrored(air_gpu_copied, check.address, end)
                            || batch.touches_unmirrored(check.address, end)
                            || batch.same_sub_written.iter().any(|&(a, b)| a < end && check.address < b);
                        *check.expected.lock().unwrap_or_else(|e| e.into_inner()) = Some(GpuCopyExpected {
                            cpu_src,
                            src_gpu_written,
                        });
                    }
                    continue;
                }
            };
            preparing(0, us);
            preparing(1, copied as u64);
        }
    }
}
