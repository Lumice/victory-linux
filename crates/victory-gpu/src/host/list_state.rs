//! A list's recording state: closing and resetting, written ranges and
//! transitions, twins and planes, gathers and segments, meters, pipelines
//! and copies.
//!
//! Split out of `host.rs` only to keep each file under the repository's
//! file size limit (`cargo xtask policy`); the code is unchanged.

use super::*;

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.flush_uav_mirror_syncs();
        self.flush_copy_barriers();
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.card_budget_out();
        // The scratch buffers its prelude fills and leaves readable as
        // arguments: common again behind the list, as every scratch buffer.
        {
            let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
            for set in gather.sets.iter().filter(|s| s.records() > 0) {
                // SAFETY: an open list and a live buffer.
                unsafe {
                    self.list.ResourceBarrier(&[transition(
                        &set.scratch,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
            }
            // The segments' slots likewise; the last segment ends here.
            gather.segments.open.clear();
            if gather.segments.used
                && let Some(buffer) = &gather.segments.buffer
            {
                // SAFETY: an open list and a live buffer.
                unsafe {
                    self.list.ResourceBarrier(&[transition(
                        buffer,
                        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
            }
        }
        self.end_pipeline_meter();
        let list_span = crate::cardmeter::Span::from_raw(self.meter.swap(u32::MAX, Ordering::Relaxed));
        if list_span.raw() != u32::MAX {
            crate::cardmeter::end_named_only(
                &self.list,
                list_span,
                &self.pipelines.lock().unwrap_or_else(|e| e.into_inner()),
            );
            self.defer_meter_resolve(list_span);
        }
        if crate::cardmeter::on() {
            let mut resolves = self.meter_resolves.lock().unwrap_or_else(|e| e.into_inner());
            crate::cardmeter::resolve_spans(&self.list, &mut resolves);
        }
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        *self.deferred() = Deferred::default();
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.aliases.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.written.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
            let Gather { closed, sets, spare, segments, prelude_copy_taint, .. } = &mut *gather;
            *closed = false;
            prelude_copy_taint.clear();
            segments.used = false;
            segments.passes = 0;
            segments.open.clear();
            for set in sets.drain(..) {
                if spare.len() < GATHER_SETS {
                    spare.push(set.into_scratch());
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        {
            let mut cbv = self.cbv_scratch.lock().unwrap_or_else(|e| e.into_inner());
            (cbv.current, cbv.used) = (0, 0);
            give_gpu_chunks(std::mem::take(&mut cbv.chunks));
        }
        {
            let mut rb = self.readback_scratch.lock().unwrap_or_else(|e| e.into_inner());
            (rb.current, rb.used) = (0, 0);
            if !rb.chunks.is_empty() {
                give_readback_chunks(std::mem::take(&mut rb.chunks));
            }
        }
        self.gpu_copy_dsts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.cbv_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.uav_mirror_syncs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.copy_batch_open.store(false, Ordering::Relaxed);
        {
            let mut cb = self.copy_barriers.lock().unwrap_or_else(|e| e.into_inner());
            let _ = cb.batch.flush();
            cb.post_resources.clear();
        }
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        self.pipeline_meter.store(u32::MAX, Ordering::Relaxed);
        self.uav_dirty.store(0, Ordering::Relaxed);
        if crate::cardmeter::on() {
            self.meter_resolves.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.meter
            .store(crate::cardmeter::begin(&self.list, crate::cardmeter::Kind::Lists).raw(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// With [`crate::texture::alias_once`]: notes that the list writes host
    /// copy `key` if `state` is one that writes.
    pub(super) fn note_write(&self, key: usize, state: u32) {
        // Render target, unordered access, depth write, stream out, copy
        // destination, resolve destination.
        const WRITES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
        if crate::texture::alias_once() && state & WRITES != 0 {
            self.written.lock().unwrap_or_else(|e| e.into_inner()).insert(key);
        }
    }

    /// Whether the list has used title texture `resource`'s host copy yet.
    pub(crate) fn touches(&self, resource: crate::object::This) -> bool {
        crate::resource::host_copy(resource).is_some_and(|copy| {
            self.states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains_key(&(std::sync::Arc::as_ptr(&copy) as usize))
        })
    }

    /// Leaves an alias copy to the list's prelude.
    pub(crate) fn alias_at_submission(&self, copy: crate::texture::AliasCopy) {
        self.aliases.lock().unwrap_or_else(|e| e.into_inner()).push(copy);
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        let wanted = legal_state(texture, wanted);
        self.note_write(std::sync::Arc::as_ptr(&copy) as usize, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    pub(super) fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_state(&copy.texture, wanted);
        self.note_write(std::sync::Arc::as_ptr(copy) as usize, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    pub(super) fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    pub(super) fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    pub(super) fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred
            .back_wanted
            .iter()
            .any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    pub(super) fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind.
    pub(super) fn prelude(&self) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        // The records the list's draws read from slots (`crate::indirect::gather`).
        let gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        let gathered = gather.sets.iter().any(|s| s.records() > 0);
        // Alias copies (`crate::texture::alias_once`): this submission gets
        // a number; a copy runs unless it ran in a submission after the
        // source's last write; then this list's writes are marked.
        type Run = (ID3D12Resource, ID3D12Resource, std::sync::Arc<crate::texture::Through>);
        let aliases: Vec<Run> = {
            let wanted = self.aliases.lock().unwrap_or_else(|e| e.into_inner());
            let written = self.written.lock().unwrap_or_else(|e| e.into_inner());
            let mut marks = ALIAS_WRITES.lock().unwrap_or_else(|e| e.into_inner());
            let marks = marks.get_or_insert_with(Default::default);
            let mut run = Vec::new();
            if !wanted.is_empty() || !written.is_empty() {
                marks.seq += 1;
                let seq = marks.seq;
                for a in wanted.iter() {
                    let source = std::sync::Arc::as_ptr(&a.source) as usize;
                    let key = (source, a.source.texture.as_raw() as usize, a.to.as_raw() as usize);
                    let last_write = marks.written.get(&source).copied().unwrap_or(0);
                    let fresh = marks.copied.get(&key).is_some_and(|&at| last_write < at);
                    ALIAS_COUNTS[usize::from(fresh)].fetch_add(1, Ordering::Relaxed);
                    if !fresh {
                        marks.copied.insert(key, seq);
                        run.push((a.source.texture.clone(), a.to.clone(), a.through.clone()));
                    }
                }
                for &key in written.iter() {
                    marks.written.insert(key, seq);
                }
            }
            run
        };
        if barriers.is_empty() && syncs.is_empty() && !gathered && aliases.is_empty() {
            return None;
        }
        let Some((allocator, list)) = self
            .prelude
            .get_or_init(|| host().and_then(|h| h.make_prelude()))
            .as_ref()
        else {
            fail(format_args!("no host list for a state prelude"));
        };
        let mut prelude_flags = 0u8;
        if gathered {
            prelude_flags |= crate::cardmeter::PRELUDE_GATHERS;
        }
        if !aliases.is_empty() {
            prelude_flags |= crate::cardmeter::PRELUDE_ALIASES;
        }
        if !syncs.is_empty() {
            prelude_flags |= crate::cardmeter::PRELUDE_SYNCS;
        }
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Prelude(prelude_flags));
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                if gathered {
                    // The slots must hold clamped records before a draw
                    // reads them: a prelude that cannot record the passes
                    // is no prelude.
                    let filled = match &gather.budget {
                        Some(budget) => crate::indirect::record_gathers(list, &gather.sets, budget),
                        None => false,
                    };
                    if !filled {
                        fail(format_args!("a list's gathered indirect records could not be clamped in its prelude"));
                    }
                }
                for (from, to, through) in &aliases {
                    crate::texture::record_alias(list, from, to, through);
                }
                crate::cardmeter::end(list, timed);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// From here on the list gathers no records (`crate::indirect::gather`):
    /// what is about to be recorded may write arguments. Also ends any open
    /// mid-list segment and attributes the closure to `reason`.
    pub(crate) fn gather_close_reason(&self, reason: crate::segment_hazard::CloseReason) {
        let mut guard = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        let gather = &mut *guard;
        crate::segment_hazard::close_prelude_and_segments(
            &mut gather.closed,
            &mut gather.segments.open,
            reason,
        );
    }

    /// Records a mid-list GPU buffer copy destination (`VICTORY_GPU_COPIES=1`)
    /// against prelude gathering and open mid-list segment passes.
    ///
    /// Keeps prelude gathering open for subsequent indirect records disjoint
    /// from the copy's destination while blocking prelude gathering for any
    /// later record overlapping the copied bytes, and closes any open mid-list
    /// segment passes.
    pub(super) fn note_gpu_copy_gather_hazard(&self, write: crate::segment_hazard::BufferWrite) {
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        let Gather { closed, segments, prelude_copy_taint, .. } = &mut *gather;
        prelude_copy_taint.record(closed, write);
        crate::segment_hazard::close_open_segments(
            crate::indirect::gather_segments(),
            &mut segments.open,
            crate::segment_hazard::CloseReason::CopyOrWrite,
        );
    }

    /// Closes all currently open mid-list segment passes for `reason` without
    /// disabling prelude gathering (`gather.closed` stays unchanged so initial
    /// barriers, syncs, clears, resolves, waits, deferred copies, read-backs,
    /// query resolves, and deferred value writes do not block prelude
    /// gathering). No-op without locking when `gather_segments` is off.
    pub(crate) fn segments_close_reason(&self, reason: crate::segment_hazard::CloseReason) {
        if !crate::indirect::gather_segments() {
            return;
        }
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        crate::segment_hazard::close_open_segments(true, &mut gather.segments.open, reason);
    }

    /// Closes only open mid-list segment passes that have outlived a dispatch.
    /// No-op without locking when `gather_segments` is off.
    pub(crate) fn segments_close_dispatched(&self, reason: crate::segment_hazard::CloseReason) {
        if !crate::indirect::gather_segments() {
            return;
        }
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        crate::segment_hazard::close_dispatched_segments(
            true,
            &mut gather.segments.open,
            |p| p.hazard.dispatched,
            reason,
        );
    }

    /// [`HostList::gather_close_reason`] for a dispatch with
    /// `crate::indirect::segments_across`: the prelude's gathering ends while
    /// open segment passes are checked against the dispatch's UAV writes.
    pub(crate) fn gather_close_prelude(&self) {
        self.gather.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
    }

    /// Fast check whether this list has any open mid-list segment passes.
    pub(crate) fn segments_has_open(&self) -> bool {
        if !crate::indirect::gather_segments() {
            return false;
        }
        !self
            .gather
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .segments
            .open
            .is_empty()
    }

    /// Marks that a memory-writing dispatch, draw, or runtime pass executed on
    /// this list since the last global UAV barrier
    /// (`VICTORY_SEGMENT_SYNC=after_writes|writes|writes+state`).
    pub(crate) fn note_uav_write(&self, flags: crate::segment_hazard::WriteFlags) {
        if !flags.is_empty() {
            self.uav_dirty.fetch_or(flags.bits(), Ordering::Relaxed);
        }
    }

    /// Clears the pending write flags after a global UAV barrier is recorded on
    /// this list.
    pub(crate) fn clear_uav_dirty(&self) {
        if crate::indirect::segment_sync().tracks_writes() {
            self.uav_dirty.store(0, Ordering::Relaxed);
        }
    }

    /// Pending write flags recorded on this list since the last global UAV
    /// barrier.
    pub(crate) fn uav_dirty_flags(&self) -> crate::segment_hazard::WriteFlags {
        crate::segment_hazard::WriteFlags::from_bits_truncate(
            self.uav_dirty.load(Ordering::Relaxed),
        )
    }

    /// Applies a compute dispatch's potential buffer writes to every open
    /// mid-list segment pass (`crate::indirect::segments_across`), closing
    /// prelude gathering, closing any pass whose gathered args overlap a write
    /// (or all passes on `unknown_writer`), tainting non-overlapping ranges on
    /// surviving passes, and marking surviving passes as dispatched.
    pub(crate) fn segments_dispatch_writes(
        &self,
        writes: &[crate::segment_hazard::BufferWrite],
        unknown_writer: bool,
    ) {
        use crate::segment_hazard::{CloseReason, record_closure};
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        gather.closed = true;
        if gather.segments.open.is_empty() {
            return;
        }
        if unknown_writer {
            let n = gather.segments.open.len();
            gather.segments.open.clear();
            record_closure(CloseReason::UavUnknown, n);
            return;
        }
        let mut closed_overlap = 0usize;
        let mut closed_unknown = 0usize;
        gather.segments.open.retain_mut(|pass| {
            for write in writes {
                if let Some(reason) = pass.hazard.apply_write(write) {
                    match reason {
                        CloseReason::UavOverlap => closed_overlap += 1,
                        _ => closed_unknown += 1,
                    }
                    return false;
                }
            }
            pass.hazard.mark_dispatched();
            true
        });
        record_closure(CloseReason::UavOverlap, closed_overlap);
        record_closure(CloseReason::UavUnknown, closed_unknown);
    }

    /// Notes a title-VA write `[address, address + len)` (e.g. a bottom-of-pipe
    /// GPU timestamp write): closes or taints any open segment pass whose
    /// source buffer overlaps that title range.
    pub(crate) fn segments_note_title_write(
        &self,
        address: u64,
        len: u64,
        reason: crate::segment_hazard::CloseReason,
    ) {
        if !crate::indirect::gather_segments() || address == 0 || len == 0 {
            return;
        }
        let write = crate::segment_hazard::BufferWrite::title_range(address, len);
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        if gather.segments.open.is_empty() {
            return;
        }
        let mut closed = 0usize;
        gather.segments.open.retain_mut(|pass| {
            if pass.hazard.write_overlap_offsets(&write).is_some() {
                closed += 1;
                return false;
            }
            true
        });
        crate::segment_hazard::record_closure(reason, closed);
    }

    /// A slot for the record at `offset` of the host copy `src` in the
    /// scratch buffer the list's prelude fills (`crate::indirect::gather`,
    /// which checked the record): the buffer, the slot's place in it, and
    /// whether it came from the prelude or a mid-list segment pass.
    pub(crate) fn gather_slot(
        &self,
        src: &ID3D12Resource,
        src_id: u64,
        src_span: (u64, u64, u64),
        offset: u32,
        (kind, stride): (u32, u32),
    ) -> Option<(ID3D12Resource, u64, crate::indirect::GatherSource)> {
        let none = |why: usize| {
            crate::indirect::GATHER_NONE[why].fetch_add(1, Ordering::Relaxed);
            None
        };
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        if gather.closed
            || gather.prelude_copy_taint.overlaps(
                src_id,
                src.as_raw() as usize,
                src_span,
                offset,
                stride,
            )
        {
            drop(gather);
            if !crate::indirect::gather_segments() {
                return none(1);
            }
            return self.segment_slot(src, src_id, src_span, offset, (kind, stride));
        }
        let found = gather
            .sets
            .iter()
            .position(|s| s.src_id == src_id && s.kind == kind && s.stride == stride && s.src.as_raw() == src.as_raw());
        let at = match found {
            Some(at) => at,
            None => {
                if gather.sets.len() >= GATHER_SETS {
                    return none(2);
                }
                // The prelude zeroes the budget as the list zeroes its own.
                if self.list.cast::<ID3D12GraphicsCommandList2>().is_err() {
                    return none(4);
                }
                let Some(host) = host() else {
                    return none(4);
                };
                if gather.budget.is_none() {
                    let Some(budget) = host.uav_buffer(256) else {
                        return none(4);
                    };
                    name(&budget, || "indirect budget of gathered records".to_owned());
                    gather.budget = Some(budget);
                }
                let scratch = match gather.spare.pop() {
                    Some(scratch) => scratch,
                    None => {
                        let Some(scratch) = host.uav_buffer(u64::from(crate::indirect::GATHER_MOST) * u64::from(crate::indirect::GATHER_STRIDE)) else {
                            return none(4);
                        };
                        name(&scratch, || "indirect arguments, gathered".to_owned());
                        scratch
                    }
                };
                let Some(table) = self.scratch(u64::from(crate::indirect::GATHER_MOST) * 4) else {
                    gather.spare.push(scratch);
                    return none(4);
                };
                gather.sets.push(crate::indirect::GatherSet::new(src.clone(), src_id, (kind, stride), scratch, table));
                gather.sets.len() - 1
            }
        };
        let set = &mut gather.sets[at];
        let Some(slot) = set.slot(offset) else {
            return none(3);
        };
        Some((set.scratch.clone(), u64::from(slot) * u64::from(stride), crate::indirect::GatherSource::Prelude))
    }

    /// [`HostList::gather_slot`] once the list stopped gathering for its
    /// prelude (`crate::indirect::gather_segments`): a slot of a pass of the
    /// segment open now, or of a pass recorded here for it. `None`: clamped
    /// alone, as before.
    pub(super) fn segment_slot(
        &self,
        src: &ID3D12Resource,
        src_id: u64,
        src_span: (u64, u64, u64),
        offset: u32,
        (kind, stride): (u32, u32),
    ) -> Option<(ID3D12Resource, u64, crate::indirect::GatherSource)> {
        use crate::indirect::{DISPATCH_KIND, GATHER_STRIDE, GatherSource, SEGMENT_PASS, SEGMENT_PASSES, SEGMENT_STATS};
        use crate::segment_hazard::{CloseReason, PassHazard, TakeCheck, record_closure};
        let fell_back = || {
            SEGMENT_STATS[2].fetch_add(1, Ordering::Relaxed);
            crate::indirect::GATHER_NONE[1].fetch_add(1, Ordering::Relaxed);
            None
        };
        let pass_bytes = u64::from(SEGMENT_PASS) * u64::from(GATHER_STRIDE);
        let src_raw = src.as_raw() as usize;
        let take = |pass: &mut SegmentPass, buffer: &ID3D12Resource| {
            let i = pass.hazard.records;
            pass.hazard.record_offset(offset);
            // SAFETY: the table holds a count and `SEGMENT_PASS` offsets, in
            // the list's upload memory alive until its reset; the card reads
            // it only when the list runs. The count is written last.
            unsafe {
                let table = pass.table as *mut u32;
                table.add(1 + i as usize).write_volatile(offset);
                table.write_volatile(pass.hazard.records);
            }
            SEGMENT_STATS[0].fetch_add(1, Ordering::Relaxed);
            (buffer.clone(), u64::from(pass.pass) * pass_bytes + u64::from(i) * u64::from(stride))
        };
        {
            let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
            // A draw after a dispatch any open pass outlived
            // (`crate::indirect::segments_across`): close those dispatched
            // passes so the draw gets a fresh pass ordered after the dispatch.
            if kind != DISPATCH_KIND {
                let before = gather.segments.open.len();
                gather.segments.open.retain(|p| !p.hazard.dispatched);
                record_closure(CloseReason::DrawAfterDispatch, before - gather.segments.open.len());
            }
            let Segments { buffer, open, .. } = &mut gather.segments;
            if let Some(buffer) = buffer.as_ref() {
                let mut tainted_idx = None;
                for (idx, pass) in open.iter_mut().enumerate() {
                    match pass.hazard.can_take(src_id, src_raw, kind, stride, offset, SEGMENT_PASS) {
                        TakeCheck::Take => {
                            let (buffer, at) = take(pass, buffer);
                            return Some((buffer, at, GatherSource::Segment { recorded: false }));
                        }
                        TakeCheck::TaintedConflict => {
                            tainted_idx = Some(idx);
                            break;
                        }
                        TakeCheck::NoMatch => {}
                    }
                }
                if let Some(idx) = tainted_idx {
                    open.swap_remove(idx);
                    record_closure(CloseReason::UavOverlap, 1);
                }
            }
        }
        // A pass for the record, here: the list's budget first (it may record
        // the budget's zeroing).
        let Some(budget) = self.budget() else {
            return fell_back();
        };
        let Some(table) = self.scratch(4 + u64::from(SEGMENT_PASS) * 4) else {
            return fell_back();
        };
        let mut gather = self.gather.lock().unwrap_or_else(|e| e.into_inner());
        let segments = &mut gather.segments;
        if segments.passes >= SEGMENT_PASSES {
            return fell_back();
        }
        if segments.buffer.is_none() {
            let Some(made) = host().and_then(|h| h.uav_buffer(u64::from(SEGMENT_PASSES) * pass_bytes)) else {
                return fell_back();
            };
            name(&made, || "indirect arguments, gathered in segments".to_owned());
            segments.buffer = Some(made);
        }
        let Some(buffer) = segments.buffer.clone() else {
            return fell_back();
        };
        // SAFETY: the list's own upload memory: the count starts at zero.
        unsafe { (table.1 as *mut u32).write_volatile(0) };
        let before = if segments.used {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        let pass = segments.passes;
        if !crate::indirect::record_segment(
            &self.list,
            Some(self),
            (&buffer, before),
            u64::from(pass) * pass_bytes,
            budget,
            src,
            table.0,
            (kind, stride),
        ) {
            return fell_back();
        }
        segments.used = true;
        segments.passes += 1;
        segments.open.push(SegmentPass {
            src: src.clone(),
            pass,
            table: table.1 as usize,
            hazard: PassHazard::new(src_id, src_raw, src_span, kind, stride),
        });
        let passes = SEGMENT_STATS[1].fetch_add(1, Ordering::Relaxed) + 1;
        if passes.is_power_of_two() {
            tracing::info!(
                "segments so far (VICTORY_SEGMENTS_ACROSS): {passes} passes took {} records (records per pass is what it saves), {} found no room and were clamped alone; {}; {}",
                SEGMENT_STATS[0].load(Ordering::Relaxed) + 1,
                SEGMENT_STATS[2].load(Ordering::Relaxed),
                crate::segment_hazard::format_closures(),
                crate::segment_hazard::format_segment_sync(
                    crate::indirect::segment_sync(),
                    crate::queue::presented(),
                ),
            );
        }
        let last = segments.open.len() - 1;
        let (buffer, at) = take(&mut segments.open[last], &buffer);
        Some((buffer, at, GatherSource::Segment { recorded: true }))
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.plane_uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty()
                && deferred.cbv_checks.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Queues a card-meter timestamp pair ended on this list to be resolved in
    /// a coalesced batch at `HostList::close`.
    pub(super) fn defer_meter_resolve(&self, span: crate::cardmeter::Span) {
        if span.raw() != u32::MAX {
            self.meter_resolves.lock().unwrap_or_else(|e| e.into_inner()).push(span.raw());
        }
    }

    /// Writes the closing timestamp for a card-meter sub-span on this list and
    /// defers its `ResolveQueryData` until `HostList::close`.
    pub(crate) fn end_meter_deferred(&self, span: crate::cardmeter::Span) {
        if span.raw() != u32::MAX {
            crate::cardmeter::end_only(&self.list, span);
            self.defer_meter_resolve(span);
        }
    }

    /// Closes any open per-pipeline card-meter span on this list (resolved at
    /// `HostList::close`). Called on pipeline switches, list close, and before
    /// `crate::ambient::after` replaces the bound PSO so ambient passes are not
    /// billed to the preceding title shader.
    pub(crate) fn end_pipeline_meter(&self) {
        let prev = crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed));
        self.end_meter_deferred(prev);
    }

    pub(super) fn record_pipeline_use(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = pipelines.get_mut(name) {
            *count = count.saturating_add(1);
        } else {
            pipelines.insert(name.to_owned(), 1);
        }
    }

    /// Notes a pipeline the list binds; called where it is bound.
    pub(crate) fn used_pipeline(&self, name: &str) {
        self.record_pipeline_use(name);
        if crate::cardmeter::pipelines() {
            // The pipeline before it ends here on the card's clock.
            self.end_pipeline_meter();
            self.pipeline_meter.store(crate::cardmeter::begin_named(&self.list, name).raw(), Ordering::Relaxed);
        }
    }

    /// Notes another draw or dispatch with the already-bound pipeline (only
    /// called when `crate::cardmeter::on()` is true) so `cardmeter::name_of`
    /// ranks a list's heaviest pipelines by draw/dispatch count.
    pub(crate) fn used_pipeline_again(&self, name: &str) {
        self.record_pipeline_use(name);
    }

    pub(super) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Prepares scoped pre-copy buffer barriers for one GPU `CopyBufferRegion`
    /// and registers any post-copy destination buffer in the open batch.
    pub(super) fn begin_gpu_copy(
        &self,
        host: &Host,
        src: Option<(&ID3D12Resource, u64, u64)>,
        dst: Option<(&ID3D12Resource, u64, u64)>,
        post_general: Option<&ID3D12Resource>,
        post_cbv: Option<&ID3D12Resource>,
    ) {
        use crate::gpu_copy::{BARRIER_STATS, PreBarrierKind};
        let src_arg = src.map(|(r, off, end)| (r.as_raw() as usize, off, end));
        let dst_arg = dst.map(|(r, off, end)| (r.as_raw() as usize, off, end));
        let post_g_key = post_general.map(|r| r.as_raw() as usize);
        let post_c_key = post_cbv.map(|r| r.as_raw() as usize);
        let plan = {
            let mut state = self.copy_barriers.lock().unwrap_or_else(|e| e.into_inner());
            let plan = state.batch.prepare_copy(src_arg, dst_arg, post_g_key, post_c_key);
            if let (Some(k), Some(r)) = (post_g_key, post_general) {
                state.post_resources.entry(k).or_insert_with(|| r.clone());
            }
            if let (Some(k), Some(r)) = (post_c_key, post_cbv) {
                state.post_resources.entry(k).or_insert_with(|| r.clone());
            }
            plan
        };
        self.copy_batch_open.store(true, Ordering::Relaxed);
        if plan.is_empty() {
            BARRIER_STATS[3].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let mut barriers = Vec::with_capacity(2);
        let mut shading_bufs = 0u64;
        let mut c2c_bufs = 0u64;
        if let (Some(kind), Some((res, _, _))) = (plan.src_barrier, src) {
            match kind {
                PreBarrierKind::FromShadingRead => {
                    barriers.push(buffer_barrier(
                        res,
                        COPY_WRITER_SYNC,
                        D3D12_BARRIER_SYNC_COPY,
                        COPY_WRITER_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ));
                    shading_bufs += 1;
                }
                PreBarrierKind::FromReadersWrite => {
                    barriers.push(buffer_barrier(
                        res,
                        COPY_READER_SYNC,
                        D3D12_BARRIER_SYNC_COPY,
                        COPY_WRITER_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ));
                    shading_bufs += 1;
                }
                PreBarrierKind::CopyToCopy => {
                    barriers.push(buffer_barrier(
                        res,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_BARRIER_ACCESS_COPY_SOURCE,
                    ));
                    c2c_bufs += 1;
                }
            }
        }
        if let (Some(kind), Some((res, _, _))) = (plan.dst_barrier, dst) {
            match kind {
                PreBarrierKind::FromReadersWrite | PreBarrierKind::FromShadingRead => {
                    barriers.push(buffer_barrier(
                        res,
                        COPY_READER_SYNC,
                        D3D12_BARRIER_SYNC_COPY,
                        COPY_READER_ACCESS,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                    ));
                    shading_bufs += 1;
                }
                PreBarrierKind::CopyToCopy => {
                    barriers.push(buffer_barrier(
                        res,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_SYNC_COPY,
                        D3D12_BARRIER_ACCESS_COPY_DEST,
                        D3D12_BARRIER_ACCESS(
                            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0,
                        ),
                    ));
                    c2c_bufs += 1;
                }
            }
        }
        // SAFETY: `self.list` is open; `src`/`dst` are live references for this call.
        unsafe { emit_buffer_barriers(host, &self.list, &barriers) };
        BARRIER_STATS[0].fetch_add(1, Ordering::Relaxed);
        BARRIER_STATS[1].fetch_add(shading_bufs, Ordering::Relaxed);
        BARRIER_STATS[2].fetch_add(c2c_bufs, Ordering::Relaxed);
    }

    /// Syncs any cross-list mirror slots that a shader UAV write on this list
    /// retired mid-recording so parallel-recorded lists pointing at them see
    /// post-UAV bytes before this list closes.
    pub(super) fn flush_uav_mirror_syncs(&self) {
        let syncs = {
            let mut guard = self.uav_mirror_syncs.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_empty() {
                return;
            }
            std::mem::take(&mut *guard)
        };
        let (Some(host), Some(mirror_buf)) = (host(), aligned_mirror_buffer()) else {
            return;
        };
        for (shadow, slot) in syncs {
            let src_off = shadow.offset(slot.dst as u64);
            let len_u64 = slot.len as u64;
            self.keep(&shadow.buffer);
            // SAFETY: open command list; live buffers; offsets in bounds.
            unsafe {
                self.begin_gpu_copy(
                    host,
                    Some((&shadow.buffer, src_off, src_off + len_u64)),
                    Some((&mirror_buf, slot.pool_off, slot.pool_off + len_u64)),
                    None,
                    Some(&mirror_buf),
                );
                self.list.CopyBufferRegion(
                    &mirror_buf,
                    slot.pool_off,
                    &shadow.buffer,
                    src_off,
                    len_u64,
                );
            }
        }
    }

    pub(super) fn invalidate_cbv_cache_range(&self, from: usize, to: usize) {
        if crate::gpu_copy::cbv_cache_mode().uses_list_cache() {
            self.cbv_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .cache
                .invalidate_range(from, to);
        }
    }

    /// Emits producer-side cross-list aligned mirror updates inside the open
    /// copy batch right after a real `HostList::gpu_copy`.
    pub(super) fn emit_mirror_updates(
        &self,
        host: &Host,
        to_id: u64,
        dst: usize,
        len: usize,
        copy_src: &ID3D12Resource,
        copy_src_base_off: u64,
    ) {
        let Some((mirror_buf, updates)) = aligned_mirror_on_gpu_copy(host, to_id, dst, len) else {
            return;
        };
        for u in &updates {
            // SAFETY: open command list; `copy_src` is already in COPY_SOURCE
            // from the primary copy in this batch; `mirror_buf` lives globally.
            unsafe {
                self.begin_gpu_copy(
                    host,
                    None,
                    Some((&mirror_buf, u.pool_off, u.pool_off + u.len)),
                    None,
                    Some(&mirror_buf),
                );
                self.list.CopyBufferRegion(
                    &mirror_buf,
                    u.pool_off,
                    copy_src,
                    copy_src_base_off + u.src_delta,
                    u.len,
                );
            }
        }
        crate::gpu_copy::CBV_CACHE_STATS[4].fetch_add(updates.len() as u64, Ordering::Relaxed);
    }
}
