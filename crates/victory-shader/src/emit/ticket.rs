//! `VICTORY_THREAD_TICKET=1`: console threads of a 2-D or 3-D compute group of several host
//! waves taken from a group counter.
//!
//! With console lanes, `thread_id` relabels a thread so that its host lane is its console lane:
//! the wave's first flat id rounded down to the wave size, plus the host lane. That is a
//! bijection only while each host wave holds a wave-aligned run of flat ids. NVIDIA fills 2-D
//! groups from 16 x 2 tiles, so in a 32 x 2 group both host waves round to the same base and
//! console threads are given twice or not at all (fxceless issue #1243). Here each host wave
//! takes its console threads from an LDS counter instead, as the halves form (`wave_base`)
//! already does, and each lane is placed by its rank among the wave's active lanes.
//!
//! Port of VIctory-NVIDIA 854f57ff and its test 2dc3df1c (regiumlepidi, from Vice-Tay c125c0c).
//! Upstream has it on by default for every group of several host waves and also moves the
//! halves form to ranks; here it is opt-in, limited to groups that are not one row (a 1-D
//! group's waves are runs of flat ids on every host we know of), and leaves the halves form
//! as it was. The switch is part of the shader cache key (`VICTORY_SHADER_SWITCHES`).

use super::{Attr, Bin, Lower, Rmw, V, flags, pred};

/// Whether programs with console lanes in 2-D or 3-D groups of several host waves take their
/// console threads from a group counter. Read once.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_TICKET.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_TICKET").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's `VICTORY_THREAD_TICKET`, for its thread only.
    pub(in crate::emit) static TEST_TICKET: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether a group of `threads` in host waves of `wave` lanes takes the counter: more than one
/// host wave, and more than one row.
pub(super) fn wanted(threads: [u32; 3], wave: u32) -> bool {
    let group: u32 = threads.iter().product();
    group > wave && threads[1] * threads[2] > 1
}

impl<'a> Lower<'a> {
    /// With `ticket`: the first console thread of this host wave, and this lane's rank among
    /// the wave's active lanes. Every thread zeroes the counter, the group meets, and each
    /// wave's first active lane adds the wave size if the wave is full (the low 16 bits) or
    /// its count of lanes shifted up 16 if it is not (a partial last wave, placed after every
    /// full one). Branch-free, in the entry block, which every thread runs.
    pub(super) fn ticket_base(&mut self) -> Option<(V, V)> {
        let slot = self.ticket?;
        if let (Some(base), Some(rank)) = (self.wave_base, self.wave_rank) {
            return Some((base, rank));
        }
        let (e, i32t) = (self.s.entry, self.s.t.i32);
        let w = self.s.wave_size.unwrap_or(32);
        let group: u32 = self.s.threads.map_or(w, |t| t.iter().product());
        let lds = self.s.lds();
        let k = self.s.m.i32(slot);
        let ptr = self.s.m.element(e, lds, k);
        let zero = self.s.m.i32(0);
        self.s.m.store(e, ptr, zero);
        self.group_sync(e);
        let one = self.s.m.i32(1);
        let (sum, unsigned) = (self.s.m.i8(0), self.s.m.i8(1));
        let count = self.s.op(e, "waveActiveOp.i32", Attr::NoUnwind, i32t, 119, &[one, sum, unsigned]);
        let rank = self.s.op(e, "wavePrefixOp.i32", Attr::NoUnwind, i32t, 121, &[one, sum, unsigned]);
        let kw = self.s.m.i32(w);
        let full = self.s.m.cmp(e, pred::EQ, count, kw);
        let first = self.s.m.cmp(e, pred::EQ, rank, zero);
        let sixteen = self.s.m.i32(16);
        let high = self.s.m.bin(e, Bin::Shl, count, sixteen);
        let take = self.s.m.select(e, full, kw, high);
        let add = self.s.m.select(e, first, take, zero);
        let ptr = self.s.m.element(e, lds, k);
        let old = self.s.m.atomic(e, Rmw::Add, ptr, add);
        let found = self.s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        let low_mask = self.s.m.i32(0xffff);
        let low = self.s.m.bin(e, Bin::And, found, low_mask);
        let past = self.s.m.bin(e, Bin::LShr, found, sixteen);
        let blocks = self.s.m.i32(group / w * w);
        let tail = self.s.m.bin(e, Bin::Add, blocks, past);
        let base = self.s.m.select(e, full, low, tail);
        // (the counter is past the program's LDS: no meeting needed before the program uses it)
        self.s.flags |= flags::WAVE_OPS;
        self.wave_base = Some(base);
        self.wave_rank = Some(rank);
        Some((base, rank))
    }
}
