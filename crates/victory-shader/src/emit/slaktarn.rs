//! Opt-in lowering ports from Slaktarn700/SlaktarnVI (a squashed fork of
//! avatarmanz/VIctory-7900XTX), kept apart from `lower.rs` so they merge
//! easily. Both switches are off by default and join the shader cache key
//! (`build.rs` lists every `VICTORY_*` the translator reads).
//!
//! - `VICTORY_NAN_GUARD=1` (Neptune 25fbf69, via Scarlett and SlaktarnVI): a
//!   pixel program's float colour export is tested for NaN and infinity; NaN
//!   becomes 0 and an infinity +-65504 (the largest half), so a blend or a
//!   later pass does not spread it.
//! - `VICTORY_LIMIT_EXITS=1` (SlaktarnVI): a loop jumped back to without a
//!   test stops at its iteration limit through an exit branch every iteration
//!   passes, not through a return from inside the loop.

use std::collections::HashSet;

use super::{Bin, Lower, Tag, V, pred};
use crate::structure::LaneExit;

/// `VICTORY_NAN_GUARD=1`: see the module notes. Off by default.
fn nan_guard_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_NAN_GUARD.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_GUARD").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`nan_guard_on`], for its thread only.
    pub(in super::super) static TEST_NAN_GUARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_LIMIT_EXITS=1`: whether a loop jumped back to without a test stops at its
/// iteration limit through an exit branch every iteration passes rather than through a
/// return from inside the loop (off: the return, as before). Lowered by the host compiler,
/// that return made every value the code after the loop might read live around the whole
/// loop, on every path: in SlaktarnVI's measurement (RADV) compute 5cf00dc39042edaf needed
/// 374 VGPRs (124 spilled, 9.7 KB of scratch, 5 waves a SIMD) where the console has 87;
/// through its own exit 144 (none spilled, 10 waves).
pub(super) fn limit_exits() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LIMIT_EXITS.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIMIT_EXITS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`limit_exits`], for its thread only.
    pub(in super::super) static TEST_LIMIT_EXITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

impl Lower<'_> {
    /// `f`, a float colour export, with NaN made 0 and infinity +-65504 under
    /// `VICTORY_NAN_GUARD=1`; else `f` as it is.
    pub(super) fn nan_guard(&mut self, f: V) -> V {
        if !nan_guard_on() {
            return f;
        }
        let c = self.cur;
        let bits = self.as_int(f);
        let mag = self.s.m.i32(0x7FFF_FFFF);
        let abs = self.s.m.bin(c, Bin::And, bits, mag);
        let inf_bits = self.s.m.i32(0x7F80_0000);
        let nan = self.s.m.cmp(c, pred::IUGT, abs, inf_bits);
        let inf = self.s.m.cmp(c, pred::EQ, abs, inf_bits);
        let sign_bit = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, bits, sign_bit);
        let big = self.s.m.i32(65504f32.to_bits());
        let big = self.s.m.bin(c, Bin::Or, sign, big);
        let zero = self.s.m.i32(0);
        let r = self.s.m.select(c, inf, big, bits);
        let r = self.s.m.select(c, nan, zero, r);
        self.as_float(r)
    }

    /// A back edge to header `to` adds one to its count, with no test
    /// ([`Self::find_forced_exits`] keeps the limit at an exit instead).
    pub(super) fn count_up(&mut self, to: usize) -> V {
        let c = self.cur;
        let (phi, _) = self.counters[&to];
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, phi, one);
        self.s.m.tag(phi, Tag::Counter);
        self.s.m.tag(next, Tag::Counter);
        self.counters.get_mut(&to).expect("header").1.push((next, c));
        next
    }

    /// For a branch of IR block `b` that [`Self::find_forced_exits`] chose,
    /// `cond` (the branch's own, `taken` when true) widened so a lane past its
    /// loop's limit leaves through `out`.
    pub(super) fn forced_exit(&mut self, b: usize, cond: V, taken: usize) -> Option<V> {
        let (header, out) = self.forced_exits.get(&b).copied()?;
        let (count, _) = self.counters[&header];
        let limit = self.s.m.i32(self.stage_loop_limit());
        let p = if out == taken { pred::IUGE } else { pred::IULT };
        let past = self.s.m.cmp(self.cur, p, count, limit);
        self.s.m.tag(past, Tag::Counter);
        let op = if out == taken { Bin::Or } else { Bin::And };
        Some(self.s.m.bin(self.cur, op, cond, past))
    }

    /// The loops jumped back to without a test (their latch ends in a jump to the header)
    /// whose limit can be kept at an exit branch instead of a return ([`limit_exits`]): the
    /// latest branch on the dominator path from the latch up to the header that leaves the
    /// loop one way and stays in it the other. Every iteration passes it, so a lane past the
    /// limit leaves there at the latest one iteration later, through an exit the loop has.
    pub(super) fn find_forced_exits(&mut self, order: &[usize]) {
        let p = self.x.p;
        let st = self.x.st;
        let idom = crate::ir::idoms(&p.blocks, order, &self.rpo);
        let reached = |s: &Self, q: usize| s.block[q].is_some() && s.rpo[q] != usize::MAX;
        let mut headers: Vec<usize> = self.counters.keys().copied().collect();
        headers.sort_by_key(|&h| self.rpo[h]);
        for h in headers {
            let latches: Vec<usize> = p.blocks[h]
                .preds
                .iter()
                .copied()
                .filter(|&q| reached(self, q) && self.rpo[h] <= self.rpo[q])
                .collect();
            let [latch] = latches[..] else { continue };
            if !matches!(st.exits[latch], LaneExit::Jump(t) if t == h) {
                continue;
            }
            // The natural loop of the back edge.
            let mut body = HashSet::from([h]);
            let mut stack = vec![latch];
            while let Some(x) = stack.pop() {
                if reached(self, x) && body.insert(x) {
                    stack.extend(p.blocks[x].preds.iter().copied());
                }
            }
            let back = |s: &Self, from: usize, to: usize| {
                s.counters.contains_key(&to) && s.rpo[to] <= s.rpo[from]
            };
            let mut d = latch;
            loop {
                if let LaneExit::Branch {
                    taken, not_taken, ..
                } = st.exits[d]
                    && body.contains(&taken) != body.contains(&not_taken)
                    && !back(self, d, taken)
                    && !back(self, d, not_taken)
                    && !st.wide.contains(&d)
                    && !self.forced_exits.contains_key(&d)
                {
                    let out = if body.contains(&taken) {
                        not_taken
                    } else {
                        taken
                    };
                    self.forced_exits.insert(d, (h, out));
                    self.counted_only.insert(h);
                    break;
                }
                if d == h || idom[d] == usize::MAX || idom[d] == d {
                    break;
                }
                d = idom[d];
            }
        }
    }
}
