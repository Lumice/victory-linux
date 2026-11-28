//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//!
//! Which passes run is `emit::shader_opt()` (`VICTORY_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, Inst, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand,
    pred, successors,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle annotated as a rasterizer-ordered view.
    pub rovs: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// A 64-bit float, as a result or an operand.
    pub doubles: bool,
    /// A native 16-bit type (`half` or `i16`), as a result or an operand.
    pub native_16bit: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..4 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
            if super::super::shader_code_table() {
                self.trim_constant_tables();
            }
        }
    }

    /// `VICTORY_SHADER_ONE_LATCH=1` (`emit::shader_one_latch`): every loop
    /// header that two or more blocks branch back to gets one latch block of
    /// its own. Those blocks branch to the latch instead, the latch joins
    /// the values they bring (one phi per phi of the header) and branches
    /// back. Returns how many latches it made.
    ///
    /// The console's compiler closes a loop from several places (a nested
    /// loop's exits that go round the outer loop again, `continue`s); the
    /// lowering keeps the console's control flow, so such a header has as
    /// many back edges. DXC never emits that (LLVM's loop form has one
    /// latch), and the CFG structuriser in dxil-spirv assumes it does
    /// ("For now, only support one back edge. DXIL seems to obey this."):
    /// past the assertion, its dominator walks recurse without end. On the
    /// D3D12 path that is vkd3d-proton's compile of the pipeline, which then
    /// never returns (the RT shadow tracers a1b20bc47e3c9597,
    /// e8c962358d862e3f, 559d9f0184e15fe3 and CS_Prop_BatchNoCull
    /// fdd56d97a806bcca, 2026-11-28).
    ///
    /// Exact: a block between the old latches and the header that only
    /// joins and branches changes no value and no effect.
    pub(crate) fn one_latch_per_header(&mut self) -> usize {
        let n = self.blocks.len();
        if n == 0 {
            return 0;
        }
        // Depth-first from the entry: an edge into a block still on the walk
        // is a back edge (for a reducible graph, an edge to a dominator).
        let mut state = vec![0u8; n];
        let mut back: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(self.blocks[b].term).get(k) {
                Some(&s) => match state[s] {
                    0 => {
                        state[s] = 1;
                        stack.push((s, 0));
                    }
                    1 => {
                        if !back[s].contains(&b) {
                            back[s].push(b);
                        }
                    }
                    _ => {}
                },
                None => {
                    state[b] = 2;
                    stack.pop();
                }
            }
        }
        let mut made = 0;
        for h in 0..n {
            if back[h].len() < 2 {
                continue;
            }
            let sources = std::mem::take(&mut back[h]);
            let latch = self.new_block();
            for &u in &sources {
                let retarget = |t: usize| if t == h { latch } else { t };
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(retarget(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, retarget(t), retarget(f))),
                    other => other,
                };
            }
            for k in 0..self.blocks[h].phis.len() {
                let p = self.blocks[h].phis[k] as usize;
                let ty = self.insts[p].ty;
                let Op::Phi(incoming) = &mut self.insts[p].op else {
                    continue;
                };
                let (round, rest): (Vec<_>, Vec<_>) =
                    incoming.drain(..).partition(|&(_, from)| sources.contains(&from));
                *incoming = rest;
                let joined = self.insts.len() as u32;
                self.insts.push(Inst {
                    ty,
                    op: Op::Phi(round),
                });
                self.blocks[latch].phis.push(joined);
                if let Op::Phi(incoming) = &mut self.insts[p].op {
                    incoming.push((V::Inst(joined), latch));
                }
                if let Some(&tag) = self.tags.get(&(p as u32)) {
                    self.tags.insert(joined, tag);
                }
            }
            self.blocks[latch].term = Some(Term::Br(h));
            self.kept_latches.push(latch);
            back[h] = vec![latch];
            made += 1;
        }
        // A block that branches back to two headers (the latch of an inner
        // loop and of the loop around it at once) is the other case the
        // structuriser does not take: every back edge but its first gets a
        // block of its own, which the header's joins now name instead.
        let mut targets: Vec<Vec<usize>> = vec![Vec::new(); self.blocks.len()];
        for h in 0..n {
            for &u in &back[h] {
                targets[u].push(h);
            }
        }
        for u in 0..targets.len() {
            for &h in targets[u].iter().skip(1) {
                let own = self.new_block();
                let retarget = |t: usize| if t == h { own } else { t };
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(retarget(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, retarget(t), retarget(f))),
                    other => other,
                };
                for k in 0..self.blocks[h].phis.len() {
                    let p = self.blocks[h].phis[k] as usize;
                    if let Op::Phi(incoming) = &mut self.insts[p].op {
                        for x in incoming.iter_mut().filter(|x| x.1 == u) {
                            x.1 = own;
                        }
                    }
                }
                self.blocks[own].term = Some(Term::Br(h));
                self.kept_latches.push(own);
                made += 1;
            }
        }
        made
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Safe float simplifications when fast-math bits permit and
                // RDNA2 `MODE.IEEE == 0` (`!strict_float`).
                if self.types[ty.0 as usize] == TypeDef::Float {
                    let fast_bits = if self.strict_float {
                        0
                    } else {
                        super::super::shader_fast_bits()
                    };
                    let nsz = fast_bits & (1 | 8) != 0;
                    let arcp = fast_bits & (1 | 16) != 0;
                    let fa = self.float_value(a);
                    let fb = self.float_value(b);
                    let is_zero = |bits: Option<u32>| bits.is_some_and(|b| (b & 0x7FFF_FFFF) == 0);
                    let is_one = |bits: Option<u32>| bits == Some(0x3F80_0000);
                    if nsz {
                        match op {
                            Bin::Add if is_zero(fb) => return Some(a),
                            Bin::Add if is_zero(fa) => return Some(b),
                            Bin::Sub if is_zero(fb) => return Some(a),
                            Bin::Mul if is_one(fb) => return Some(a),
                            Bin::Mul if is_one(fa) => return Some(b),
                            Bin::SDiv if is_one(fb) => return Some(a),
                            _ => {}
                        }
                    }
                    if arcp
                        && op == Bin::SDiv
                        && let Some(kb) = fb
                    {
                        let k = f32::from_bits(kb);
                        if k.is_normal() {
                            let rcp = 1.0f32 / k;
                            if rcp.is_normal() {
                                let rk = self.f32(rcp.to_bits());
                                self.insts[i as usize].op = Op::Bin(Bin::Mul, a, rk);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                    return None;
                }
                if self.types[ty.0 as usize] == TypeDef::Half {
                    let fast_bits = if self.strict_float {
                        0
                    } else {
                        super::super::shader_fast_bits()
                    };
                    let nsz = fast_bits & (1 | 8) != 0;
                    if nsz {
                        let ha = self.half_value(a);
                        let hb = self.half_value(b);
                        let is_zero = |bits: Option<u16>| bits.is_some_and(|b| (b & 0x7FFF) == 0);
                        let is_one = |bits: Option<u16>| bits == Some(0x3C00);
                        match op {
                            Bin::Add if is_zero(hb) => return Some(a),
                            Bin::Add if is_zero(ha) => return Some(b),
                            Bin::Sub if is_zero(hb) => return Some(a),
                            Bin::Mul if is_one(hb) => return Some(a),
                            Bin::Mul if is_one(ha) => return Some(b),
                            Bin::SDiv if is_one(hb) => return Some(a),
                            _ => {}
                        }
                    }
                    return None;
                }
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    _ => None,
                }
                .or_else(|| {
                    if !super::super::shader_code_table() || op != Bin::Sub {
                        return None;
                    }
                    let kb = kb?;
                    let V::Inst(ai) = a else { return None };
                    let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op else {
                        return None;
                    };
                    let (base, ky) = if let Some((_, k)) = self.int_k(y) {
                        (x, k)
                    } else if let Some((_, k)) = self.int_k(x) {
                        (y, k)
                    } else {
                        return None;
                    };
                    if ky == kb {
                        return Some(base);
                    }
                    let (new_op, d) = if ky > kb {
                        (Bin::Add, ky - kb)
                    } else {
                        (Bin::Sub, kb - ky)
                    };
                    let dk = self.k(ty, bits, d);
                    self.insts[i as usize].op = Op::Bin(new_op, base, dk);
                    *changed = true;
                    None
                })
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (x, y) = match (&self.consts[x as usize].1, &self.consts[y as usize].1) {
                    (Const::Float(x), Const::Float(y)) => (f32::from_bits(*x), f32::from_bits(*y)),
                    (Const::Half(x), Const::Half(y)) => (
                        f32::from_bits(Self::f16_to_f32_bits(*x)),
                        f32::from_bits(Self::f16_to_f32_bits(*y)),
                    ),
                    _ => return None,
                };
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                let mut inner = false;
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t).is_some_and(|k| k.1 == 1)
                    && self.int_k(f).is_some_and(|k| k.1 == 0)
                {
                    return Some(c);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Half(bits) if self.int_bits(ty) == Some(16) => {
                                Some(self.int_const(ty, i64::from(bits as i16)))
                            }
                            _ => None,
                        }
                    }
                    Cast::FpExt => {
                        let V::Const(c) = x else { return None };
                        match self.consts[c as usize].1 {
                            Const::Half(bits)
                                if matches!(self.types[ty.0 as usize], TypeDef::Float) =>
                            {
                                Some(self.f32(Self::f16_to_f32_bits(bits)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Load(ptr) if super::super::shader_code_table() => {
                let V::Inst(gi) = ptr else { return None };
                let Op::Gep(_, V::Global(g), ref idx) = self.insts[gi as usize].op else {
                    return None;
                };
                if idx.len() != 2 || self.int_k(idx[0]) != Some((32, 0)) {
                    return None;
                }
                let (_, k) = self.int_k(idx[1])?;
                let init_c = self.globals[g as usize].init?;
                let Const::Aggregate(ref elems) = self.consts[init_c as usize].1 else {
                    return None;
                };
                elems.get(k as usize).map(|&c| V::Const(c))
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => Key::Cmp(*p, *a, *b),
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => Key::Call(*f, args.clone()),
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`] and [`LOADS`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                if passes & REUSE != 0
                    && class == Effect::Pure
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        if super::super::shader_wide_sbuf() != 0 {
            self.narrow_raw_loads(&live);
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Shrinks address-space-0 constant tables (`VICTORY_SHADER_CODE_TABLE=1`)
    /// to the actually referenced dword subrange(s), drops redundant upper-bound
    /// clamps when every load's index is provably in bounds, and splits widely
    /// separated disjoint clusters (> 64 dwords apart) into separate small tables.
    fn trim_constant_tables(&mut self) {
        let reached = self.reached();
        // Collect candidate address-space-0 constant `[N x i32]` globals.
        let i32t = self.int(32);
        let candidates: Vec<(u32, u32, Vec<u32>)> = self
            .globals
            .iter()
            .enumerate()
            .filter_map(|(gi, g)| {
                if g.space != 0 {
                    return None;
                }
                let init_c = g.init?;
                let TypeDef::Array(n, elem_ty) = self.types[g.ty.0 as usize] else {
                    return None;
                };
                if elem_ty != i32t || n == 0 {
                    return None;
                }
                let Const::Aggregate(elems) = &self.consts[init_c as usize].1 else {
                    return None;
                };
                if elems.len() != n as usize {
                    return None;
                }
                Some((gi as u32, init_c, elems.clone()))
            })
            .collect();
        if candidates.is_empty() {
            return;
        }

        // Sound unsigned interval `(lo, hi, possible_ones)` memoized per SSA value.
        let mut range_memo: HashMap<V, (u32, u32, u32)> = HashMap::new();
        let mut visiting: std::collections::HashSet<u32> = std::collections::HashSet::new();

        #[derive(Clone, Copy)]
        struct GepUse {
            block: usize,
            gep: u32,
            raw: V,
            clamped: bool,
            lo: u32,
            hi: u32,
            needs_clamp: bool,
        }

        let mut any_changed = false;
        let mut next_split_id = 1u32;

        for (gi, init_c, elems) in candidates {
            let n = elems.len() as u32;
            // Verify every live reference to `V::Global(gi)` is a 2-index GEP `[0, idx]`.
            let mut uses: Vec<(usize, u32, V)> = Vec::new();
            let mut safe = true;
            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b] {
                    continue;
                }
                for &i in blk.phis.iter().chain(&blk.body) {
                    let mut touches_g = false;
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if v == V::Global(gi) {
                            touches_g = true;
                        }
                    });
                    if !touches_g {
                        continue;
                    }
                    match &self.insts[i as usize].op {
                        Op::Gep(_, p, idx)
                            if *p == V::Global(gi)
                                && idx.len() == 2
                                && self.int_k(idx[0]) == Some((32, 0)) =>
                        {
                            uses.push((b, i, idx[1]));
                        }
                        _ => {
                            safe = false;
                            break;
                        }
                    }
                }
                if !safe {
                    break;
                }
            }
            if !safe || uses.is_empty() {
                continue;
            }
            // Also check metadata does not reference this global.
            if self
                .mds
                .iter()
                .any(|m| matches!(m, MdDef::Value(_, V::Global(g)) if *g == gi))
            {
                continue;
            }

            // Dedup trailing identical dwords for unbounded/OOB accesses.
            let last_c = elems[n as usize - 1];
            let mut dedup_end = n;
            while dedup_end > 1 && elems[dedup_end as usize - 2] == last_c {
                dedup_end -= 1;
            }

            let mut parsed: Vec<GepUse> = Vec::with_capacity(uses.len());
            let mut all_safe = true;
            for (block, gep, idx_v) in uses {
                // Unwrap `select (icmp ugt raw, N-1), N-1, raw` emitted by `code_dword`.
                let (raw, clamped) = if let V::Inst(si) = idx_v
                    && let Op::Select(V::Inst(ci), t, f) = self.insts[si as usize].op
                    && self.int_k(t) == Some((32, u64::from(n - 1)))
                    && let Op::Cmp(pred::IUGT, lhs, rhs) = self.insts[ci as usize].op
                    && lhs == f
                    && self.int_k(rhs) == Some((32, u64::from(n - 1)))
                {
                    (f, true)
                } else {
                    (idx_v, false)
                };
                let (rlo, rhi, _) = self.u32_range(raw, &mut range_memo, &mut visiting);
                if clamped {
                    if rhi < n {
                        parsed.push(GepUse {
                            block,
                            gep,
                            raw,
                            clamped: true,
                            lo: rlo,
                            hi: rhi,
                            needs_clamp: false,
                        });
                    } else {
                        parsed.push(GepUse {
                            block,
                            gep,
                            raw,
                            clamped: true,
                            lo: rlo.min(dedup_end - 1),
                            hi: dedup_end - 1,
                            needs_clamp: true,
                        });
                    }
                } else if rhi < n {
                    parsed.push(GepUse {
                        block,
                        gep,
                        raw,
                        clamped: false,
                        lo: rlo,
                        hi: rhi,
                        needs_clamp: false,
                    });
                } else {
                    // Unclamped dynamic GEP with unproven upper bound: leave untouched.
                    all_safe = false;
                    break;
                }
            }
            if !all_safe {
                continue;
            }

            // Cluster `[lo, hi]` intervals, merging overlapping or nearby (<= 64 dwords) ranges.
            const MAX_GAP: u32 = 64;
            let mut order: Vec<usize> = (0..parsed.len()).collect();
            order.sort_by_key(|&k| (parsed[k].lo, parsed[k].hi));
            // Clusters: (lo, hi, member_indices)
            let mut clusters: Vec<(u32, u32, Vec<usize>)> = Vec::new();
            for k in order {
                let u = parsed[k];
                if let Some(last) = clusters.last_mut()
                    && u.lo <= last.1.saturating_add(MAX_GAP + 1)
                {
                    last.1 = last.1.max(u.hi);
                    last.2.push(k);
                } else {
                    clusters.push((u.lo, u.hi, vec![k]));
                }
            }

            let drops_clamp = parsed.iter().any(|u| u.clamped && !u.needs_clamp);
            let shrinks = clusters.len() > 1
                || clusters[0].0 > 0
                || clusters[0].1 + 1 < n;
            if !shrinks && !drops_clamp {
                continue;
            }
            any_changed = true;

            // Check whether `init_c` is referenced only by `self.globals[gi]`.
            let init_shared = self
                .globals
                .iter()
                .enumerate()
                .any(|(oj, og)| oj != gi as usize && og.init == Some(init_c))
                || self.blocks.iter().enumerate().any(|(b, blk)| {
                    reached[b]
                        && blk.phis.iter().chain(&blk.body).any(|&i| {
                            let mut hit = false;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if v == V::Const(init_c) {
                                    hit = true;
                                }
                            });
                            hit
                        })
                })
                || self
                    .mds
                    .iter()
                    .any(|m| matches!(m, MdDef::Value(_, V::Const(c)) if *c == init_c));

            let zero = self.i32(0);
            for (ci, (clo, chi, members)) in clusters.into_iter().enumerate() {
                let new_len = chi - clo + 1;
                let new_arr_ty = self.array(new_len, i32t);
                let new_elems: Vec<u32> = elems[clo as usize..=chi as usize].to_vec();
                let target_g = if ci == 0 {
                    let new_ptr_ty = self.ptr_in(new_arr_ty, 0);
                    let new_init_id = if !init_shared {
                        let old_key = self.consts[init_c as usize].clone();
                        self.const_ids.remove(&old_key);
                        let new_val = (new_arr_ty, Const::Aggregate(new_elems));
                        self.consts[init_c as usize] = new_val.clone();
                        self.const_ids.insert(new_val, init_c);
                        init_c
                    } else {
                        let vs: Vec<V> = new_elems.into_iter().map(V::Const).collect();
                        let V::Const(id) = self.aggregate(new_arr_ty, &vs) else {
                            unreachable!()
                        };
                        id
                    };
                    self.globals[gi as usize].ty = new_arr_ty;
                    self.globals[gi as usize].ptr = new_ptr_ty;
                    self.globals[gi as usize].init = Some(new_init_id);
                    V::Global(gi)
                } else {
                    let vs: Vec<V> = new_elems.into_iter().map(V::Const).collect();
                    let init_v = self.aggregate(new_arr_ty, &vs);
                    let name = format!("code.{next_split_id}");
                    next_split_id += 1;
                    self.constant_global_unnamed(&name, init_v)
                };

                for k in members {
                    let u = parsed[k];
                    let mut prefix: Vec<u32> = Vec::new();
                    let mut idx = u.raw;
                    if clo > 0 {
                        let shift_k = self.i32(clo);
                        let sub_id = self.push_detached(i32t, Op::Bin(Bin::Sub, idx, shift_k));
                        prefix.push(sub_id);
                        idx = V::Inst(sub_id);
                    }
                    if u.needs_clamp {
                        let last_k = self.i32(new_len - 1);
                        let i1t = self.int(1);
                        let cmp_id = self.push_detached(i1t, Op::Cmp(pred::IUGT, idx, last_k));
                        let sel_id = self.push_detached(
                            i32t,
                            Op::Select(V::Inst(cmp_id), last_k, idx),
                        );
                        prefix.push(cmp_id);
                        prefix.push(sel_id);
                        idx = V::Inst(sel_id);
                    }
                    if !prefix.is_empty() {
                        let body = &mut self.blocks[u.block].body;
                        if let Some(pos) = body.iter().position(|&id| id == u.gep) {
                            body.splice(pos..pos, prefix);
                        }
                    }
                    self.insts[u.gep as usize].op = Op::Gep(new_arr_ty, target_g, vec![zero, idx]);
                }
            }
        }

        if any_changed {
            self.drop_dead();
        }
    }

    fn push_detached(&mut self, ty: Ty, op: Op) -> u32 {
        let i = self.insts.len() as u32;
        self.insts.push(super::Inst { ty, op });
        i
    }

    /// Sound unsigned interval `(lo, hi, possible_ones)` for a 32-bit integer
    /// SSA value `v`, guaranteeing `lo <= v <= hi` and `(v & !possible_ones) == 0`.
    fn u32_range(
        &self,
        v: V,
        memo: &mut HashMap<V, (u32, u32, u32)>,
        visiting: &mut std::collections::HashSet<u32>,
    ) -> (u32, u32, u32) {
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        let full = (0u32, u32::MAX, u32::MAX);
        let mask_up_to = |hi: u32| -> u32 {
            if hi == 0 {
                0
            } else {
                u32::MAX >> hi.leading_zeros()
            }
        };
        if let Some((_, k)) = self.int_k(v) {
            let k = k as u32;
            let r = (k, k, k);
            memo.insert(v, r);
            return r;
        }
        let V::Inst(i) = v else {
            return full;
        };
        if !visiting.insert(i) {
            return full;
        }
        let r = match &self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => {
                let (_, ha, ma) = self.u32_range(*a, memo, visiting);
                let (_, hb, mb) = self.u32_range(*b, memo, visiting);
                let m = ma & mb;
                (0, ha.min(hb).min(m), m)
            }
            Op::Bin(Bin::Or, a, b) => {
                let (la, ha, ma) = self.u32_range(*a, memo, visiting);
                let (lb, hb, mb) = self.u32_range(*b, memo, visiting);
                let m = ma | mb;
                (la.max(lb), m.min(ha.saturating_add(hb)), m)
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (_, _, ma) = self.u32_range(*a, memo, visiting);
                let (_, _, mb) = self.u32_range(*b, memo, visiting);
                let m = ma | mb;
                (0, m, m)
            }
            Op::Bin(Bin::Shl, a, b) => {
                if let Some((_, s)) = self.int_k(*b)
                    && s < 32
                {
                    let s = s as u32;
                    let (la, ha, ma) = self.u32_range(*a, memo, visiting);
                    if (u64::from(ha) << s) <= u64::from(u32::MAX) {
                        (la << s, ha << s, ma << s)
                    } else {
                        (0, u32::MAX, ma << s)
                    }
                } else {
                    full
                }
            }
            Op::Bin(Bin::LShr, a, b) => {
                if let Some((_, s)) = self.int_k(*b)
                    && s < 32
                {
                    let s = s as u32;
                    let (la, ha, ma) = self.u32_range(*a, memo, visiting);
                    (la >> s, ha >> s, ma >> s)
                } else {
                    full
                }
            }
            Op::Bin(Bin::Add, a, b) => {
                let (la, ha, _) = self.u32_range(*a, memo, visiting);
                let (lb, hb, _) = self.u32_range(*b, memo, visiting);
                if u64::from(ha) + u64::from(hb) <= u64::from(u32::MAX) {
                    let hi = ha + hb;
                    (la + lb, hi, mask_up_to(hi))
                } else {
                    full
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (la, ha, _) = self.u32_range(*a, memo, visiting);
                let (lb, hb, _) = self.u32_range(*b, memo, visiting);
                if la >= hb {
                    let hi = ha - lb;
                    (la - hb, hi, mask_up_to(hi))
                } else {
                    full
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (la, ha, _) = self.u32_range(*a, memo, visiting);
                let (lb, hb, _) = self.u32_range(*b, memo, visiting);
                if u64::from(ha) * u64::from(hb) <= u64::from(u32::MAX) {
                    let hi = ha * hb;
                    (la * lb, hi, mask_up_to(hi))
                } else {
                    full
                }
            }
            Op::Bin(Bin::UDiv, a, b) => {
                let (la, ha, _) = self.u32_range(*a, memo, visiting);
                let (lb, hb, _) = self.u32_range(*b, memo, visiting);
                if let Some(hi) = ha.checked_div(lb) {
                    (la / hb.max(1), hi, mask_up_to(hi))
                } else {
                    full
                }
            }
            Op::Bin(Bin::URem, _, b) => {
                let (_, hb, _) = self.u32_range(*b, memo, visiting);
                if hb > 0 {
                    let hi = hb - 1;
                    (0, hi, mask_up_to(hi))
                } else {
                    full
                }
            }
            Op::Select(_, t, f) => {
                let (lt, ht, mt) = self.u32_range(*t, memo, visiting);
                let (lf, hf, mf) = self.u32_range(*f, memo, visiting);
                (lt.min(lf), ht.max(hf), mt | mf)
            }
            Op::Cast(Cast::ZExt, x) => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(bits) if bits > 0 && bits < 32 => {
                    let m = (1u32 << bits) - 1;
                    (0, m, m)
                }
                _ => full,
            },
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.waveReadLaneFirst.i32" && args.len() == 2 {
                    self.u32_range(args[1], memo, visiting)
                } else if name == "dx.op.binary.i32"
                    && args.len() == 3
                    && self.int_k(args[0]) == Some((32, 40))
                {
                    // UMin
                    let (la, ha, _) = self.u32_range(args[1], memo, visiting);
                    let (lb, hb, _) = self.u32_range(args[2], memo, visiting);
                    let hi = ha.min(hb);
                    (la.min(lb), hi, mask_up_to(hi))
                } else if name == "dx.op.waveGetLaneIndex" {
                    (0, 63, 63)
                } else {
                    full
                }
            }
            Op::Phi(inc) if !inc.is_empty() => {
                let mut lo = u32::MAX;
                let mut hi = 0u32;
                let mut m = 0u32;
                for &(arg, _) in inc {
                    let (la, ha, ma) = self.u32_range(arg, memo, visiting);
                    lo = lo.min(la);
                    hi = hi.max(ha);
                    m |= ma;
                }
                (lo, hi, m)
            }
            _ => full,
        };
        visiting.remove(&i);
        memo.insert(v, r);
        r
    }

    /// A live `dx.op.rawBufferLoad` whose result only live `Extract`s read,
    /// of components 0 to 3, asks for components 0 up to the highest one read
    /// and no more (its mask, argument 4). Ported from upstream `fxceless` 0a40a00a.
    fn narrow_raw_loads(&mut self, live: &[bool]) {
        let mut most: HashMap<u32, Option<u32>> = HashMap::new();
        let loads: Vec<u32> = (0..self.insts.len() as u32)
            .filter(|&i| {
                live[i as usize]
                    && matches!(&self.insts[i as usize].op, Op::Call(f, args)
                        if args.len() == 6 && self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad"))
            })
            .collect();
        if loads.is_empty() {
            return;
        }
        for &i in &loads {
            most.insert(i, Some(0));
        }
        for (i, inst) in self.insts.iter().enumerate() {
            if !live[i] {
                continue;
            }
            match &inst.op {
                Op::Extract(V::Inst(src), n) if most.contains_key(src) => {
                    let entry = most.get_mut(src).unwrap();
                    *entry = match *entry {
                        Some(m) if *n <= 3 => Some(m.max(*n)),
                        _ => None,
                    };
                }
                op => for_each_operand(op, |v| {
                    if let V::Inst(src) = v
                        && let Some(entry) = most.get_mut(&src)
                    {
                        *entry = None;
                    }
                }),
            }
        }
        for i in loads {
            let Some(Some(m)) = most.get(&i).copied() else {
                continue;
            };
            let want = (1u8 << (m + 1)) - 1;
            let Op::Call(_, args) = &self.insts[i as usize].op else {
                continue;
            };
            let V::Const(c) = args[4] else { continue };
            let Const::Int(old) = self.consts[c as usize].1 else {
                continue;
            };
            if (old as u8) & want != want || old as u8 == want {
                continue;
            }
            let mask = self.i8(want);
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[4] = mask;
            }
        }
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let double = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Double;
        let is_16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.doubles |= double(inst.ty);
                u.native_16bit |= is_16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.doubles |= double(vt);
                    u.native_16bit |= is_16(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name == "annotateHandle" {
                    u.rovs |= annotation(V::Inst(i)).is_some_and(|(kind, _)| kind & 0x2000 != 0);
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        let mut dropped_inits = Vec::new();
        self.globals.retain(|g| {
            let keep = used[old];
            if !keep && let Some(ic) = g.init {
                dropped_inits.push(ic);
            }
            old += 1;
            keep
        });
        if super::super::shader_code_table() && !dropped_inits.is_empty() {
            let i32t = self.int(32);
            for ic in dropped_inits {
                let still_used = self.globals.iter().any(|g| g.init == Some(ic))
                    || self.mds.iter().any(|m| matches!(m, MdDef::Value(_, V::Const(c)) if *c == ic))
                    || self.blocks.iter().any(|blk| {
                        blk.phis.iter().chain(&blk.body).any(|&i| {
                            let mut hit = false;
                            for_each_operand(&self.insts[i as usize].op, |v| {
                                if v == V::Const(ic) {
                                    hit = true;
                                }
                            });
                            hit
                        })
                    });
                if !still_used {
                    let old_key = self.consts[ic as usize].clone();
                    self.const_ids.remove(&old_key);
                    self.consts[ic as usize] = (i32t, Const::Undef);
                }
            }
        }
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `main` with one block and a function of each kind of effect.
    struct Kit {
        m: Module,
        b: usize,
        pure: V,
        reads: V,
        writes: V,
    }

    fn kit() -> Kit {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(fty);
        let pure = m.function("dx.op.binary.i32", fty, Some(Attr::ReadNone), false);
        let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
        let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        Kit {
            m,
            b,
            pure,
            reads,
            writes,
        }
    }

    fn body(m: &Module, b: usize) -> usize {
        m.blocks[b].body.len()
    }

    #[test]
    fn unread_results_without_effect_are_dropped() {
        let Kit {
            mut m,
            b,
            pure,
            reads,
            writes,
        } = kit();
        let (one, two) = (m.i32(1), m.i32(2));
        let used = m.call(b, reads, vec![one, two]);
        let dead = m.call(b, reads, vec![two, one]);
        let chain = m.bin(b, Bin::Add, dead, one);
        let _unread = m.call(b, pure, vec![chain, two]);
        // A store's result is unread and stays, with what it reads.
        let kept = m.bin(b, Bin::Add, used, two);
        m.call(b, writes, vec![kept, one]);
        m.terminate(b, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(body(&m, b), 3, "the load, the add and the store");
        m.write();
    }

    #[test]
    fn raw_loads_ask_only_for_the_dwords_read() {
        let mut m = Module::default();
        let (i32t, i8t, f32t, void) = (m.int(32), m.int(8), m.float(), m.void());
        let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let fty = m.func_ty(ret, vec![i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(fty);
        let load = m.function("dx.op.rawBufferLoad.f32", fty, Some(Attr::ReadOnly), false);
        let sty = m.func_ty(void, vec![f32t]);
        m.ptr(sty);
        let store = m.function("dx.op.store", sty, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let b = m.new_block();
        let (op, zero, four, all) = (m.i32(139), m.i32(0), m.i32(4), m.i8(15));
        let narrowed = m.call(b, load, vec![op, zero, zero, zero, all, four]);
        let kept = m.call(b, load, vec![op, zero, four, zero, all, four]);
        for (r, n) in [(narrowed, 0), (narrowed, 1), (kept, 0)] {
            let x = m.extract(b, r, n);
            m.call(b, store, vec![x]);
        }
        let status = m.extract(b, kept, 4);
        let as_f = m.cast(b, Cast::Bitcast, status, f32t);
        m.call(b, store, vec![as_f]);
        m.terminate(b, Term::Ret);
        crate::emit::with_shader_wide_sbuf(1, || m.optimise(DEAD));
        let mask = |m: &Module, v: V| {
            let V::Inst(i) = v else { unreachable!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else {
                unreachable!()
            };
            let V::Const(c) = args[4] else { unreachable!() };
            let Const::Int(k) = m.consts[c as usize].1 else {
                unreachable!()
            };
            k
        };
        assert_eq!(mask(&m, narrowed), 3, "components 0 and 1");
        assert_eq!(mask(&m, kept), 15, "its status is read");
        m.write();
    }

    #[test]
    fn branch_conditions_and_phi_cycles() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let i32t = m.int(32);
        let (zero, one) = (m.i32(0), m.i32(1));
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        // A counter that decides the branch, and a register that only
        // feeds itself round the loop.
        let count = m.phi(head, i32t);
        let idle = m.phi(head, i32t);
        let next = m.bin(head, Bin::Add, count, one);
        let idle_next = m.call(head, reads, vec![idle, one]);
        let more = m.cmp(head, pred::IULT, next, one);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(idle, vec![(zero, b), (idle_next, head)]);
        m.call(exit, writes, vec![zero, one]);
        m.terminate(exit, Term::Ret);
        m.optimise(DEAD);
        assert_eq!(m.blocks[head].phis.len(), 1, "the counter");
        assert_eq!(body(&m, head), 2, "the step and the test");
        assert_eq!(body(&m, exit), 1);
        m.write();
    }

    /// An inner loop inside an outer one, closed the way console code
    /// closes them: block `c` branches back to the inner header and to the
    /// outer one; with `both_back`, block `a` branches back to the inner
    /// header too (two back edges into it). The bound and a bit mask are
    /// inputs, so the paths taken differ by input.
    fn console_loops(both_back: bool) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input = k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let (b, writes) = (k.b, k.writes);
        let m = &mut k.m;
        let (zero, one, two, three, fifteen) = (m.i32(0), m.i32(1), m.i32(2), m.i32(3), m.i32(15));
        let raw = m.call(b, input, vec![zero, zero]);
        let mask = m.call(b, input, vec![one, zero]);
        let bound = m.bin(b, Bin::And, raw, fifteen);
        let [outer, inner, a, c, exit] = [(); 5].map(|()| m.new_block());
        m.terminate(b, Term::Br(outer));
        // outer: j, total; on while j < 3.
        let (j, total) = (m.phi(outer, i32t), m.phi(outer, i32t));
        let jmore = m.cmp(outer, pred::IULT, j, three);
        m.terminate(outer, Term::CondBr(jmore, inner, exit));
        // inner: i, acc; to `a` when i has a bit of the mask, else to `c`.
        let (i, acc) = (m.phi(inner, i32t), m.phi(inner, i32t));
        let bit = m.bin(inner, Bin::And, i, mask);
        let odd = m.cmp(inner, pred::IULT, zero, bit);
        m.terminate(inner, Term::CondBr(odd, a, c));
        // a: i + 1, acc + i; back to inner (or on to c) below the bound, else out.
        let ia = m.bin(a, Bin::Add, i, one);
        let acca = m.bin(a, Bin::Add, acc, i);
        let more_a = m.cmp(a, pred::IULT, ia, bound);
        m.terminate(a, Term::CondBr(more_a, if both_back { inner } else { c }, exit));
        // c: i + 2, acc ^ i; back to inner below the bound, else round the outer loop.
        let ic = m.bin(c, Bin::Add, i, two);
        let accc = m.bin(c, Bin::Xor, acc, i);
        let jc = m.bin(c, Bin::Add, j, one);
        let more_c = m.cmp(c, pred::IULT, ic, bound);
        m.terminate(c, Term::CondBr(more_c, inner, outer));
        m.set_phi(j, vec![(zero, b), (jc, c)]);
        m.set_phi(total, vec![(zero, b), (accc, c)]);
        let mut round = vec![(zero, outer), (ic, c)];
        let mut sums = vec![(total, outer), (accc, c)];
        if both_back {
            round.push((ia, a));
            sums.push((acca, a));
        }
        m.set_phi(i, round);
        m.set_phi(acc, sums);
        let r = m.phi(exit, i32t);
        m.set_phi(r, vec![(total, outer), (acca, a)]);
        m.call(exit, writes, vec![zero, r]);
        m.call(exit, writes, vec![one, j]);
        m.terminate(exit, Term::Ret);
        k.m
    }

    /// Back edges by depth-first walk from the entry: (sources per header,
    /// back-edge targets per block).
    fn back_edges(m: &Module) -> (Vec<usize>, Vec<usize>) {
        let n = m.blocks.len();
        let (mut into, mut out) = (vec![0; n], vec![0; n]);
        let mut state = vec![0u8; n];
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        let mut seen = std::collections::HashSet::new();
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(m.blocks[b].term).get(k) {
                Some(&s) if state[s] == 0 => {
                    state[s] = 1;
                    stack.push((s, 0));
                }
                Some(&s) if state[s] == 1 && seen.insert((b, s)) => {
                    into[s] += 1;
                    out[b] += 1;
                }
                Some(_) => {}
                None => {
                    state[b] = 2;
                    stack.pop();
                }
            }
        }
        (into, out)
    }

    #[test]
    fn every_loop_header_gets_one_latch_and_nothing_changes() {
        for both_back in [true, false] {
            let plain = console_loops(both_back);
            let (into, out) = back_edges(&plain);
            assert!(
                into.iter().any(|&k| k > 1) || out.iter().any(|&k| k > 1),
                "the test programs have the shapes dxil-spirv does not take"
            );
            let mut m = console_loops(both_back);
            let made = m.one_latch_per_header();
            assert_eq!(made, 1, "both_back {both_back}");
            let (into, out) = back_edges(&m);
            assert!(into.iter().all(|&k| k <= 1), "one back edge per header: {into:?}");
            assert!(out.iter().all(|&k| k <= 1), "one back edge per block: {out:?}");
            for raw in 0..16u32 {
                for mask in [0u32, 1, 2, 3, 5, 0xffff_ffff] {
                    let inputs = [raw, mask];
                    assert_eq!(
                        run(&m, &inputs),
                        run(&plain, &inputs),
                        "both_back {both_back}, inputs {inputs:?}"
                    );
                }
            }
            // The blocks it made stay when the module is written (an empty
            // latch with one way in is otherwise folded into it).
            assert_eq!(m.kept_latches.len(), made);
            m.write();
            // Done twice, nothing more to do.
            assert_eq!(m.one_latch_per_header(), 0);
        }
    }

    #[test]
    fn one_latch_leaves_random_programs_alone_or_exact() {
        for seed in 1..=200u64 {
            let plain = random_program(seed);
            let mut m = random_program(seed);
            m.optimise(ALL);
            m.one_latch_per_header();
            let (into, out) = back_edges(&m);
            assert!(into.iter().all(|&k| k <= 1) && out.iter().all(|&k| k <= 1), "seed {seed}");
            for n in 0..4u32 {
                let inputs: Vec<u32> =
                    (0..7u32).map(|i| (seed as u32 ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5)).collect();
                assert_eq!(run(&m, &inputs), run(&plain, &inputs), "seed {seed}");
            }
            m.write();
        }
    }

    #[test]
    fn wave_operations_have_no_effect_of_their_own() {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let first = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let barrier =
            k.m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let one = k.m.i32(1);
        k.m.call(k.b, first, vec![one, one]);
        k.m.call(k.b, barrier, vec![one, one]);
        k.m.terminate(k.b, Term::Ret);
        k.m.optimise(DEAD);
        assert_eq!(body(&k.m, k.b), 1, "the barrier");
        // The declarations nothing calls any more are gone, and the call
        // that stayed names its function by the new number.
        let names: Vec<&str> = k.m.funcs.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["main", "dx.op.barrier"]);
        let Op::Call(f, _) = k.m.insts[k.m.blocks[k.b].body[0] as usize].op else {
            panic!("a call");
        };
        assert_eq!(k.m.funcs[f as usize].name, "dx.op.barrier");
        k.m.write();
    }

    /// The operands of each store left in block `b`.
    fn stores(m: &Module, b: usize) -> Vec<Vec<V>> {
        m.blocks[b]
            .body
            .iter()
            .filter_map(|&i| match &m.insts[i as usize].op {
                Op::Call(g, args) if m.funcs[*g as usize].name.contains("Store") => {
                    Some(args.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn constants_and_identities_fold() {
        let Kit {
            mut m,
            b,
            reads,
            writes,
            ..
        } = kit();
        let (i32t, f32t) = (m.int(32), m.float());
        let (zero, one, all) = (m.i32(0), m.i32(1), m.i32(u32::MAX));
        let x = m.call(b, reads, vec![one, one]);
        // x + 0, -1 & x, x >> 0, x * 1, x | x: all x.
        let a = m.bin(b, Bin::Add, x, zero);
        let a = m.bin(b, Bin::And, all, a);
        let a = m.bin(b, Bin::LShr, a, zero);
        let a = m.bin(b, Bin::Mul, a, one);
        let a = m.bin(b, Bin::Or, a, a);
        // There and back.
        let f = m.cast(b, Cast::Bitcast, a, f32t);
        let a = m.cast(b, Cast::Bitcast, f, i32t);
        // Constants: (262168 >> 16) & 127 = 4, 7 & 31 = 7, -8 >>s 1 = -4.
        let k = m.i32(262168);
        let sixteen = m.i32(16);
        let k = m.bin(b, Bin::LShr, k, sixteen);
        let k127 = m.i32(127);
        let k = m.bin(b, Bin::And, k, k127);
        let minus8 = m.i32(-8i32 as u32);
        let s = m.bin(b, Bin::AShr, minus8, one);
        // A shift by the width is left alone.
        let k32 = m.i32(32);
        let wide = m.bin(b, Bin::Shl, one, k32);
        // A select between a value and itself, and on a constant.
        let c = m.cmp(b, pred::IULT, zero, one);
        let sel = m.select(b, c, a, wide);
        let same = m.select(b, c, sel, sel);
        m.call(b, writes, vec![same, k]);
        m.call(b, writes, vec![s, wide]);
        m.terminate(b, Term::Ret);
        m.optimise(FOLD | DEAD);
        assert_eq!(body(&m, b), 4, "the read, the wide shift and two stores");
        let four = m.i32(4);
        let minus4 = m.i32(-4i32 as u32);
        let stores = stores(&m, b);
        assert_eq!(stores, [vec![x, four], vec![minus4, wide]]);
        m.write();
    }

    #[test]
    fn float_arithmetic_is_not_folded() {
        let Kit {
            mut m, b, writes, ..
        } = kit();
        let f32t = m.float();
        let fty = m.func_ty(f32t, vec![f32t, f32t]);
        let input = m.function("dx.op.loadInput.f32", fty, Some(Attr::ReadNone), false);
        let (zero, one, two) = (m.f32(0), m.f32(1.0f32.to_bits()), m.f32(2.0f32.to_bits()));
        let x = m.call(b, input, vec![zero, zero]);
        let y = m.call(b, input, vec![one, one]);
        let a = m.bin(b, Bin::Add, x, zero);
        let p = m.bin(b, Bin::Mul, a, one);
        // The same sum the other way round is another instruction.
        let xy = m.bin(b, Bin::Add, x, y);
        let yx = m.bin(b, Bin::Add, y, x);
        // Constants compare here: 1 < 2, and nothing equals a NaN.
        let nan = m.f32(f32::NAN.to_bits());
        let lt = m.cmp(b, pred::OLT, one, two);
        let eq = m.cmp(b, pred::OEQ, nan, nan);
        let une = m.cmp(b, pred::UNE, nan, one);
        let sel = m.select(b, lt, xy, yx);
        let sel = m.select(b, eq, p, sel);
        let sel = m.select(b, une, sel, p);
        m.call(b, writes, vec![sel, p]);
        m.terminate(b, Term::Ret);
        m.optimise(ALL);
        // Two inputs, x + 0.0, * 1.0, x + y and the store: y + x and the
        // selects are gone.
        assert_eq!(body(&m, b), 6);
        assert_eq!(stores(&m, b), [[xy, p]]);
        m.write();
    }

    /// entry: `c = x < y`, branch to `then` or `other`, which join.
    struct Diamond {
        k: Kit,
        x: V,
        y: V,
        c: V,
        then: usize,
        other: usize,
        join: usize,
    }

    fn diamond() -> Diamond {
        let mut k = kit();
        let (one, two) = (k.m.i32(1), k.m.i32(2));
        let x = k.m.call(k.b, k.reads, vec![one, one]);
        let y = k.m.call(k.b, k.reads, vec![two, two]);
        let c = k.m.cmp(k.b, pred::IULT, x, y);
        let (then, other, join) = (k.m.new_block(), k.m.new_block(), k.m.new_block());
        k.m.terminate(k.b, Term::CondBr(c, then, other));
        k.m.terminate(then, Term::Br(join));
        k.m.terminate(other, Term::Br(join));
        k.m.terminate(join, Term::Ret);
        Diamond {
            k,
            x,
            y,
            c,
            then,
            other,
            join,
        }
    }

    #[test]
    fn a_value_is_reused_below_its_block_and_not_beside_it() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    pure,
                    writes,
                    ..
                },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        // The entry's value again in a branch; a branch's value again in
        // the other branch and in the join (neither is on every path).
        let top = m.call(b, pure, vec![x, y]);
        m.call(b, writes, vec![top, top]);
        let again = m.call(then, pure, vec![x, y]);
        let side = m.bin(then, Bin::Add, y, x);
        m.call(then, writes, vec![again, side]);
        let beside = m.bin(other, Bin::Add, x, y);
        m.call(other, writes, vec![beside, beside]);
        let after = m.bin(join, Bin::Add, x, y);
        m.call(join, writes, vec![after, after]);
        m.optimise(REUSE);
        assert_eq!(stores(&m, then), [[top, side]]);
        assert_eq!(body(&m, then), 2);
        assert_eq!(body(&m, other), 2);
        assert_eq!(body(&m, join), 2);
        m.write();
    }

    #[test]
    fn a_branch_taken_says_what_its_condition_is() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        // Behind the branch: the condition again (a guard), its opposite
        // comparison, and a guarded write.
        let guard = m.bin(then, Bin::And, c, d);
        let old = m.select(then, guard, x, y);
        let not = m.cmp(then, pred::IUGE, x, y);
        let new = m.select(then, not, y, old);
        m.call(then, writes, vec![new, new]);
        let kept = m.select(other, c, x, y);
        m.call(other, writes, vec![kept, kept]);
        // After the join nothing is known.
        let open = m.select(join, c, x, y);
        m.call(join, writes, vec![open, open]);
        m.optimise(FOLD | FACTS);
        // then: select(d, x, y) and the store; other: y is stored.
        assert_eq!(body(&m, then), 2);
        let V::Inst(sel) = stores(&m, then)[0][0] else {
            panic!()
        };
        assert!(matches!(m.insts[sel as usize].op, Op::Select(g, a, z) if (g, a, z) == (d, x, y)));
        assert_eq!(stores(&m, other), [[y, y]]);
        assert_eq!(body(&m, join), 2);
        let _ = both;
        m.write();

        // Both terms of an `and` that held hold behind it.
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            c,
            ..
        } = diamond();
        let three = m.i32(3);
        let d = m.call(b, reads, vec![three, three]);
        let d = m.cmp(b, pred::NE, d, three);
        let both = m.bin(b, Bin::And, c, d);
        let (inner, out) = (m.new_block(), m.new_block());
        m.terminate(b, Term::CondBr(both, inner, out));
        let a = m.select(inner, c, x, y);
        let z = m.select(inner, d, a, y);
        m.call(inner, writes, vec![z, z]);
        m.terminate(inner, Term::Br(out));
        // Where the `and` did not hold either term may.
        let w = m.select(out, d, x, y);
        m.call(out, writes, vec![w, w]);
        m.terminate(out, Term::Ret);
        m.optimise(FOLD | FACTS);
        assert_eq!(stores(&m, inner), [[x, x]]);
        assert_eq!(body(&m, out), 2);
        m.write();
    }

    #[test]
    fn a_branch_on_a_constant_goes_one_way() {
        let Diamond {
            k: Kit {
                mut m, b, writes, ..
            },
            x,
            y,
            c,
            then,
            other,
            join,
        } = diamond();
        let i32t = m.int(32);
        // Behind the branch the same test again: its other side is never
        // run, and the join behind it has one value.
        let (deep, never, meet) = (m.new_block(), m.new_block(), m.new_block());
        m.terminate(then, Term::CondBr(c, deep, never));
        m.terminate(deep, Term::Br(meet));
        m.call(never, writes, vec![y, y]);
        m.terminate(never, Term::Br(meet));
        let p = m.phi(meet, i32t);
        m.set_phi(p, vec![(x, deep), (y, never)]);
        m.call(meet, writes, vec![p, p]);
        m.terminate(meet, Term::Br(join));
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(p, meet), (y, other)]);
        m.call(join, writes, vec![q, q]);
        m.optimise(ALL);
        assert!(matches!(m.blocks[then].term, Some(Term::Br(t)) if t == deep));
        assert_eq!(stores(&m, meet), [[x, x]]);
        assert!(m.blocks[meet].phis.is_empty());
        assert_eq!(body(&m, never), 0, "emptied: nothing reaches it");
        let Op::Phi(incoming) = &m.insts[m.blocks[join].phis[0] as usize].op else {
            panic!()
        };
        assert_eq!(incoming, &vec![(x, meet), (y, other)]);
        let _ = b;
        m.write();
    }

    #[test]
    fn a_read_is_reused_within_its_block_until_a_store() {
        let Diamond {
            k:
                Kit {
                    mut m,
                    b,
                    reads,
                    writes,
                    ..
                },
            x,
            y,
            then,
            ..
        } = diamond();
        let i32t = m.int(32);
        // The entry reads (1, 1) for x: again in the entry it is x; in the
        // next block it is read again.
        let one = m.i32(1);
        let again = m.call(b, reads, vec![one, one]);
        m.call(b, writes, vec![again, y]);
        let after = m.call(b, reads, vec![one, one]);
        let twice = m.call(b, reads, vec![one, one]);
        let sum = m.bin(b, Bin::Add, after, twice);
        m.call(b, writes, vec![sum, sum]);
        let below = m.call(then, reads, vec![one, one]);
        m.call(then, writes, vec![below, below]);
        // A constant buffer cannot change: one load for the function.
        let cfty = m.func_ty(i32t, vec![i32t, i32t]);
        let cb = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            cfty,
            Some(Attr::ReadOnly),
            false,
        );
        let top = m.call(b, cb, vec![one, one]);
        m.call(b, writes, vec![top, top]);
        let under = m.call(then, cb, vec![one, one]);
        m.call(then, writes, vec![under, under]);
        m.optimise(REUSE | LOADS);
        let stores = stores(&m, b);
        assert_eq!(stores[0], [x, y], "the second read is the first");
        let V::Inst(sum) = stores[1][0] else { panic!() };
        assert!(
            matches!(m.insts[sum as usize].op, Op::Bin(Bin::Add, a, z) if a == after && z == after),
            "read again after the store, once"
        );
        assert_eq!(stores[2], [top, top]);
        assert_eq!(
            super::tests::stores(&m, then),
            [vec![below, below], vec![top, top]]
        );
        m.write();
    }

    #[test]
    fn a_join_of_one_value_and_two_equal_joins() {
        let Diamond {
            k: Kit { mut m, writes, .. },
            x,
            y,
            then,
            other,
            join,
            ..
        } = diamond();
        let i32t = m.int(32);
        let one = m.phi(join, i32t);
        m.set_phi(one, vec![(x, then), (x, other)]);
        let p = m.phi(join, i32t);
        m.set_phi(p, vec![(x, then), (y, other)]);
        let q = m.phi(join, i32t);
        m.set_phi(q, vec![(y, other), (x, then)]);
        m.call(join, writes, vec![one, p]);
        let sum = m.bin(join, Bin::Add, p, q);
        m.call(join, writes, vec![sum, q]);
        m.optimise(FOLD | REUSE);
        assert_eq!(
            m.blocks[join].phis,
            [match p {
                V::Inst(i) => i,
                _ => unreachable!(),
            }]
        );
        let stores = stores(&m, join);
        assert_eq!(stores[0], [x, p]);
        assert_eq!(stores[1][1], p);
        m.write();
    }

    // ---- the passes against an interpreter, on random programs ----

    /// Runs `m` on `inputs`: the stores it makes, in order (and how it
    /// ended). Reads a value before its definition ran: a panic.
    fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
        let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
        let mut memory = [0u64; 16];
        let mut trace = Vec::new();
        let eval = |vals: &[Option<u64>], v: V| -> u64 {
            match v {
                V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
                V::Const(c) => {
                    match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                        (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                        (Const::Float(bits), _) => u64::from(*bits),
                        _ => 0,
                    }
                }
                _ => panic!("a global or function as a value"),
            }
        };
        let (mut b, mut from) = (0usize, usize::MAX);
        for _ in 0..4000 {
            let blk = &m.blocks[b];
            // Joins take their values together, before any is assigned.
            let joined: Vec<(u32, u64)> = blk
                .phis
                .iter()
                .map(|&p| {
                    let Op::Phi(incoming) = &m.insts[p as usize].op else {
                        panic!("a join")
                    };
                    let v = incoming
                        .iter()
                        .find(|x| x.1 == from)
                        .expect("a value for the edge taken");
                    (p, eval(&vals, v.0))
                })
                .collect();
            for (p, x) in joined {
                vals[p as usize] = Some(x);
            }
            for &i in &blk.body {
                let inst = &m.insts[i as usize];
                let bits = m.int_bits(inst.ty);
                let float = |x: u64| f32::from_bits(x as u32);
                let r = match &inst.op {
                    Op::Bin(op, x, y) => {
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        match bits {
                            Some(bits) => {
                                let r = match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x << y,
                                    Bin::LShr => x >> y,
                                    Bin::AShr => (signed(bits, x) >> y) as u64,
                                    _ => panic!("no divisions here"),
                                };
                                r & mask(bits)
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                let r = match op {
                                    Bin::Add => x + y,
                                    Bin::Sub => x - y,
                                    _ => x * y,
                                };
                                u64::from(r.to_bits())
                            }
                        }
                    }
                    Op::Cmp(p, x, y) => {
                        let wide = m.int_bits(m.type_of(*x));
                        let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                        let holds = match wide {
                            Some(bits) => {
                                let (sx, sy) = (signed(bits, x), signed(bits, y));
                                match *p {
                                    pred::EQ => x == y,
                                    pred::NE => x != y,
                                    pred::IUGT => x > y,
                                    pred::IUGE => x >= y,
                                    pred::IULT => x < y,
                                    pred::IULE => x <= y,
                                    pred::SGT => sx > sy,
                                    pred::SGE => sx >= sy,
                                    pred::SLT => sx < sy,
                                    _ => sx <= sy,
                                }
                            }
                            None => {
                                let (x, y) = (float(x), float(y));
                                if x.is_nan() || y.is_nan() {
                                    p & 8 != 0
                                } else {
                                    (p & 1 != 0 && x == y)
                                        || (p & 2 != 0 && x > y)
                                        || (p & 4 != 0 && x < y)
                                }
                            }
                        };
                        u64::from(holds)
                    }
                    Op::Select(c, t, f) => {
                        if eval(&vals, *c) != 0 {
                            eval(&vals, *t)
                        } else {
                            eval(&vals, *f)
                        }
                    }
                    Op::Cast(op, x) => {
                        let from_bits = m.int_bits(m.type_of(*x));
                        let x = eval(&vals, *x);
                        match (op, from_bits, bits) {
                            (Cast::Bitcast, _, _) => x,
                            (Cast::ZExt, _, _) => x,
                            (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                            (Cast::Trunc, _, Some(t)) => x & mask(t),
                            _ => panic!("a cast the generator does not make"),
                        }
                    }
                    Op::Call(f, args) => {
                        let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                        let name = m.funcs[*f as usize].name.as_str();
                        match name {
                            "dx.op.loadInput.i32" => {
                                u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                            }
                            "dx.op.binary.i32" => a[0].min(a[1]),
                            "dx.op.cbufferLoadLegacy.i32" => u64::from(
                                inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                            ),
                            "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                            "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                            _ => {
                                memory[a[0] as usize % 16] = a[1];
                                trace.push((name.to_owned(), a));
                                0
                            }
                        }
                    }
                    _ => panic!("an instruction the generator does not make"),
                };
                vals[i as usize] = Some(r);
            }
            from = b;
            b = match blk.term.expect("a terminator") {
                Term::Ret => {
                    trace.push(("ret".into(), Vec::new()));
                    return trace;
                }
                Term::Br(t) => t,
                Term::CondBr(c, t, f) => {
                    if eval(&vals, c) != 0 {
                        t
                    } else {
                        f
                    }
                }
            };
        }
        trace.push(("still running".into(), Vec::new()));
        trace
    }

    /// A random structured program over a few registers, as the lowering
    /// makes them: every register joined at every join, conditions tested
    /// again behind their branch, values computed again.
    struct Gen {
        k: Kit,
        rng: u64,
        regs: Vec<V>,
        conds: Vec<V>,
        cur: usize,
        input: V,
        table: V,
        wave: V,
        /// The operands of the block's last read (to read the place again,
        /// and to store to it).
        last: Option<(V, V)>,
    }

    impl Gen {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }

        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }

        /// A register or a small constant.
        fn value(&mut self) -> V {
            match self.next(4) {
                0 => {
                    let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                    self.k.m.i32(k)
                }
                _ => self.reg(),
            }
        }

        fn cond(&mut self) -> V {
            let c = self.cur;
            let made = match self.next(6) {
                0 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    return self.conds[n];
                }
                1 if self.conds.len() > 1 => {
                    let (a, b) = (
                        self.next(self.conds.len() as u64),
                        self.next(self.conds.len() as u64),
                    );
                    let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                    self.k
                        .m
                        .bin(c, op, self.conds[a as usize], self.conds[b as usize])
                }
                2 if !self.conds.is_empty() => {
                    let n = self.next(self.conds.len() as u64) as usize;
                    let t = self.k.m.bool(true);
                    self.k.m.bin(c, Bin::Xor, self.conds[n], t)
                }
                _ => {
                    let p = pred::EQ + self.next(10) as u8;
                    let (x, y) = (self.reg(), self.value());
                    self.k.m.cmp(c, p, x, y)
                }
            };
            self.conds.push(made);
            made
        }

        fn statement(&mut self) {
            let c = self.cur;
            let d = self.next(self.regs.len() as u64) as usize;
            let i32t = self.k.m.int(32);
            let f32t = self.k.m.float();
            let r = match self.next(14) {
                0..=3 => {
                    let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                        [self.next(6) as usize];
                    let (x, y) = (self.value(), self.value());
                    self.k.m.bin(c, op, x, y)
                }
                4 => {
                    let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                    let x = self.value();
                    let by = self.next(32) as u32;
                    let by = self.k.m.i32(by);
                    self.k.m.bin(c, op, x, by)
                }
                5 | 6 => {
                    // A guarded write: the old value where the guard fails.
                    let g = self.cond();
                    let x = self.value();
                    self.k.m.select(self.cur, g, x, self.regs[d])
                }
                7 => {
                    let (x, y) = (self.value(), self.value());
                    let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                    self.k.m.call(c, f, vec![x, y])
                }
                8 | 9 => {
                    let again = self.next(2) == 0;
                    let (x, y) = match self.last {
                        Some(last) if again => last,
                        _ => (self.value(), self.value()),
                    };
                    self.last = Some((x, y));
                    self.k.m.call(c, self.k.reads, vec![x, y])
                }
                10 => {
                    // A store, half the time to the place read last.
                    let (mut x, y) = (self.value(), self.value());
                    let there = self.next(2) == 0;
                    if let Some((a, b)) = self.last
                        && there
                    {
                        x = self.k.m.bin(c, Bin::Xor, a, b);
                    }
                    self.k.m.call(c, self.k.writes, vec![x, y]);
                    return;
                }
                11 => {
                    // Float arithmetic, read back as bits.
                    let (x, y) = (self.value(), self.value());
                    let (x, y) = (
                        self.k.m.cast(c, Cast::Bitcast, x, f32t),
                        self.k.m.cast(c, Cast::Bitcast, y, f32t),
                    );
                    let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                    let f = self.k.m.bin(c, op, x, y);
                    if self.next(2) == 0 {
                        let p = self.next(16) as u8;
                        let t = self.k.m.cmp(c, p, f, y);
                        self.conds.push(t);
                    }
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
                12 => {
                    let g = self.cond();
                    self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
                }
                _ => {
                    let x = self.value();
                    let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                    self.k.m.cast(c, Cast::Bitcast, f, i32t)
                }
            };
            self.regs[d] = r;
        }

        fn code(&mut self, depth: u32) {
            for _ in 0..1 + self.next(6) {
                match self.next(8) {
                    0 | 1 if depth > 0 => self.branch(depth - 1),
                    2 if depth > 0 => self.repeat(depth - 1),
                    _ => self.statement(),
                }
            }
        }

        /// if / else, every register joined.
        fn branch(&mut self, depth: u32) {
            let c = self.cond();
            let i32t = self.k.m.int(32);
            let (then, other, join) = (
                self.k.m.new_block(),
                self.k.m.new_block(),
                self.k.m.new_block(),
            );
            self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
            let (before, known) = (self.regs.clone(), self.conds.len());
            self.cur = then;
            self.last = None;
            self.code(depth);
            let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
            self.k.m.terminate(then_end, Term::Br(join));
            self.conds.truncate(known);
            self.cur = other;
            self.last = None;
            if self.next(3) != 0 {
                self.code(depth);
            }
            let other_end = self.cur;
            self.k.m.terminate(other_end, Term::Br(join));
            self.conds.truncate(known);
            for (r, &t) in then_regs.iter().enumerate() {
                let p = self.k.m.phi(join, i32t);
                self.k
                    .m
                    .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
                self.regs[r] = p;
            }
            self.cur = join;
            self.last = None;
        }

        /// A loop that runs at most a few times, every register joined at
        /// its head.
        fn repeat(&mut self, depth: u32) {
            let i32t = self.k.m.int(32);
            let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
            let before = self.cur;
            self.k.m.terminate(before, Term::Br(head));
            let entering = self.regs.clone();
            let joins: Vec<V> = (0..self.regs.len())
                .map(|_| self.k.m.phi(head, i32t))
                .collect();
            let count = self.k.m.phi(head, i32t);
            self.regs = joins.clone();
            let known = self.conds.len();
            self.cur = head;
            self.last = None;
            self.code(depth);
            let one = self.k.m.i32(1);
            let next = self.k.m.bin(self.cur, Bin::Add, count, one);
            let limit = 1 + self.next(3) as u32;
            let limit = self.k.m.i32(limit);
            let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
            if self.next(2) == 0 {
                let c = self.cond();
                more = self.k.m.bin(self.cur, Bin::And, more, c);
            }
            let latch = self.cur;
            self.k.m.terminate(latch, Term::CondBr(more, head, exit));
            for (r, &p) in joins.iter().enumerate() {
                self.k
                    .m
                    .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
            }
            let zero = self.k.m.i32(0);
            self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
            self.conds.truncate(known);
            self.cur = exit;
            self.last = None;
        }
    }

    fn random_program(seed: u64) -> Module {
        let mut k = kit();
        let i32t = k.m.int(32);
        let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
        let input =
            k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
        let table = k.m.function(
            "dx.op.cbufferLoadLegacy.i32",
            fty,
            Some(Attr::ReadOnly),
            false,
        );
        let wave = k.m.function(
            "dx.op.waveReadLaneFirst.i32",
            fty,
            Some(Attr::NoUnwind),
            false,
        );
        let b = k.b;
        let mut g = Gen {
            k,
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            regs: Vec::new(),
            conds: Vec::new(),
            cur: b,
            input,
            table,
            wave,
            last: None,
        };
        for r in 0..5 {
            let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
            let v = g.k.m.call(b, input, vec![x, y]);
            g.regs.push(v);
        }
        g.code(3);
        g.code(2);
        // Every register is read at the end.
        for r in 0..g.regs.len() {
            let at = g.k.m.i32(r as u32);
            g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
        }
        g.k.m.terminate(g.cur, Term::Ret);
        g.k.m
    }

    #[test]
    fn every_pass_leaves_what_random_programs_store() {
        let mut removed = 0;
        for seed in 1..=400u64 {
            let plain = random_program(seed);
            let inputs: Vec<Vec<u32>> = (0..6u32)
                .map(|n| {
                    (0..7u32)
                        .map(|i| match n {
                            0 => 0,
                            1 => i,
                            2 => u32::MAX - i,
                            _ => {
                                (seed as u32 ^ n)
                                    .wrapping_mul(0x9E37_79B9)
                                    .rotate_left(i * 5)
                                    ^ (i << 28)
                            }
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
            let written: usize = plain
                .blocks
                .iter()
                .map(|b| b.body.len() + b.phis.len())
                .sum();
            for passes in [
                DEAD,
                FOLD,
                REUSE,
                FACTS,
                LOADS,
                FOLD | FACTS,
                FOLD | REUSE | DEAD,
                ALL,
            ] {
                let mut m = random_program(seed);
                m.optimise(passes);
                for (i, want) in inputs.iter().zip(&expected) {
                    assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
                }
                if passes == ALL {
                    let left: usize = m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum();
                    removed += written - left;
                }
                m.write();
            }
        }
        // The programs are of the wasteful kind: the passes find work.
        assert!(removed > 4000, "{removed} instructions removed");
    }

    #[test]
    fn code_table_trims_bounded_and_preserves_unbounded_oob() {
        use super::super::super::with_shader_code_table;
        use super::super::census;
        // Case A: 200-dword table, dynamic load only accesses [10..=13] via (x & 3) + 10
        // behind `code_dword`'s clamp. Must trim to 4 dwords and drop the redundant clamp.
        let make_bounded = || {
            let Kit { mut m, b, reads, writes, .. } = kit();
            let i32t = m.int(32);
            let arr = m.array(200, i32t);
            let elems: Vec<_> = (0..200u32).map(|k| m.i32(k * 10 + 7)).collect();
            let init = m.aggregate(arr, &elems);
            let g = m.constant_global_unnamed("code", init);
            let (k0, k3, k10, k199) = (m.i32(0), m.i32(3), m.i32(10), m.i32(199));
            let x = m.call(b, reads, vec![k0, k0]);
            let masked = m.bin(b, Bin::And, x, k3);
            let idx = m.bin(b, Bin::Add, masked, k10);
            let oob = m.cmp(b, pred::IUGT, idx, k199);
            let clamped = m.select(b, oob, k199, idx);
            let ptr = m.element(b, g, clamped);
            let v = m.load(b, ptr);
            m.call(b, writes, vec![k0, v]);
            m.terminate(b, Term::Ret);
            m
        };
        let mut legacy = make_bounded();
        with_shader_code_table(false, || legacy.optimise(ALL));
        assert_eq!(legacy.census().priv_mem_bytes, 200 * 4);

        let mut trimmed = make_bounded();
        with_shader_code_table(true, || trimmed.optimise(ALL));
        assert_eq!(trimmed.census().priv_mem_bytes, 4 * 4, "trimmed to [10..=13]");
        assert_eq!(
            trimmed.census().counts[census::KINDS.iter().position(|&k| k == "select").unwrap()],
            0,
            "redundant clamp removed"
        );
        // Verify exact outputs on the trimmed module for x = 0..8.
        for x in 0..8u32 {
            let expected = ((x & 3) + 10) * 10 + 7;
            // Verify global element values match [107, 117, 127, 137].
            let g = &trimmed.globals[0];
            if let Some(ic) = g.init
                && let Const::Aggregate(ref vs) = trimmed.consts[ic as usize].1
                && let Const::Int(val) = trimmed.consts[vs[(x & 3) as usize] as usize].1
            {
                assert_eq!(val as u32, expected);
            } else {
                panic!("expected trimmed aggregate initializer");
            }
        }
        trimmed.write();

        // Case B: two disjoint bounded clusters [0..=3] and [120..=123] separated by > 64 dwords
        // split into two compact tables (32 B total instead of 500 B).
        let Kit { mut m, b, reads, writes, .. } = kit();
        let i32t = m.int(32);
        let arr = m.array(160, i32t);
        let elems: Vec<_> = (0..160u32).map(|k| m.i32(0x1000 + k)).collect();
        let init = m.aggregate(arr, &elems);
        let g = m.constant_global_unnamed("code", init);
        let (k0, k3, k120, k159) = (m.i32(0), m.i32(3), m.i32(120), m.i32(159));
        let x = m.call(b, reads, vec![k0, k0]);
        let idx0 = m.bin(b, Bin::And, x, k3);
        let oob0 = m.cmp(b, pred::IUGT, idx0, k159);
        let c0 = m.select(b, oob0, k159, idx0);
        let p0 = m.element(b, g, c0);
        let v0 = m.load(b, p0);
        let idx1 = m.bin(b, Bin::Add, idx0, k120);
        let oob1 = m.cmp(b, pred::IUGT, idx1, k159);
        let c1 = m.select(b, oob1, k159, idx1);
        let p1 = m.element(b, g, c1);
        let v1 = m.load(b, p1);
        let sum = m.bin(b, Bin::Add, v0, v1);
        m.call(b, writes, vec![k0, sum]);
        m.terminate(b, Term::Ret);
        with_shader_code_table(true, || m.optimise(ALL));
        assert_eq!(m.globals.len(), 2, "split into two cluster globals");
        assert_eq!(m.census().priv_mem_bytes, 8 * 4);
        m.write();

        // Case C: constant index load folds directly to an immediate and removes `@code`.
        let Kit { mut m, b, writes, .. } = kit();
        let i32t = m.int(32);
        let arr = m.array(16, i32t);
        let elems: Vec<_> = (0..16u32).map(|k| m.i32(0xDEAD_0000 + k)).collect();
        let init = m.aggregate(arr, &elems);
        let g = m.constant_global_unnamed("code", init);
        let (k0, k5) = (m.i32(0), m.i32(5));
        let p = m.element(b, g, k5);
        let v = m.load(b, p);
        m.call(b, writes, vec![k0, v]);
        m.terminate(b, Term::Ret);
        with_shader_code_table(true, || m.optimise(ALL));
        assert_eq!(m.globals.len(), 0, "constant-only table eliminated completely");
        assert_eq!(m.census().priv_mem_bytes, 0);
        m.write();
    }
}
