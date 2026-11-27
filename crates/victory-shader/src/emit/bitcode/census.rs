//! Counts of a module's instructions by kind (a diagnostic): what a
//! translated program costs before the driver's compiler sees it.
//!
//! `VICTORY_SHADER_CENSUS` (any value) turns the counting on; the counts of
//! the module a thread wrote last are read with [`take`]. The `translate`
//! command writes them as a table (see `apps/victory/src/translate.rs`).

use super::{Cast, Const, Module, Op, Tag, Term, TypeDef, V, for_each_operand};
use std::cell::RefCell;

/// The kinds, in the order of [`Census::counts`].
pub const KINDS: [&str; 26] = [
    "total",
    "arith",
    "math_call",
    "bitcast",
    "cast",
    "select",
    "guard_select",
    "phi",
    "extract",
    "buffer_load",
    "cbuffer_load",
    "texture_read",
    "lds_load",
    "buffer_store",
    "lds_store",
    "atomic",
    "handle",
    "annotate",
    "dimensions",
    "barrier",
    "wave_op",
    "io_other",
    "gep",
    "clamp",
    "loop_counter",
    "blocks",
];

/// Instruction counts and register-pressure proxies of one written module.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    pub counts: [u32; KINDS.len()],
    /// Peak simultaneously live scalar 32-bit-equivalent SSA values along RPO
    /// block order (Poletto-Sarkar linear-scan register-pressure proxy).
    pub peak_live: u32,
    /// Maximum number of live phi nodes in any single reachable block.
    pub max_block_phis: u32,
    /// Number of `dx.op.barrier` calls carrying the global UAV fence bit (2).
    pub uav_barriers: u32,
    /// True when wave64 compute lowering paired 2 console lanes per host thread.
    pub paired: bool,
    /// True when wave64 split-LDS mode injected barriers before LDS accesses.
    pub split_lds: bool,
    /// Total size in bytes of globals declared in address space 0 (proxy for
    /// per-thread private/local memory, e.g. embedded constant tables).
    pub priv_mem_bytes: u32,
}

thread_local! {
    /// The modules this thread wrote since the last [`take`]: the length and
    /// a hash of each one's bitcode, with its counts (a program may be
    /// emitted in several forms before one is kept).
    static WRITTEN: RefCell<Vec<(usize, u64, Census)>> = const { RefCell::new(Vec::new()) };
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Whether modules are counted (`VICTORY_SHADER_CENSUS` set).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADER_CENSUS").is_some())
}

/// The counts of the module whose bitcode the container `dxil` holds, if
/// this thread wrote it since the last call (which forgets the others).
pub fn take(dxil: &[u8]) -> Option<Census> {
    let written = WRITTEN.with(|l| std::mem::take(&mut *l.borrow_mut()));
    let at = dxil.windows(4).position(|w| w == b"BC\xC0\xDE")?;
    written
        .into_iter()
        .rev()
        .find(|(len, hash, _)| dxil.get(at..at + len).is_some_and(|b| fnv(b) == *hash))
        .map(|w| w.2)
}

/// Counts `m`, whose written form is `bitcode`, and keeps the result for
/// [`take`].
pub(crate) fn note(m: &Module, bitcode: &[u8]) {
    if !enabled() {
        return;
    }
    let c = m.census();
    WRITTEN.with(|l| l.borrow_mut().push((bitcode.len(), fnv(bitcode), c)));
}

fn kind(name: &str) -> usize {
    let n = name.strip_prefix("dx.op.").unwrap_or(name);
    let n = n.split('.').next().unwrap_or(n);
    let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
    match n {
        "unary" | "binary" | "tertiary" | "unaryBits" | "legacyF16ToF32" | "legacyF32ToF16"
        | "isSpecialFloat" | "dot2" | "dot3" | "dot4" | "quaternary" => k("math_call"),
        "bufferLoad" | "rawBufferLoad" => k("buffer_load"),
        "cbufferLoadLegacy" | "cbufferLoad" => k("cbuffer_load"),
        "bufferStore" | "rawBufferStore" | "textureStore" => k("buffer_store"),
        "atomicBinOp" | "atomicCompareExchange" => k("atomic"),
        "createHandle" | "createHandleFromBinding" | "createHandleFromHeap" => k("handle"),
        "annotateHandle" => k("annotate"),
        "getDimensions" => k("dimensions"),
        "barrier" => k("barrier"),
        _ if n.starts_with("wave") || n.starts_with("quad") => k("wave_op"),
        _ if n.starts_with("textureLoad")
            || n.starts_with("sample")
            || n.starts_with("textureGather")
            || n.starts_with("calculateLOD") =>
        {
            k("texture_read")
        }
        _ => k("io_other"),
    }
}

impl Module {
    /// The instructions [`Module::write`] writes, by kind, plus liveness /
    /// register-pressure proxies and UAV-scoped barrier counts.
    pub(crate) fn census(&self) -> Census {
        let k = |s: &str| KINDS.iter().position(|k| *k == s).expect("kind");
        let call_kind: Vec<usize> = self.funcs.iter().map(|f| kind(&f.name)).collect();
        let barrier_func: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name == "dx.op.barrier")
            .collect();
        let live = self.live();
        // Reverse-postorder traversal of blocks reached from entry (same layout
        // order as `Module::write`).
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        if !self.blocks.is_empty() {
            seen[0] = true;
            let mut stack = vec![(0usize, 0usize)];
            while let Some(top) = stack.last_mut() {
                let (b, idx) = *top;
                top.1 += 1;
                let succs = super::successors(self.blocks[b].term);
                match succs.get(idx) {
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
        }
        post.reverse();
        let mut rpo_pos = vec![usize::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            rpo_pos[b] = n;
        }

        let mut c = Census {
            paired: self.paired,
            split_lds: self.split_lds,
            priv_mem_bytes: self.priv_mem_bytes(),
            ..Census::default()
        };
        let mut slot = vec![u32::MAX; self.insts.len()];
        let mut blk_start = vec![0u32; self.blocks.len()];
        let mut blk_end = vec![0u32; self.blocks.len()];
        let mut next_slot = 0u32;

        for &b in &post {
            let blk = &self.blocks[b];
            c.counts[k("blocks")] += 1;
            blk_start[b] = next_slot;
            let mut block_phis = 0u32;
            for &i in blk
                .phis
                .iter()
                .filter(|&&i| live[i as usize])
                .chain(&blk.body)
            {
                slot[i as usize] = next_slot;
                next_slot += 1;
                c.counts[0] += 1;
                let at = match &self.insts[i as usize].op {
                    Op::Bin(..) | Op::Cmp(..) => k("arith"),
                    Op::Cast(Cast::Bitcast, _) => k("bitcast"),
                    Op::Cast(..) => k("cast"),
                    Op::Select(..) => k("select"),
                    Op::Extract(..) => k("extract"),
                    Op::Phi(_) => {
                        block_phis += 1;
                        k("phi")
                    }
                    Op::Gep(..) => k("gep"),
                    Op::Load(_) => k("lds_load"),
                    Op::Store(..) => k("lds_store"),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => k("atomic"),
                    Op::Call(f, args) => {
                        if barrier_func[*f as usize]
                            && let Some(V::Const(ci)) = args.get(1)
                            && let Some((_, Const::Int(mode))) = self.consts.get(*ci as usize)
                            && (*mode & 2) != 0
                        {
                            c.uav_barriers += 1;
                        }
                        call_kind[*f as usize]
                    }
                };
                c.counts[at] += 1;
                match self.tags.get(&i) {
                    Some(Tag::Guard) => c.counts[k("guard_select")] += 1,
                    Some(Tag::Clamp) => c.counts[k("clamp")] += 1,
                    Some(Tag::Counter) => c.counts[k("loop_counter")] += 1,
                    None => {}
                }
            }
            blk_end[b] = next_slot.saturating_sub(1).max(blk_start[b]);
            c.max_block_phis = c.max_block_phis.max(block_phis);
        }

        // Linear-scan live-interval proxy across RPO slots: counts 32-bit-equiv
        // scalar SSA values simultaneously live, including loop back-edge spans.
        let scalar_weight = |ty_idx: usize| -> i32 {
            match self.types.get(ty_idx) {
                Some(TypeDef::Int(bits)) => bits.div_ceil(32) as i32,
                Some(TypeDef::Half | TypeDef::Float) => 1,
                Some(TypeDef::Double) => 2,
                _ => 0,
            }
        };
        let mut live_end = slot.clone();
        for &b in &post {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().filter(|&&i| live[i as usize]) {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, pred) in inc {
                        if let V::Inst(src) = v
                            && pred < self.blocks.len()
                            && rpo_pos[pred] != usize::MAX
                            && slot[src as usize] != u32::MAX
                        {
                            live_end[src as usize] = live_end[src as usize].max(blk_end[pred]);
                        }
                    }
                }
            }
            for &i in &blk.body {
                let u_slot = slot[i as usize];
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(src) = v && slot[src as usize] != u32::MAX {
                        live_end[src as usize] = live_end[src as usize].max(u_slot);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term
                && slot[src as usize] != u32::MAX
            {
                live_end[src as usize] = live_end[src as usize].max(blk_end[b]);
            }
        }
        // Extend live-in values across loop bodies (Poletto-Sarkar back-edge rule).
        let mut loops: Vec<(u32, u32)> = Vec::new();
        for &b in &post {
            for &s in super::successors(self.blocks[b].term).iter() {
                if rpo_pos[s] <= rpo_pos[b] {
                    loops.push((blk_start[s], blk_end[b]));
                }
            }
        }
        let mut diff = vec![0i32; next_slot as usize + 2];
        for (i, inst) in self.insts.iter().enumerate() {
            let s = slot[i];
            if s == u32::MAX {
                continue;
            }
            let w = scalar_weight(inst.ty.0 as usize);
            if w == 0 {
                continue;
            }
            let mut e = live_end[i];
            for &(ls, le) in &loops {
                if s < ls && e >= ls && le > e {
                    e = le;
                }
            }
            diff[s as usize] += w;
            diff[e as usize + 1] -= w;
        }
        let mut cur = 0i32;
        let mut peak = 0i32;
        for d in diff {
            cur += d;
            if cur > peak {
                peak = cur;
            }
        }
        c.peak_live = peak as u32;
        c
    }

    fn type_bytes(&self, ty: super::Ty) -> u32 {
        match self.types.get(ty.0 as usize) {
            Some(TypeDef::Int(bits)) => bits.div_ceil(8),
            Some(TypeDef::Half) => 2,
            Some(TypeDef::Float) => 4,
            Some(TypeDef::Double) => 8,
            Some(TypeDef::Array(n, elem)) => n.saturating_mul(self.type_bytes(*elem)),
            Some(TypeDef::Struct(_, fields)) => fields
                .iter()
                .fold(0u32, |acc, &f| acc.saturating_add(self.type_bytes(f))),
            _ => 0,
        }
    }

    fn priv_mem_bytes(&self) -> u32 {
        self.globals
            .iter()
            .filter(|g| g.space == 0)
            .fold(0u32, |acc, g| acc.saturating_add(self.type_bytes(g.ty)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, Module, Term};

    #[test]
    fn census_reports_peak_live_and_uav_barriers() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let b0 = m.new_block();
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let a = m.bin(b0, Bin::Add, k1, k2);
        let b = m.bin(b0, Bin::Mul, a, k2);
        let c = m.bin(b0, Bin::Xor, a, b);
        let _d = m.bin(b0, Bin::Add, b, c);
        let fty = m.func_ty(void, vec![i32t, i32t]);
        let barr = m.function("dx.op.barrier", fty, Some(Attr::NoDuplicate), false);
        let op = m.i32(80);
        let m11 = m.i32(1 | 2 | 8);
        let m9 = m.i32(1 | 8);
        m.call(b0, barr, vec![op, m11]);
        m.call(b0, barr, vec![op, m9]);
        m.terminate(b0, Term::Ret);
        m.paired = true;

        let stats = m.census();
        assert_eq!(stats.uav_barriers, 1, "only mode=11 carries UAV fence bit 2");
        assert!(stats.peak_live >= 2, "a and b overlap live: {}", stats.peak_live);
        assert!(stats.paired);
        assert!(!stats.split_lds);
        assert_eq!(stats.priv_mem_bytes, 0);
    }

    #[test]
    fn census_reports_priv_mem_bytes() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let arr16 = m.array(16, i32t);
        let init: Vec<_> = (0..16).map(|n| m.i32(n)).collect();
        let agg = m.aggregate(arr16, &init);
        let _code = m.constant_global_unnamed("code", agg);
        // Address space 3 (groupshared LDS) must not be counted in priv_mem_bytes.
        let arr128 = m.array(128, i32t);
        let _lds = m.global("lds", arr128, 3);
        let b0 = m.new_block();
        m.terminate(b0, Term::Ret);
        assert_eq!(m.census().priv_mem_bytes, 16 * 4);
    }
}
