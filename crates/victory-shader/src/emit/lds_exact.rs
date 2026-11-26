//! Exact dword-level ordering for LDS accesses in a lane-branch region
//! (`VICTORY_LDS_EXACT=1`; fxceless PR #500).
//!
//! Kept in a submodule of `emit` so `lower.rs` stays well beneath the
//! repository asset policy's 512 KiB file-size limit.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};

/// An LDS access as `lds_meetings` orders it.
#[derive(Clone, PartialEq, Debug)]
pub(super) enum LdsUse {
    Read,
    Write,
    /// An atomic whose result in memory does not depend on the order the lanes run it, by
    /// operation and type (`ds_add_u32` and `ds_add_rtn_u32` are one kind).
    Atomic(String),
}

pub(super) fn lds_use(name: &str) -> LdsUse {
    if name.starts_with("ds_read") {
        return LdsUse::Read;
    }
    let rest = name.strip_prefix("ds_").unwrap_or(name);
    let op = rest.split('_').next().unwrap_or("");
    if matches!(op, "add" | "sub" | "min" | "max" | "and" | "or" | "xor") && !rest.contains("src2") {
        return LdsUse::Atomic(rest.replace("_rtn", ""));
    }
    LdsUse::Write
}

/// Per value, the instruction that writes it (for [`lds_dwords`]).
pub(super) fn lds_value_defs(p: &Program) -> HashMap<Value, &Inst> {
    let mut defs = HashMap::new();
    for block in &p.blocks {
        for inst in &block.insts {
            for &(_, v) in &inst.writes {
                defs.insert(v, inst);
            }
        }
    }
    defs
}

/// The value `v` holds in every lane when a plain move of a constant wrote it.
fn lds_constant(defs: &HashMap<Value, &Inst>, v: Value) -> Option<u32> {
    let inst = defs.get(&v)?;
    if !matches!(inst.name(), "v_mov_b32" | "s_mov_b32") {
        return None;
    }
    let src = match &inst.fields {
        Fields::Valu(x) if x.dpp.is_none() && x.sdwa.is_none() => x.src.first().cloned()?,
        Fields::Sop { src, .. } => src.first().cloned()?,
        _ => return None,
    };
    match src {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// The dwords of LDS an access touches, when its address is a constant; `None` if not known.
pub(super) fn lds_dwords(defs: &HashMap<Value, &Inst>, inst: &Inst) -> Option<Vec<u32>> {
    let Fields::Ds {
        addr,
        offset0,
        offset1,
        gds: false,
        ..
    } = &inst.fields
    else {
        return None;
    };
    let base = match addr {
        Some(Operand::Vector { reg, .. }) => lds_constant(defs, inst.read(Reg::V(*reg))?)?,
        _ => return None,
    };
    let name = inst.name();
    let width = match name.rsplit('_').next() {
        Some("b64" | "u64" | "i64" | "f64") => 2,
        Some("b96") => 3,
        Some("b128") => 4,
        _ => 1,
    };
    let at: Vec<u32> = if name.contains("read2") || name.contains("write2") || name.contains("wrxchg2") {
        let scale = 4 * width * if name.contains("st64") { 64 } else { 1 };
        vec![
            base + u32::from(*offset0) * scale,
            base + u32::from(*offset1) * scale,
        ]
    } else {
        vec![base + (u32::from(*offset0) | u32::from(*offset1) << 8)]
    };
    Some(at.into_iter().flat_map(|a| (a / 4)..(a + 4 * width).div_ceil(4)).collect())
}

/// Whether two accesses of one region (a read and a write, or writes of different kinds) may
/// touch the same dword.
pub(super) fn lds_conflict(uses: &[(LdsUse, Option<Vec<u32>>)]) -> bool {
    for (i, (a, da)) in uses.iter().enumerate() {
        for (b, db) in &uses[i + 1..] {
            let ordered = match (a, b) {
                (LdsUse::Read, LdsUse::Read) => false,
                (LdsUse::Atomic(x), LdsUse::Atomic(y)) => x != y,
                _ => true,
            };
            if !ordered {
                continue;
            }
            match (da, db) {
                (Some(x), Some(y)) if !x.iter().any(|d| y.contains(d)) => {}
                _ => return true,
            }
        }
    }
    false
}

/// Whether `VICTORY_LDS_EXACT=1` is active for this translation.
pub(super) fn lds_exact_on() -> bool {
    std::env::var_os("VICTORY_LDS_EXACT").is_some_and(|v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::{LdsUse, lds_conflict, lds_use};

    #[test]
    fn kinds() {
        assert_eq!(lds_use("ds_read_b32"), LdsUse::Read);
        assert_eq!(lds_use("ds_read2_b32"), LdsUse::Read);
        assert_eq!(lds_use("ds_write_b32"), LdsUse::Write);
        assert_eq!(lds_use("ds_add_u32"), lds_use("ds_add_rtn_u32"));
        assert_eq!(lds_use("ds_add_u32"), LdsUse::Atomic("add_u32".into()));
        assert_ne!(lds_use("ds_add_u32"), lds_use("ds_max_u32"));
        // not order-free: exchange, compare-store, wrapping increments
        assert_eq!(lds_use("ds_wrxchg_rtn_b32"), LdsUse::Write);
        assert_eq!(lds_use("ds_cmpst_b32"), LdsUse::Write);
        assert_eq!(lds_use("ds_inc_u32"), LdsUse::Write);
        assert_eq!(lds_use("ds_write_addtid_b32"), LdsUse::Write);
        assert_eq!(lds_use("ds_add_src2_u32"), LdsUse::Write);
    }

    #[test]
    fn conflicts() {
        let add = || LdsUse::Atomic("add_u32".into());
        // disjoint dwords: read of 0 and add to 4/5
        assert!(!lds_conflict(&[
            (LdsUse::Read, Some(vec![0])),
            (add(), Some(vec![4])),
            (add(), Some(vec![5])),
        ]));
        // same kind of order-free atomic on the same dword: order does not matter
        assert!(!lds_conflict(&[(add(), Some(vec![4])), (add(), Some(vec![4]))]));
        // different kinds on the same dword, or a read of a dword an atomic touches
        assert!(lds_conflict(&[
            (add(), Some(vec![4])),
            (LdsUse::Atomic("max_u32".into()), Some(vec![4])),
        ]));
        assert!(lds_conflict(&[
            (LdsUse::Read, Some(vec![4])),
            (add(), Some(vec![4])),
        ]));
        // unknown address overlaps any non-read
        assert!(lds_conflict(&[(LdsUse::Read, None), (add(), Some(vec![4]))]));
        assert!(!lds_conflict(&[(LdsUse::Read, None), (LdsUse::Read, None)]));
    }
}
