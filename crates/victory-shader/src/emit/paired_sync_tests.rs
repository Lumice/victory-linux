//! `VICTORY_PAIRED_LDS_SYNC` and `VICTORY_WRITELANE_ALL`: what the lowering makes of a
//! console wave64 program on a host of 32-lane waves (the paired form, [`super::paired`]) and
//! of a wave32 one. Runs on every host; the same programs run on the device in
//! `wave64_tests` (Windows).

use super::{HostShader, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
// Operands as the hardware numbers them: SGPR n is n, VCC 106, EXEC 126, an inline integer n
// 128 + n, a literal (the next dword) 255, VGPR n 256 + n.
const VCC: u32 = 106;
const EXEC: u32 = 126;
const LIT: u32 = 255;

const fn v(n: u32) -> u32 {
    256 + n
}
const fn k(n: u32) -> u32 {
    128 + n
}
const fn sop1(op: u32, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | op << 8 | src0
}
const fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | imm as u16 as u32
}
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}
const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
}
const fn vop3(op: u32, dst: u32, src0: u32, src1: u32) -> [u32; 2] {
    [0xD400_0000 | op << 16 | dst, src0 | src1 << 9]
}
const fn ds(op: u32, vdst: u32, addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0xD800_0000 | op << 18 | offset, vdst << 24 | data << 8 | addr]
}

/// `v<regs>` stored as each thread's dwords of the UAV in s[8:11], the thread index times 16 on.
fn stores(regs: [u32; 4]) -> Vec<u32> {
    let mut w = vec![vop2(0x1A, 15, k(4), 0)]; // v_lshlrev_b32 v15, 4, v0
    for (n, r) in regs.into_iter().enumerate() {
        // buffer_store_dword v<r>, v15, s[8:11], 0 offen offset:4n
        w.extend([0xE070_1000 | (4 * n as u32), 0x8002_0000 | (r << 8) | 15]);
    }
    w
}

/// A compute program with 4 root constants in s0..s3 and a raw UAV's descriptor in s[8:11],
/// then `body`; `lds` bytes of LDS.
pub(super) fn native_with(body: &[u32], wave64: bool, threads: u32, lds: u32) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1 | lds.div_ceil(512) << 15, // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// `native` in the paired form on a host of 32-lane waves.
/// (with the `dx.op.barrier` modes of its lowering)
fn paired(native: &NativeProgram) -> (HostShader, Vec<u32>) {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let io = io::raise(&p, native).expect("io::raise");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let r = super::paired(&c, native, &p, &io, &res);
    lower::TEST_HOST_WAVE.set(was);
    let (shader, wave) = r.expect("the paired form");
    assert_eq!(wave, Some(32));
    (shader, super::LAST_BARRIER_MODES.take())
}

/// The `CS_GenerateShadowMasks_HairOnly` (`0a5ecfee6b79e13b`) shape: every lane writes 7 to
/// its LDS dword; lanes 0-15 then write 100 + n to theirs under `s_and_saveexec_b64` (a
/// guarded write: the host threads outside the guard skip it); after EXEC is restored every
/// lane reads dword n & 15 (written by lanes 0-15, so upper lanes read lower threads' writes)
/// and its own dword, then writes 7 to its own again.
pub(super) fn hair_only_shape() -> Vec<u32> {
    let mut w = vec![
        vop2(0x1A, 1, k(2), 0), // v_lshlrev_b32 v1, 2, v0: this lane's dword
        vop1(0x01, 2, k(7)),    // v_mov_b32 v2, 7
    ];
    w.extend(ds(0x0D, 0, 1, 2, 0)); // ds_write_b32 v1, v2: every lane
    w.extend([
        vop2(0x25, 4, LIT, 0), // v_add_nc_u32 v4, 100, v0
        100,
        vop2(0x1B, 5, k(15), 0), // v_and_b32 v5, 15, v0
        vop2(0x1A, 5, k(2), 5),  // v_lshlrev_b32 v5, 2, v5: dword n & 15
        vopc(0xC4, k(16), 0),    // v_cmp_gt_u32 vcc, 16, v0: lanes 0-15
        sop1(0x24, 12, VCC),     // s_and_saveexec_b64 s[12:13], vcc
        sopp(0x08, 2),           // s_cbranch_execz past the write
    ]);
    w.extend(ds(0x0D, 0, 1, 4, 0)); // ds_write_b32 v1, v4: lanes 0-15 only
    w.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]
    w.extend(ds(0x36, 3, 5, 0, 0)); // ds_read_b32 v3, v5: under the wider EXEC
    w.extend(ds(0x36, 6, 1, 0, 0)); // ds_read_b32 v6, v1
    w.extend(ds(0x0D, 0, 1, 2, 0)); // ds_write_b32 v1, v2: straight on, no branch between
    w.extend(stores([3, 6, 5, 4]));
    w
}

fn paired_lds_sync(on: bool, threads: u32) -> (HostShader, Vec<u32>) {
    let native = native_with(&hair_only_shape(), true, threads, 512);
    super::with_shader_paired_lds_sync(on, || paired(&native))
}

#[test]
fn paired_lds_sync_switch_is_part_of_the_translation_and_off_by_default() {
    let switches = env!("VICTORY_SHADER_SWITCHES");
    for name in ["VICTORY_PAIRED_LDS_SYNC", "VICTORY_WRITELANE_ALL"] {
        assert!(switches.contains(name), "missing {name} in {switches}");
    }
    assert!(!super::shader_paired_lds_sync(), "VICTORY_PAIRED_LDS_SYNC must default off");
    assert!(!super::shader_writelane_all(), "VICTORY_WRITELANE_ALL must default off");
}

/// Off: the paired form only fences each LDS access (`dx.op.barrier` mode 8, no wait). On,
/// in a group of one console wave: the accesses past a branch get a group barrier (mode 9:
/// wait for the group plus LDS fence): the guarded write, the read after the guarded write's
/// join (the triage's race), and the program's first access; the read right after a read
/// gets nothing either way, and the write that follows in the same straight-line block keeps
/// the fence alone.
#[test]
fn paired_lds_sync_meets_after_a_guarded_write_only() {
    let (off, off_modes) = paired_lds_sync(false, 64);
    assert_eq!(off_modes, vec![8, 8, 8, 8], "legacy: fences only");
    let (on, on_modes) = paired_lds_sync(true, 64);
    assert_eq!(on_modes, vec![9, 9, 9, 8], "group barriers past branches");
    assert_ne!(off.dxil, on.dxil);
}

/// A group of two console waves: their host waves may take different branches, so a group
/// barrier inside the program could wait for threads that never come. The switch leaves such
/// programs as they were.
#[test]
fn paired_lds_sync_leaves_groups_of_several_waves_alone() {
    let (off, off_modes) = paired_lds_sync(false, 128);
    let (on, on_modes) = paired_lds_sync(true, 128);
    assert!(!off_modes.is_empty());
    assert_eq!(on_modes, off_modes);
    assert_eq!(on.dxil, off.dxil);
}

/// `v_writelane_b32 v6, s1, 45` while EXEC holds only the lanes below s0. The ISA (§12.12,
/// opcode 865) writes the lane whatever EXEC holds; legacy lowering kept lane 45's old value
/// when it was outside EXEC. With `narrow` unset EXEC is full and the switch changes nothing.
pub(super) fn write_lane(narrow: bool) -> Vec<u32> {
    let mut w = vec![vop1(0x01, 6, v(0))]; // v_mov_b32 v6, v0
    if narrow {
        w.extend([
            vopc(0xC4, 0, 0),    // v_cmp_gt_u32 vcc, s0, v0
            sop1(0x24, 12, VCC), // s_and_saveexec_b64 s[12:13], vcc
        ]);
    }
    w.extend(vop3(0x361, 6, 1, k(45))); // v_writelane_b32 v6, s1, 45
    if narrow {
        w.push(sop1(0x04, EXEC, 12)); // s_mov_b64 exec, s[12:13]
    }
    w.extend(stores([6, 6, 6, 6]));
    w
}

#[test]
fn writelane_ignores_exec_with_the_switch() {
    let lower_it = |narrow: bool, on: bool| {
        let native = native_with(&write_lane(narrow), true, 64, 0);
        super::with_shader_writelane_all(on, || paired(&native).0)
    };
    assert_ne!(lower_it(true, false).dxil, lower_it(true, true).dxil, "the guard on lane 45's write is gone");
    assert_eq!(lower_it(false, false).dxil, lower_it(false, true).dxil, "full EXEC: no guard to drop");
}

/// The same outside the paired form: a console wave32 program on a 32-lane host.
#[test]
fn writelane_ignores_exec_in_wave32_too() {
    let mut w = vec![
        vop1(0x01, 6, v(0)), // v_mov_b32 v6, v0
        vopc(0xC4, 0, 0),    // v_cmp_gt_u32 vcc_lo, s0, v0
        sop1(0x3C, 12, VCC), // s_and_saveexec_b32 s12, vcc_lo
    ];
    w.extend(vop3(0x361, 6, 1, k(20))); // v_writelane_b32 v6, s1, 20
    w.push(sop1(0x03, EXEC, 12)); // s_mov_b32 exec_lo, s12
    w.extend(stores([6, 6, 6, 6]));
    let native = native_with(&w, false, 32, 0);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, &native).expect("io::raise");
    let bytes = crate::dxbc::build(&[]);
    let c = super::Container::parse(&bytes).expect("container");
    let was = lower::TEST_HOST_WAVE.replace(Some(32));
    let off = super::with_shader_writelane_all(false, || super::emit(&c, &native, &p, &st, &io, &res));
    let on = super::with_shader_writelane_all(true, || super::emit(&c, &native, &p, &st, &io, &res));
    lower::TEST_HOST_WAVE.set(was);
    assert_ne!(off.expect("off").dxil, on.expect("on").dxil);
}
