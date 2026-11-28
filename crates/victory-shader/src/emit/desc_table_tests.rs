//! Descriptors typed by the console compiler's table of descriptor loads
//! (`VICTORY_DESC_TABLE=1`): synthetic GFX10 compute programs, hand-encoded,
//! lowered with and without a table entry for their descriptor load, checked
//! by the kinds of the heap handles they make.

use super::lower::{Lowered, Parts, lower};
use crate::native::{
    CLASS_UAV, ComputeIo, DescLoad, HwStage, KIND_CUBE, KIND_CUBE_ARRAY, KIND_TYPED_BUFFER,
    NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_LGKM0: u32 = 0xBF8C_C07F;
const UAV: u32 = 0x1000;

/// A wave32 compute program of one group of 32 threads (ids in v0..v2) with
/// a descriptor table in s4; `body` follows `s_mov_b32 s5, 0` (at 0) and its
/// loads, the first at byte 4.
fn native(body: &[u32], used: Vec<UsedResource>) -> NativeProgram {
    let mut words = vec![0xBE85_0380]; // s_mov_b32 s5, 0
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 0,
        }],
        used,
        io: StageIo::Cs(ComputeIo {
            // 5 user SGPRs (s0..s4), thread ids in v0..v2.
            rsrc2: 5 << 1 | 2 << 11,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn range(kind: ResourceType, table_offset_dwords: u32, dwords: u8, stride: u32) -> UsedResource {
    UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data: 4,
        slot: 0,
    }
}

/// `native` lowered with `loads` as its table and the switch at `on`.
fn lowered(native: &NativeProgram, on: bool, loads: Vec<DescLoad>) -> Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    super::with_desc_table(on, || {
        super::with_desc_loads(loads, || {
            lower(&Parts {
                native,
                p: &p,
                st: &st,
                io: &io,
                res: &res,
                inputs: vec![],
                outputs: vec![],
                prims: vec![],
                mesh_stride: 0,
                ieee_mode: false,
            })
        })
    })
    .unwrap()
}

fn entry(offset: u32, class: u8, kind: u8) -> DescLoad {
    DescLoad {
        offset,
        dynamic: false,
        class,
        kind,
        register: 7,
        space: 1,
    }
}

/// `s_load_dwordx4 s[8:11], s[4:5], null` (a buffer descriptor), then
/// `buffer_atomic_add v1, v0, s[8:11], 0 idxen` with `offset`.
fn typed_atomic_program(offset: u32) -> NativeProgram {
    let atomic_add = 0x32; // MUBUF buffer_atomic_add
    native(
        &[
            0xF408_0202,
            0xFA00_0000,
            S_WAITCNT_LGKM0,
            0xE000_0000 | atomic_add << 18 | 1 << 13 | offset,
            // vaddr v0, vdata v1, s[8:11], soffset 0 (inline constant).
            0x8002_0100,
        ],
        vec![range(ResourceType::Uav, 0, 4, 4)],
    )
}

#[test]
fn hand_encodings_decode_as_meant() {
    let names = |n: &NativeProgram| -> Vec<&'static str> {
        crate::gfx10::decode(&n.code)
            .unwrap()
            .iter()
            .map(|i| i.name().unwrap_or("?"))
            .collect()
    };
    assert_eq!(
        names(&typed_atomic_program(0)),
        [
            "s_mov_b32",
            "s_load_dwordx4",
            "s_waitcnt",
            "buffer_atomic_add",
            "s_endpgm"
        ]
    );
    assert_eq!(
        names(&cube_program()),
        [
            "s_mov_b32",
            "s_load_dwordx8",
            "s_load_dwordx4",
            "s_waitcnt",
            "image_sample_lz",
            "s_endpgm"
        ]
    );
}

#[test]
fn an_atomic_on_a_typed_buffer_uav_uses_a_typed_handle() {
    let n = typed_atomic_program(0);
    let table = vec![entry(4, CLASS_UAV, KIND_TYPED_BUFFER)];
    // Without the switch (or the entry): a raw or structured view.
    for (on, loads) in [(false, table.clone()), (true, vec![])] {
        let l = lowered(&n, on, loads);
        assert_eq!(l.inspect.atomic_bin_op_calls, 1);
        assert!(
            l.inspect
                .handle_props
                .iter()
                .all(|&(k, _)| k & 0xFFF == 11 || k & 0xFFF == 12),
            "{:?}",
            l.inspect.handle_props
        );
    }
    // With it: one uint32 per element of a typed UAV.
    let l = lowered(&n, true, table);
    assert_eq!(l.inspect.atomic_bin_op_calls, 1);
    assert_eq!(l.inspect.handle_props, [(10 | UAV, 0x105)]);
}

#[test]
fn a_typed_atomic_at_a_byte_offset_reads_that_element() {
    // offset:8 on 4-byte elements: element index + 2. Translates with the
    // typed handle (the element arithmetic is in the module).
    let n = typed_atomic_program(8);
    let l = lowered(&n, true, vec![entry(4, CLASS_UAV, KIND_TYPED_BUFFER)]);
    assert_eq!(l.inspect.handle_props, [(10 | UAV, 0x105)]);
    // A table entry of another kind or class changes nothing.
    for d in [
        entry(4, CLASS_UAV, 11),
        entry(4, 0, KIND_TYPED_BUFFER),
        entry(12, CLASS_UAV, 10),
    ] {
        let l = lowered(&n, true, vec![d]);
        assert_ne!(l.inspect.handle_props, [(10 | UAV, 0x105)], "{d:?}");
    }
}

/// An image descriptor in s[8:15] (table dword 0) and a sampler in s[16:19]
/// (dword 8), then `image_sample_lz v[4:7], v[0:2], s[8:15], s[16:19]
/// dmask:0xf dim:2D_ARRAY`: u, v, layer.
fn cube_program() -> NativeProgram {
    let sample_lz = 0x27; // MIMG image_sample_lz
    native(
        &[
            0xF40C_0202,
            0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], null (at 4)
            0xF408_0402,
            0xFA00_0020, // s_load_dwordx4 s[16:19], s[4:5], 0x20 (at 12)
            S_WAITCNT_LGKM0,
            // MIMG: opcode, dmask 0xf, dim 5 (2D_ARRAY).
            0xF000_0000 | sample_lz << 18 | 0xF << 8 | 5 << 3,
            // vaddr v0, vdata v4, srsrc s8 (2), ssamp s16 (4).
            4 << 21 | 2 << 16 | 4 << 8,
        ],
        vec![
            range(ResourceType::Srv, 0, 8, 0),
            range(ResourceType::Sampler, 8, 4, 0),
        ],
    )
}

/// The view handle kinds (samplers left out).
fn views(l: &Lowered) -> Vec<u32> {
    l.inspect
        .handle_props
        .iter()
        .map(|&(k, _)| k & 0xFFFF)
        .filter(|&k| k & 0xFFF != 14)
        .collect()
}

#[test]
fn a_cube_array_sampled_as_a_2d_array_is_sampled_as_a_cube_array() {
    let n = cube_program();
    let table = vec![entry(4, 0, KIND_CUBE_ARRAY)];
    assert_eq!(views(&lowered(&n, false, table.clone())), [7]);
    assert_eq!(views(&lowered(&n, true, vec![])), [7]);
    assert_eq!(views(&lowered(&n, true, table)), [9]);
    // A cube (one, its faces as the layers) as a cube.
    assert_eq!(views(&lowered(&n, true, vec![entry(4, 0, KIND_CUBE)])), [5]);
    // A table that says 2D array keeps it.
    assert_eq!(views(&lowered(&n, true, vec![entry(4, 0, 7)])), [7]);
}

/// `typed_atomic_program`'s descriptor read first with `buffer_load_format_x
/// v2, v0, s[8:11], 0 idxen`, then changed with the atomic.
fn typed_load_and_atomic_program() -> NativeProgram {
    let atomic_add = 0x32; // MUBUF buffer_atomic_add
    native(
        &[
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null (at 4)
            S_WAITCNT_LGKM0,
            0xE000_2000, // buffer_load_format_x (opcode 0), idxen
            0x8002_0200, // vaddr v0, vdata v2, s[8:11], soffset 0
            0xE000_0000 | atomic_add << 18 | 1 << 13,
            0x8002_0100, // vaddr v0, vdata v1
        ],
        vec![range(ResourceType::Uav, 0, 4, 4)],
    )
}

/// [`lowered`] with `VICTORY_UINT_ATOMIC_VIEWS` at `uint`.
fn lowered_uint(native: &NativeProgram, uint: bool, loads: Vec<DescLoad>) -> Lowered {
    super::with_uint_atomic_views(uint, || lowered(native, true, loads))
}

#[test]
fn typed_atomics_report_their_places_for_integer_views() {
    let n = typed_load_and_atomic_program();
    assert_eq!(
        crate::gfx10::decode(&n.code)
            .unwrap()
            .iter()
            .map(|i| i.name().unwrap_or("?"))
            .collect::<Vec<_>>(),
        [
            "s_mov_b32",
            "s_load_dwordx4",
            "s_waitcnt",
            "buffer_load_format_x",
            "buffer_atomic_add",
            "s_endpgm"
        ]
    );
    let table = vec![entry(4, CLASS_UAV, KIND_TYPED_BUFFER)];
    // Off: no places; the typed load reads floats (the host's R32_FLOAT view).
    let off = lowered_uint(&n, false, table.clone());
    assert!(off.uint_views.is_empty());
    assert!(
        off.inspect.handle_props.contains(&(10 | UAV, 0x409)),
        "{:?}",
        off.inspect.handle_props
    );
    // On: the table's place (root slot 0, dword 0), and every typed access
    // there moves integers (the host's R32_UINT view).
    let on = lowered_uint(&n, true, table);
    assert_eq!(on.uint_views, [(0, 0)]);
    assert!(
        on.inspect.handle_props.contains(&(10 | UAV, 0x105)),
        "{:?}",
        on.inspect.handle_props
    );
    assert!(
        on.inspect.handle_props.contains(&(10 | UAV, 0x405)),
        "{:?}",
        on.inspect.handle_props
    );
    assert!(
        !on.inspect.handle_props.contains(&(10 | UAV, 0x409)),
        "{:?}",
        on.inspect.handle_props
    );
    // Without the table (or with `VICTORY_DESC_TABLE` off) there is nothing to report.
    assert!(lowered_uint(&n, true, vec![]).uint_views.is_empty());
    let no_table = super::with_uint_atomic_views(true, || {
        lowered(&n, false, vec![entry(4, CLASS_UAV, KIND_TYPED_BUFFER)])
    });
    assert!(no_table.uint_views.is_empty());
}
