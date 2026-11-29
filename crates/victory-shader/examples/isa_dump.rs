//! Prints `victory-shader`'s view of the GFX10 code in console shader
//! containers, one line per instruction, for diffing against another
//! disassembler.
//!
//! ```text
//! isa_dump [--extract DIR] [--out DIR] [--only HASH,...] <VES1|cdxil|dir>...
//! ```
//!
//! Inputs are `VES1` bundles (`early-shaders.bin`), raw `DXBC` containers
//! (`.cdxil`) or directories of them. Each container is named by the first
//! 16 hex digits of its BLAKE3 hash. `--extract` writes each container as
//! `<hash>.cdxil`; `--out` writes `<hash>.ours`:
//!
//! ```text
//! # prog <index> stage=<VS|PS|...> wave64=<0|1> code=<bytes>
//! <offset hex> <dwords> <name or ?enc:opcode> <dword hex ...> | <SP3 text>
//! ! <decode error>
//! ```
//!
//! Offsets are bytes from the start of that program's code. The listed code
//! is the code as stored (not the export-patched copy the runtime uses).

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use victory_shader::gfx10;
use victory_shader::native::{NativeProgram, StageIo, float_mode_of};
use victory_shader::{Container, FourCC, HwStage, native_programs};

fn main() {
    let mut extract = None;
    let mut out = None;
    let mut only = HashSet::new();
    let mut res = false;
    let mut translate = false;
    let mut inputs = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--extract" => extract = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--res" => res = true,
            "--translate" => translate = true,
            "--only" => {
                only.extend(
                    args.next()
                        .unwrap_or_default()
                        .split(',')
                        .map(str::to_owned),
                );
            }
            "-h" | "--help" => {
                eprintln!(
                    "usage: isa_dump [--extract DIR] [--out DIR] [--only HASH,...] <input>..."
                );
                return;
            }
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    if translate {
        // The host the translation is for, as `shader_measure` sets it: 32-lane waves, native
        // 16-bit, no view limit (`VICTORY_HOST_WAVE`, `VICTORY_HOST_NATIVE_16BIT`,
        // `VICTORY_VIEW_LIMIT` change them). Without a host wave the wave64 forms are not tried.
        let env = |name: &str| std::env::var(name).ok();
        victory_shader::emit::set_host_max_wave(env("VICTORY_HOST_WAVE").and_then(|v| v.trim().parse().ok()).unwrap_or(32));
        victory_shader::emit::set_host_native_16bit(env("VICTORY_HOST_NATIVE_16BIT").is_none_or(|v| v.trim() != "0"));
        victory_shader::emit::set_view_heap_limit(env("VICTORY_VIEW_LIMIT").and_then(|v| v.trim().parse().ok()).unwrap_or(999_999));
    }
    for dir in [&extract, &out].into_iter().flatten() {
        fs::create_dir_all(dir).expect("create output directory");
    }
    let mut files = Vec::new();
    for p in &inputs {
        collect(p, &mut files);
    }
    files.sort();
    let mut seen = HashSet::new();
    let (mut containers, mut programs, mut errors) = (0usize, 0usize, 0usize);
    for file in files {
        let Ok(data) = fs::read(&file) else {
            eprintln!("warning: cannot read {}", file.display());
            continue;
        };
        let blobs: Vec<std::borrow::Cow<[u8]>> = if data.starts_with(b"VES1") {
            ves1(&data).into_iter().map(Into::into).collect()
        } else if data.starts_with(b"DXBC") {
            vec![data.as_slice().into()]
        } else {
            let found = sgd5(&data);
            if found.is_empty() {
                eprintln!("note: skipping {}", file.display());
            }
            found.into_iter().map(Into::into).collect()
        };
        for blob in &blobs {
            let blob: &[u8] = blob;
            let hash = blake3::hash(blob).to_hex()[..16].to_owned();
            if (!only.is_empty() && !only.iter().any(|p| hash.starts_with(p.as_str())))
                || !seen.insert(hash.clone())
            {
                continue;
            }
            containers += 1;
            if let Some(dir) = &extract {
                fs::write(dir.join(format!("{hash}.cdxil")), blob).expect("write container");
            }
            if translate {
                eprintln!("## {hash}");
                match victory_shader::emit::translate(blob) {
                    // A fingerprint of the result, to tell which translations a switch changes.
                    Ok(shader) => eprintln!(
                        "TRANSLATE-OK {} uint_views={:?}",
                        &blake3::hash(&shader.dxil).to_hex()[..16],
                        shader.uint_views
                    ),
                    Err(e) => eprintln!("TRANSLATE-ERR {e}"),
                }
            }
            let (text, n, e) = dump(blob, res);
            programs += n;
            errors += e;
            match &out {
                Some(dir) => fs::write(dir.join(format!("{hash}.ours")), text).expect("write dump"),
                None => print!("## {hash}\n{text}"),
            }
        }
    }
    eprintln!("{containers} containers, {programs} programs, {errors} decode errors");
}

fn collect(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if let Ok(entries) = fs::read_dir(path) {
        for e in entries.flatten() {
            collect(&e.path(), out);
        }
    }
}

/// The containers in a `VES1` bundle: 37-byte headers, each ending in the
/// container's length.
fn ves1(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut pos = 4;
    while pos + 37 <= data.len() {
        let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        let Some(blob) = data.get(pos..pos + len) else {
            break;
        };
        out.push(blob);
        pos += len;
    }
    out
}

/// Containers packed in an archive such as `shaders.rpf`: a `u32` size, the
/// `SGD5` marker `E7 DC 0D 00`, the size again, the unpacked size, then a raw
/// deflate stream (the scan `shader_measure` uses).
fn sgd5(data: &[u8]) -> Vec<Vec<u8>> {
    const MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
    let u32_at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
    let mut out = Vec::new();
    let mut i = 4;
    while i + 12 <= data.len() {
        if data[i..i + 4] == MARKER {
            let (n, n2, unpacked) = (u32_at(i - 4), u32_at(i + 4), u32_at(i + 8));
            if n == n2 && n >= 12 && unpacked <= 64 << 20 && i + n <= data.len() {
                let mut state = zlib_rs::Inflate::new(false, 15);
                let mut buf = vec![0u8; unpacked];
                if let Ok(zlib_rs::Status::StreamEnd) = state.decompress(
                    &data[i + 12..i + n],
                    &mut buf,
                    zlib_rs::InflateFlush::Finish,
                ) && state.total_out() as usize == unpacked
                    && buf.starts_with(b"DXBC")
                {
                    out.push(buf);
                    i += n;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

fn stage(s: HwStage) -> &'static str {
    match s {
        HwStage::Ls => "LS",
        HwStage::Hs => "HS",
        HwStage::Es => "ES",
        HwStage::Gs => "GS",
        HwStage::Vs => "VS",
        HwStage::Ps => "PS",
        HwStage::Ms => "MS",
        HwStage::Cs => "CS",
    }
}

/// `R` lines: each descriptor operand the resource tracker traces to a
/// scalar load: `R <load offset> <first dword> <role> <user offset> <user
/// name> dim=<MIMG dim or -> param=<layout index> root=<type> at=<byte
/// offset> dyn=<0|1>`; `R! <error>` when tracking fails.
fn resources(s: &mut String, p: &NativeProgram) {
    use victory_shader::resource::{self, Source};
    let program = match victory_shader::ir::build(&p.code, p.wave64, p.vgprs) {
        Ok(x) => x,
        Err(e) => {
            let _ = writeln!(s, "R! ir: {e}");
            return;
        }
    };
    let st = victory_shader::structure::structure(&program).ok();
    let r = match resource::track(&program, &p.layout, p.stage, st.as_ref()) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(s, "R! track: {e}");
            return;
        }
    };
    let inst = |(b, i): (usize, usize)| &program.blocks[b].insts[i];
    for d in &r.descriptors {
        let user = inst(d.site);
        let dim = match &user.fields {
            gfx10::Fields::Image { dim, .. } => dim.to_string(),
            _ => "-".into(),
        };
        for leaf in d.source.leaves() {
            let (load, first) = match leaf {
                Source::Loaded { load, first } => (*load, *first),
                other => {
                    let kind = format!("{other:?}");
                    let kind = kind.split([' ', '(', '{']).next().unwrap_or("");
                    let _ = writeln!(
                        s,
                        "R - - {:?} {:06X} {} dim={dim} source={kind}",
                        d.role,
                        user.machine.offset,
                        user.name()
                    );
                    continue;
                }
            };
            let addr = r.scalar.iter().find(|x| x.0 == load).map(|x| x.1);
            let (param, root, at, dynamic) = match addr {
                Some(a) if a.param < p.layout.len() => (
                    a.param.to_string(),
                    format!("{:?}", p.layout[a.param].root),
                    a.offset,
                    u8::from(a.dynamic.is_some()),
                ),
                Some(a) => (
                    if a.param == resource::CODE {
                        "code"
                    } else {
                        "memory"
                    }
                    .into(),
                    "-".into(),
                    a.offset,
                    u8::from(a.dynamic.is_some()),
                ),
                None => ("?".into(), "-".into(), 0, 0),
            };
            let _ = writeln!(
                s,
                "R {:06X} {first} {:?} {:06X} {} dim={dim} param={param} root={root} at={at} dyn={dynamic}",
                inst(load).machine.offset,
                d.role,
                user.machine.offset,
                user.name()
            );
        }
    }
}

/// `@ key value` lines: what the runtime reads from the stage data.
fn meta(s: &mut String, p: &NativeProgram, float_mode: Option<u32>) {
    let _ = writeln!(s, "@ num_vgprs {}", p.vgprs);
    let _ = writeln!(s, "@ enable_wave32 {}", u8::from(!p.wave64));
    if let Some(m) = float_mode {
        let _ = writeln!(s, "@ float_mode {m}");
    }
    for (i, l) in p.layout.iter().enumerate() {
        let _ = writeln!(
            s,
            "@ rootsig_layout[{i}] root_type={:?} table_offset_dwords={} num_user_regs={} resource_base_register={} allocated_offset={} orig_rootsig_slot_id={}",
            l.root, l.table_offset_dwords, l.sgprs, l.base_register, l.user_data, l.slot
        );
    }
    for (i, u) in p.used.iter().enumerate() {
        let _ = writeln!(
            s,
            "@ used_resource[{i}] resource_type={:?} root_type={:?} table_offset_dwords={} descriptor_reg_count={} resource_lower_bound={} allocated_offset={} orig_rootsig_slot_id={} resource_stride={}",
            u.kind,
            u.root,
            u.table_offset_dwords,
            u.dwords,
            u.lower_bound,
            u.user_data,
            u.slot,
            u.stride
        );
    }
    match &p.io {
        StageIo::None => {}
        StageIo::Vs { inputs, outputs } => {
            for (i, v) in inputs.iter().enumerate() {
                let _ = writeln!(
                    s,
                    "@ input_semantic[{i}] usage={:?} usage_idx={} channel_mask={} data_vgpr={}",
                    v.usage, v.row, v.mask, v.vgpr
                );
            }
            outputs_meta(s, outputs);
        }
        StageIo::Ps {
            inputs,
            input_addr,
            db_shader_control,
            patches,
        } => {
            for (i, v) in inputs.iter().enumerate() {
                let _ = writeln!(
                    s,
                    "@ input_semantic[{i}] usage={:?} usage_idx={} channel_mask={} input_idx={} flat_shade={} fp16_mode={} fp16_pack2={} usage_idx2={}",
                    v.usage,
                    v.row,
                    v.mask,
                    v.attr,
                    u8::from(v.flat),
                    u8::from(v.fp16),
                    u8::from(v.pack2),
                    v.row2
                );
            }
            let _ = writeln!(s, "@ reg_spi_ps_input_addr {input_addr}");
            let _ = writeln!(s, "@ reg_db_shader_control {db_shader_control}");
            for e in patches {
                let code: Vec<String> = e.code.iter().map(|w| format!("{w:#x}")).collect();
                let _ = writeln!(
                    s,
                    "@ export_patch mrt={} offset={} code={}",
                    e.mrt,
                    e.offset,
                    code.join(",")
                );
            }
        }
        StageIo::Cs(c) => {
            let _ = writeln!(s, "@ reg_compute_pgm_rsrc2 {}", c.rsrc2);
            let _ = writeln!(
                s,
                "@ num_threads {},{},{}",
                c.threads[0], c.threads[1], c.threads[2]
            );
        }
        StageIo::Ms(m) => {
            outputs_meta(s, &m.outputs);
            let _ = writeln!(s, "@ reg_pa_cl_vs_out_cntl {}", m.clip_cntl);
            let _ = writeln!(
                s,
                "@ mesh threads={} max_vertices={} max_primitives={} topology={} lds={}",
                m.threads, m.max_vertices, m.max_primitives, m.topology, m.lds_bytes
            );
        }
    }
}

fn outputs_meta(s: &mut String, outputs: &[victory_shader::native::VsOutput]) {
    for (i, v) in outputs.iter().enumerate() {
        let _ = writeln!(
            s,
            "@ output_semantic[{i}] usage={:?} usage_idx={} param_idx={} fp16_mode={} fp16_pack2={}",
            v.usage,
            v.row,
            v.param,
            u8::from(v.fp16),
            u8::from(v.pack2)
        );
    }
}

/// The dump text, the number of programs and the number of decode errors.
fn dump(blob: &[u8], res: bool) -> (String, usize, usize) {
    let mut s = String::new();
    let container = Container::parse(blob);
    let part = container
        .as_ref()
        .ok()
        .and_then(|c| c.part(FourCC::DXIL))
        .map_or(&[][..], |p| p.data);
    let progs = match &container {
        Ok(c) => match c.part(FourCC::DXIL).map(|p| native_programs(p.data)) {
            Some(Ok(p)) => p,
            Some(Err(e)) => {
                let _ = writeln!(s, "! native programs: {e}");
                return (s, 0, 1);
            }
            None => {
                let _ = writeln!(s, "! no DXIL part");
                return (s, 0, 1);
            }
        },
        Err(e) => {
            let _ = writeln!(s, "! container: {e}");
            return (s, 0, 1);
        }
    };
    let mut errors = 0;
    for (i, p) in progs.iter().enumerate() {
        let _ = writeln!(
            s,
            "# prog {i} stage={} wave64={} code={}",
            stage(p.stage),
            u8::from(p.wave64),
            p.code.len()
        );
        meta(&mut s, p, float_mode_of(part, p.stage));
        if res {
            resources(&mut s, p);
        }
        match gfx10::decode(&p.code) {
            Ok(insts) => {
                for inst in insts {
                    let name = inst.name().map_or_else(
                        || format!("?{:?}:{:#x}", inst.encoding, inst.opcode),
                        str::to_owned,
                    );
                    let words: Vec<String> =
                        inst.words.iter().map(|w| format!("{w:08X}")).collect();
                    let _ = writeln!(
                        s,
                        "{:06X} {} {name} {} | {}",
                        inst.offset,
                        inst.words.len(),
                        words.join(" "),
                        inst.text(p.wave64)
                    );
                }
            }
            Err(e) => {
                errors += 1;
                let _ = writeln!(s, "! {e}");
            }
        }
    }
    (s, progs.len(), errors)
}
