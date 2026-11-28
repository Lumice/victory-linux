//! Counts console programs hit by two decoder fixes ported from
//! Slaktarn700/SlaktarnVI (ZigZagBoi1/ScarlettPort bc71157):
//!
//! - a VOP1 that takes no source (`v_nop`, `v_pipeflush`, `v_clrexcp`) whose
//!   src0 field holds a compiler hash byte 0xFF/0xF9/0xFA/0xE9/0xEA: the old
//!   decoder took the next dword for its literal or SDWA/DPP word and lost
//!   that instruction;
//! - an SGPR destination code >= 128 in a VOP1/VOP3 (now refused).
//!
//! Reads `VES1` (`early-shaders.bin`), `SGD5` (`shaders.rpf`) or raw DXBC
//! containers, read-only. Hashes are the first 16 hex digits of the
//! container's BLAKE3 (as `shader_measure` prints them).
//!
//! Usage: `vop1_hash_count <file|dir>... [--list N]`

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use victory_shader::gfx10::{self, Encoding};
use victory_shader::{Container, FourCC, HwStage, ShaderError, native_programs};

const SGD5_MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const MAX_SGD5_UNPACKED: usize = 64 << 20;

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if let Ok(entries) = fs::read_dir(path) {
        let mut kids: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        kids.sort();
        for kid in kids {
            collect_files(&kid, out);
        }
    }
}

fn inflate_raw_deflate(packed: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut out = vec![0u8; expected];
    let status = state.decompress(packed, &mut out, zlib_rs::InflateFlush::Finish).ok()?;
    (status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected).then_some(out)
}

fn containers(data: &[u8], out: &mut Vec<Vec<u8>>) {
    if data.starts_with(b"VES1") {
        let mut pos = 4usize;
        while pos + 37 <= data.len() {
            let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
            pos += 37;
            if pos + len > data.len() {
                break;
            }
            out.push(data[pos..pos + len].to_vec());
            pos += len;
        }
    } else if data.starts_with(b"DXBC") {
        out.push(data.to_vec());
    } else {
        let mut i = 4usize;
        while i + 12 <= data.len() {
            if data[i..i + 4] == SGD5_MARKER {
                let n = u32::from_le_bytes(data[i - 4..i].try_into().unwrap()) as usize;
                let n2 = u32::from_le_bytes(data[i + 4..i + 8].try_into().unwrap()) as usize;
                let unpacked = u32::from_le_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
                if n == n2
                    && n >= 12
                    && unpacked <= MAX_SGD5_UNPACKED
                    && i + n <= data.len()
                    && let Some(bytes) = inflate_raw_deflate(&data[i + 12..i + n], unpacked)
                {
                    out.push(bytes);
                    i += n;
                    continue;
                }
            }
            i += 1;
        }
    }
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

fn main() {
    let mut paths = Vec::new();
    let mut list = 20usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--list" {
            list = args.next().and_then(|v| v.parse().ok()).unwrap_or(20);
        } else {
            paths.push(PathBuf::from(a));
        }
    }
    let mut files = Vec::new();
    for p in &paths {
        collect_files(p, &mut files);
    }
    let mut seen = HashSet::new();
    let (mut programs, mut decoded, mut other_errors) = (0usize, 0usize, 0usize);
    // stage -> (programs hit, instructions hit)
    let mut hits: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut by_op: BTreeMap<(&str, u32), usize> = BTreeMap::new();
    let mut hit_list: Vec<(String, &str, usize)> = Vec::new();
    let mut sgpr_refused: Vec<(String, &str)> = Vec::new();
    // Every VOP1 without a source, by (name, src0): what the field holds.
    let mut no_source: BTreeMap<(&str, u32), usize> = BTreeMap::new();
    for file in files {
        let Ok(data) = fs::read(&file) else {
            eprintln!("warning: cannot read {}", file.display());
            continue;
        };
        let mut cs = Vec::new();
        containers(&data, &mut cs);
        for bytes in cs {
            let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
            if !seen.insert(hash.clone()) {
                continue;
            }
            let Ok(c) = Container::parse(&bytes) else { continue };
            let Some(dxil) = c.part(FourCC::DXIL) else { continue };
            let Ok(progs) = native_programs(dxil.data) else { continue };
            for native in progs {
                programs += 1;
                let st = stage(native.stage);
                let code = native.patched_code();
                match gfx10::decode(&code) {
                    Ok(insts) => {
                        decoded += 1;
                        let mut n = 0;
                        for inst in &insts {
                            let src0 = inst.words[0] & 0x1FF;
                            if inst.encoding == Encoding::Vop1 && matches!(inst.opcode, 0x000 | 0x01B | 0x041) {
                                *no_source.entry((inst.name().unwrap_or("?"), src0)).or_default() += 1;
                            }
                            if inst.encoding == Encoding::Vop1
                                && matches!(inst.opcode, 0x000 | 0x01B | 0x041)
                                && matches!(src0, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA)
                            {
                                n += 1;
                                *by_op.entry((inst.name().unwrap_or("?"), src0)).or_default() += 1;
                            }
                        }
                        if n > 0 {
                            let e = hits.entry(st).or_default();
                            e.0 += 1;
                            e.1 += n;
                            hit_list.push((hash.clone(), st, n));
                        }
                    }
                    Err(ShaderError::Isa {
                        reason: "an SGPR destination past exec_hi",
                        ..
                    }) => {
                        sgpr_refused.push((hash.clone(), st));
                    }
                    Err(_) => other_errors += 1,
                }
            }
        }
    }
    println!("containers {}  programs {programs}  decoded {decoded}  other decode errors {other_errors}", seen.len());
    let total: usize = hits.values().map(|h| h.0).sum();
    println!("VOP1-with-hash programs: {total} ({} instructions)", hits.values().map(|h| h.1).sum::<usize>());
    for (st, (p, n)) in &hits {
        println!("  {st}: {p} programs, {n} instructions");
    }
    for ((name, src0), n) in &by_op {
        println!("  {name} src0={src0:#04x}: {n}");
    }
    hit_list.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    for (h, st, n) in hit_list.iter().take(list) {
        println!("  hit {h} {st} x{n}");
    }
    let mut ns: Vec<_> = no_source.iter().collect();
    ns.sort_by(|a, b| b.1.cmp(a.1));
    println!(
        "VOP1s without a source: {} ({} distinct src0 values); most common:",
        no_source.values().sum::<usize>(),
        ns.len()
    );
    for ((name, src0), n) in ns.iter().take(8) {
        println!("  {name} src0={src0:#05x}: {n}");
    }
    println!("SGPR destination >= 128 (now refused): {}", sgpr_refused.len());
    for (h, st) in sgpr_refused.iter().take(list) {
        println!("  refused {h} {st}");
    }
}
