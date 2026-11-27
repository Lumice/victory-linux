//! Offline measurement and before/after comparison tool for `victory-shader`.
//!
//! Reads console shader containers from `VES1` (`early-shaders.bin`), `SGD5`
//! (`shaders.rpf`), or raw `.cdxil` / `DXBC` files, translates them with
//! `victory-shader`, collects RDNA2 source counts and 26-bucket DXIL census
//! counts, optionally validates emitted DXIL with `dxv`, and highlights the
//! heaviest shaders from `victory-gpu::cardmeter` console logs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use victory_shader::emit::{self, census};
use victory_shader::gfx10::{self, Fields};
use victory_shader::{Container, FourCC, HwStage, native_programs};

const SGD5_MARKER: [u8; 4] = 0x000D_DCE7_u32.to_le_bytes();
const MAX_SGD5_UNPACKED: usize = 64 << 20;

const RDNA_KINDS: [&str; 19] = [
    "c_total",
    "c_valu",
    "c_sop",
    "c_smem",
    "c_buffer",
    "c_image",
    "c_ds",
    "c_sopp",
    "c_other",
    "c_minmax",
    "c_med3",
    "c_trig",
    "c_div_scale",
    "c_f16",
    "c_pk16",
    "c_sbuf_wide",
    "c_barrier",
    "c_mem_flat",
    "c_loops",
];

struct ShaderInput {
    hash: String,
    bytes: Vec<u8>,
}

#[derive(Clone)]
struct Row {
    hash: String,
    stage: String,
    wave64: u8,
    ok: bool,
    err: String,
    dxil_bytes: usize,
    rdna: [u32; RDNA_KINDS.len()],
    dxil: [u32; census::KINDS.len()],
    peak_live: u32,
    max_block_phis: u32,
    uav_barriers: u32,
    paired: u8,
    split_lds: u8,
    priv_mem_bytes: u32,
    dxv: String,
}

#[derive(Default)]
struct Config {
    inputs: Vec<PathBuf>,
    heavy_logs: Vec<PathBuf>,
    only: HashSet<String>,
    out_tsv: Option<PathBuf>,
    dump_dxil: Option<PathBuf>,
    dxv: Option<PathBuf>,
    dxv_scope: DxvScope,
    jobs: usize,
    host_wave: u32,
    native_16bit: bool,
    view_limit: u32,
    top_n: usize,
    compare: Option<(PathBuf, PathBuf)>,
    limit: Option<usize>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum DxvScope {
    #[default]
    None,
    Heavy,
    All,
    Sample(usize),
}

fn parse_args() -> Result<Config, String> {
    let mut cfg = Config {
        jobs: 4,
        host_wave: std::env::var("VICTORY_HOST_WAVE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(32),
        native_16bit: std::env::var("VICTORY_HOST_NATIVE_16BIT")
            .ok()
            .map(|v| v.trim() != "0")
            .unwrap_or(true),
        view_limit: std::env::var("VICTORY_VIEW_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(999_999),
        top_n: 15,
        ..Config::default()
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "--heavy-log" => cfg.heavy_logs.push(PathBuf::from(next(&mut i, a)?)),
            "--out" => cfg.out_tsv = Some(PathBuf::from(next(&mut i, a)?)),
            "--dump-dxil" => cfg.dump_dxil = Some(PathBuf::from(next(&mut i, a)?)),
            "--dxv" => cfg.dxv = Some(PathBuf::from(next(&mut i, a)?)),
            "--validate" => {
                let v = next(&mut i, a)?;
                cfg.dxv_scope = match v.as_str() {
                    "none" => DxvScope::None,
                    "heavy" => DxvScope::Heavy,
                    "all" => DxvScope::All,
                    other => DxvScope::Sample(
                        other
                            .parse()
                            .map_err(|_| format!("invalid --validate value: {other}"))?,
                    ),
                };
            }
            "--jobs" | "-j" => {
                cfg.jobs = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --jobs")?
                    .max(1);
            }
            "--host-wave" => {
                cfg.host_wave = next(&mut i, a)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --host-wave")?;
            }
            "--native-16bit" => {
                cfg.native_16bit = next(&mut i, a)?.trim() != "0";
            }
            "--view-limit" => {
                cfg.view_limit = next(&mut i, a)?
                    .parse::<u32>()
                    .map_err(|_| "invalid --view-limit")?;
            }
            "--top" => {
                cfg.top_n = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --top")?;
            }
            "--limit" => {
                cfg.limit = Some(
                    next(&mut i, a)?
                        .parse::<usize>()
                        .map_err(|_| "invalid --limit")?,
                );
            }
            "--only" => {
                for h in next(&mut i, a)?.split(',') {
                    let h = h.trim().to_ascii_lowercase();
                    if !h.is_empty() {
                        cfg.only.insert(h);
                    }
                }
            }
            "--compare" => {
                let before = PathBuf::from(next(&mut i, a)?);
                let after = PathBuf::from(next(&mut i, a)?);
                cfg.compare = Some((before, after));
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: shader_measure [OPTIONS] <VES1|SGD5|cdxil|dir>...\n\
                     Options:\n\
                       --heavy-log <console.log>  Parse cardmeter top-list hashes (repeatable)\n\
                       --out <file.tsv>           Write full per-shader TSV\n\
                       --dxv <path/to/dxv>        Offline DXIL validator binary\n\
                       --validate none|heavy|all|<N>  Which shaders to run through dxv\n\
                       --jobs <N>                 Worker threads (default: 4)\n\
                       --host-wave <N>            Host max wave width (default: 32)\n\
                       --view-limit <N>           Host view heap null slot (default: 999999)\n\
                       --only <h1,h2,...>         Only translate matching hash prefixes\n\
                       --limit <N>                Stop after N input shaders\n\
                       --top <N>                  Heavy shaders to display (default: 15)\n\
                       --compare <a.tsv> <b.tsv>  Compare two saved TSV runs"
                );
                std::process::exit(0);
            }
            _ if a.starts_with('-') => return Err(format!("unknown option: {a}")),
            _ => cfg.inputs.push(PathBuf::from(a)),
        }
        i += 1;
    }
    if cfg.dxv.is_some() && cfg.dxv_scope == DxvScope::None {
        cfg.dxv_scope = DxvScope::Heavy;
    }
    Ok(cfg)
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parses cardmeter lines (`card  10.13 ms a frame ...: [compute <hash>] / ...`)
/// from console logs and returns `hash -> max_list_ms`.
fn parse_heavy_logs(paths: &[PathBuf]) -> HashMap<String, f64> {
    let mut best: HashMap<String, f64> = HashMap::new();
    for path in paths {
        let Ok(text) = fs::read_to_string(path) else {
            eprintln!("warning: cannot read heavy log {}", path.display());
            continue;
        };
        for raw_line in text.lines() {
            if !raw_line.contains("cardmeter") || !raw_line.contains("ms a frame") {
                continue;
            }
            let line = strip_ansi(raw_line);
            let Some(pos) = line.find("cardmeter:") else {
                continue;
            };
            let rest = &line[pos + "cardmeter:".len()..];
            let Some(card_pos) = rest.find("card") else {
                continue;
            };
            let after_card = rest[card_pos + 4..].trim_start();
            let Some(ms_pos) = after_card.find(" ms a frame") else {
                continue;
            };
            let Ok(ms) = after_card[..ms_pos].trim().parse::<f64>() else {
                continue;
            };
            let Some(bracket_start) = after_card.find('[') else {
                continue;
            };
            let list_part = &after_card[bracket_start..];
            for token in list_part.split(|c: char| !c.is_ascii_hexdigit()) {
                if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
                    let h = token.to_ascii_lowercase();
                    let entry = best.entry(h).or_insert(0.0);
                    if ms > *entry {
                        *entry = ms;
                    }
                }
            }
        }
    }
    best
}

fn load_inputs(paths: &[PathBuf], only: &HashSet<String>, limit: Option<usize>) -> Vec<ShaderInput> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut files = Vec::new();
    for p in paths {
        collect_files(p, &mut files);
    }
    files.sort();
    for file in files {
        if limit.is_some_and(|n| out.len() >= n) {
            break;
        }
        let Ok(data) = fs::read(&file) else {
            eprintln!("warning: cannot read {}", file.display());
            continue;
        };
        if data.starts_with(b"VES1") {
            load_ves1(&data, only, limit, &mut seen, &mut out);
        } else if data.starts_with(b"VSH1") {
            eprintln!(
                "note: {} is a VSH1 translated-shader cache entry (already PC DXIL, not console bytecode); skipping",
                file.display()
            );
        } else if data.starts_with(b"DXBC") && Container::parse(&data).is_ok() {
            push_container(data, only, &mut seen, &mut out);
        } else {
            load_sgd5(&data, only, limit, &mut seen, &mut out);
        }
    }
    out
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if path.is_dir() {
        if let Ok(entries) = fs::read_dir(path) {
            let mut kids: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            kids.sort();
            for kid in kids {
                collect_files(&kid, out);
            }
        }
    }
}

fn push_container(
    bytes: Vec<u8>,
    only: &HashSet<String>,
    seen: &mut HashSet<String>,
    out: &mut Vec<ShaderInput>,
) {
    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
    if !only.is_empty() && !only.iter().any(|p| hash.starts_with(p.as_str())) {
        return;
    }
    if seen.insert(hash.clone()) {
        out.push(ShaderInput { hash, bytes });
    }
}

fn load_ves1(
    data: &[u8],
    only: &HashSet<String>,
    limit: Option<usize>,
    seen: &mut HashSet<String>,
    out: &mut Vec<ShaderInput>,
) {
    let mut pos = 4usize;
    while pos + 37 <= data.len() {
        if limit.is_some_and(|n| out.len() >= n) {
            break;
        }
        let len = u32::from_le_bytes(data[pos + 33..pos + 37].try_into().unwrap()) as usize;
        pos += 37;
        if pos + len > data.len() {
            break;
        }
        push_container(data[pos..pos + len].to_vec(), only, seen, out);
        pos += len;
    }
}

fn inflate_raw_deflate(packed: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(false, 15);
    let mut out = vec![0u8; expected];
    let status = state
        .decompress(packed, &mut out, zlib_rs::InflateFlush::Finish)
        .ok()?;
    if status == zlib_rs::Status::StreamEnd && state.total_out() as usize == expected {
        Some(out)
    } else {
        None
    }
}

fn load_sgd5(
    data: &[u8],
    only: &HashSet<String>,
    limit: Option<usize>,
    seen: &mut HashSet<String>,
    out: &mut Vec<ShaderInput>,
) {
    let mut i = 4usize;
    while i + 12 <= data.len() {
        if limit.is_some_and(|n| out.len() >= n) {
            break;
        }
        if data[i..i + 4] == SGD5_MARKER {
            let n = u32::from_le_bytes(data[i - 4..i].try_into().unwrap()) as usize;
            let n2 = u32::from_le_bytes(data[i + 4..i + 8].try_into().unwrap()) as usize;
            let unpacked = u32::from_le_bytes(data[i + 8..i + 12].try_into().unwrap()) as usize;
            if n == n2 && n >= 12 && unpacked <= MAX_SGD5_UNPACKED && i + n <= data.len() {
                if let Some(bytes) = inflate_raw_deflate(&data[i + 12..i + n], unpacked) {
                    push_container(bytes, only, seen, out);
                    i += n;
                    continue;
                }
            }
        }
        i += 1;
    }
}

fn stage_name(stage: HwStage) -> &'static str {
    match stage {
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

fn analyze_rdna(bytes: &[u8]) -> (String, u8, [u32; RDNA_KINDS.len()]) {
    let mut counts = [0u32; RDNA_KINDS.len()];
    let Ok(c) = Container::parse(bytes) else {
        return ("?".into(), 0, counts);
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return ("?".into(), 0, counts);
    };
    let Ok(progs) = native_programs(dxil.data) else {
        return ("?".into(), 0, counts);
    };
    let Some(native) = progs
        .into_iter()
        .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
    else {
        return ("?".into(), 0, counts);
    };
    let stage = stage_name(native.stage).to_owned();
    let wave64 = u8::from(native.wave64);
    let patched = native.patched_code();
    let Ok(insts) = gfx10::decode(&patched) else {
        return (stage, wave64, counts);
    };
    for inst in &insts {
        counts[0] += 1;
        let fields = inst.fields(native.wave64);
        let k = match &fields {
            Fields::Valu(_) => 1,
            Fields::Sop { .. } => 2,
            Fields::Smem { .. } => 3,
            Fields::Buffer { .. } | Fields::Flat { .. } => 4,
            Fields::Image { .. } => 5,
            Fields::Ds { .. } => 6,
            Fields::Sopp { .. } => 7,
            _ => 8,
        };
        counts[k] += 1;
        let name = inst.name().unwrap_or("");
        match name {
            "v_min_f32" | "v_max_f32" | "v_min3_f32" | "v_max3_f32" | "v_min_f16"
            | "v_max_f16" | "v_min3_f16" | "v_max3_f16" => counts[9] += 1,
            "v_med3_f32" | "v_med3_f16" => counts[10] += 1,
            "v_sin_f32" | "v_cos_f32" | "v_sin_f16" | "v_cos_f16" => counts[11] += 1,
            "v_div_scale_f32" | "v_div_fmas_f32" | "v_div_fixup_f32" => counts[12] += 1,
            "s_buffer_load_dwordx4" | "s_buffer_load_dwordx8" | "s_buffer_load_dwordx16" => {
                counts[15] += 1;
            }
            "s_barrier" => counts[16] += 1,
            _ => {}
        }
        if name.starts_with("v_pk_") {
            counts[14] += 1;
        } else if matches!(&fields, Fields::Valu(_))
            && (name.ends_with("_f16")
                || name.ends_with("_u16")
                || name.ends_with("_i16")
                || name.ends_with("_b16"))
        {
            counts[13] += 1;
        }
        if matches!(&fields, Fields::Flat { .. })
            || name.starts_with("s_load_dword")
        {
            counts[17] += 1;
        }
        if let Fields::Sopp { imm } = fields {
            if name.starts_with("s_branch") || name.starts_with("s_cbranch") {
                if (imm as i16) < 0 {
                    counts[18] += 1;
                }
            }
        }
    }
    (stage, wave64, counts)
}

fn validate_dxv(dxv: &Path, dxil: &[u8], hash: &str) -> String {
    let dir = std::env::temp_dir();
    let pid = std::process::id();
    let tid = format!("{:?}", std::thread::current().id());
    let safe_tid: String = tid.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let path = dir.join(format!("victory_dxv_{pid}_{safe_tid}_{hash}.dxil"));
    if fs::write(&path, dxil).is_err() {
        return "io_err".into();
    }
    let mut cmd = Command::new(dxv);
    cmd.arg(&path);
    if let Some(lib_dir) = dxv
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("lib"))
    {
        if lib_dir.is_dir() {
            cmd.env("LD_LIBRARY_PATH", lib_dir);
        }
    }
    let res = cmd.output();
    let _ = fs::remove_file(&path);
    match res {
        Ok(out) if out.status.success() => "ok".into(),
        Ok(out) => {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
            let first = combined
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
                .replace('\t', " ");
            let msg = if first.is_empty() {
                "validation failed".to_owned()
            } else {
                first
            };
            format!("FAIL: {msg}")
        }
        Err(e) => format!("exec_err: {e}"),
    }
}

fn write_tsv(path: &Path, rows: &[Row]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    write!(w, "hash\tstage\twave64\tok\tdxil_bytes\tdxv").map_err(|e| e.to_string())?;
    for k in RDNA_KINDS {
        write!(w, "\t{k}").map_err(|e| e.to_string())?;
    }
    for k in census::KINDS {
        write!(w, "\t{k}").map_err(|e| e.to_string())?;
    }
    writeln!(
        w,
        "\tpeak_live\tmax_block_phis\tuav_barriers\tpaired\tsplit_lds\tpriv_mem_bytes\terr"
    )
    .map_err(|e| e.to_string())?;
    for r in rows {
        write!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}",
            r.hash,
            r.stage,
            r.wave64,
            u8::from(r.ok),
            r.dxil_bytes,
            r.dxv
        )
        .map_err(|e| e.to_string())?;
        for v in r.rdna {
            write!(w, "\t{v}").map_err(|e| e.to_string())?;
        }
        for v in r.dxil {
            write!(w, "\t{v}").map_err(|e| e.to_string())?;
        }
        writeln!(
            w,
            "\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.peak_live,
            r.max_block_phis,
            r.uav_barriers,
            r.paired,
            r.split_lds,
            r.priv_mem_bytes,
            r.err.replace(['\t', '\n', '\r'], " ")
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn read_tsv(path: &Path) -> Result<Vec<Row>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("empty TSV")?;
    let col_idx: HashMap<&str, usize> = header
        .split('\t')
        .enumerate()
        .map(|(i, name)| (name, i))
        .collect();
    let base_end = 6 + RDNA_KINDS.len() + census::KINDS.len();
    let mut rows = Vec::new();
    for line in lines {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < base_end {
            continue;
        }
        let mut rdna = [0u32; RDNA_KINDS.len()];
        for (idx, slot) in rdna.iter_mut().enumerate() {
            *slot = cols[6 + idx].parse().unwrap_or(0);
        }
        let mut dxil = [0u32; census::KINDS.len()];
        for (idx, slot) in dxil.iter_mut().enumerate() {
            *slot = cols[6 + RDNA_KINDS.len() + idx].parse().unwrap_or(0);
        }
        let get_u32 = |name: &str| -> u32 {
            col_idx
                .get(name)
                .and_then(|&i| cols.get(i))
                .and_then(|s| s.parse().ok())
                .unwrap_or(0)
        };
        let err = col_idx
            .get("err")
            .and_then(|&i| cols.get(i))
            .copied()
            .unwrap_or("")
            .to_owned();
        rows.push(Row {
            hash: cols[0].to_owned(),
            stage: cols[1].to_owned(),
            wave64: cols[2].parse().unwrap_or(0),
            ok: cols[3] == "1",
            dxil_bytes: cols[4].parse().unwrap_or(0),
            dxv: cols[5].to_owned(),
            rdna,
            dxil,
            peak_live: get_u32("peak_live"),
            max_block_phis: get_u32("max_block_phis"),
            uav_barriers: get_u32("uav_barriers"),
            paired: get_u32("paired") as u8,
            split_lds: get_u32("split_lds") as u8,
            priv_mem_bytes: get_u32("priv_mem_bytes"),
            err,
        });
    }
    Ok(rows)
}

fn dxil_idx(name: &str) -> usize {
    census::KINDS
        .iter()
        .position(|&k| k == name)
        .expect("known census kind")
}

fn rdna_idx(name: &str) -> usize {
    RDNA_KINDS
        .iter()
        .position(|&k| k == name)
        .expect("known rdna kind")
}

fn print_summary(rows: &[Row], heavy: &HashMap<String, f64>, top_n: usize, elapsed_s: f64) {
    let ok_rows: Vec<&Row> = rows.iter().filter(|r| r.ok).collect();
    let fail_rows: Vec<&Row> = rows.iter().filter(|r| !r.ok).collect();
    let mut dxil_sum = [0u64; census::KINDS.len()];
    let mut rdna_sum = [0u64; RDNA_KINDS.len()];
    let mut bytes_sum = 0u64;
    let mut stages: BTreeMap<String, usize> = BTreeMap::new();
    let mut dxv_ok = 0usize;
    let mut dxv_fail = Vec::new();
    let mut uav_barriers_sum = 0u64;
    let mut paired_count = 0usize;
    let mut split_lds_count = 0usize;
    let mut priv_mem_shaders = 0usize;
    let mut priv_mem_sum = 0u64;
    let mut priv_mem_max = 0u32;
    let mut peak_lives: Vec<u32> = Vec::with_capacity(ok_rows.len());
    let mut max_phis: Vec<u32> = Vec::with_capacity(ok_rows.len());
    for r in &ok_rows {
        *stages.entry(r.stage.clone()).or_default() += 1;
        bytes_sum += r.dxil_bytes as u64;
        uav_barriers_sum += u64::from(r.uav_barriers);
        paired_count += usize::from(r.paired != 0);
        split_lds_count += usize::from(r.split_lds != 0);
        if r.priv_mem_bytes > 0 {
            priv_mem_shaders += 1;
            priv_mem_sum += u64::from(r.priv_mem_bytes);
            priv_mem_max = priv_mem_max.max(r.priv_mem_bytes);
        }
        peak_lives.push(r.peak_live);
        max_phis.push(r.max_block_phis);
        for (s, &v) in dxil_sum.iter_mut().zip(&r.dxil) {
            *s += u64::from(v);
        }
        for (s, &v) in rdna_sum.iter_mut().zip(&r.rdna) {
            *s += u64::from(v);
        }
        if r.dxv == "ok" {
            dxv_ok += 1;
        } else if r.dxv.starts_with("FAIL") || r.dxv.ends_with("err") {
            dxv_fail.push((r.hash.clone(), r.dxv.clone()));
        }
    }
    peak_lives.sort_unstable();
    max_phis.sort_unstable();
    let pct_val = |v: &[u32], p: usize| -> u32 {
        if v.is_empty() {
            0
        } else {
            v[((v.len() - 1) * p) / 100]
        }
    };
    let ratio = if rdna_sum[0] > 0 {
        dxil_sum[0] as f64 / rdna_sum[0] as f64
    } else {
        0.0
    };
    println!(
        "=== Summary ({} shaders: {} ok, {} fail, {:.2}s) ===",
        rows.len(),
        ok_rows.len(),
        fail_rows.len(),
        elapsed_s
    );
    println!("Stages: {stages:?}");
    println!(
        "RDNA2 total insts: {} | DXIL total insts: {} (ratio {:.2}x) | DXIL bytes: {:.2} MiB",
        rdna_sum[0],
        dxil_sum[0],
        ratio,
        bytes_sum as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Reg-pressure proxy: peak_live med={} p90={} max={} (sum={}) | max_block_phis med={} max={} | uav_barriers={} | paired={} | split_lds={}",
        pct_val(&peak_lives, 50),
        pct_val(&peak_lives, 90),
        peak_lives.last().copied().unwrap_or(0),
        peak_lives.iter().map(|&v| u64::from(v)).sum::<u64>(),
        pct_val(&max_phis, 50),
        max_phis.last().copied().unwrap_or(0),
        uav_barriers_sum,
        paired_count,
        split_lds_count
    );
    println!(
        "Private addrspace(0) proxy: shaders={} | sum={} B ({:.2} MiB) | max={} B",
        priv_mem_shaders,
        priv_mem_sum,
        priv_mem_sum as f64 / (1024.0 * 1024.0),
        priv_mem_max
    );
    if dxv_ok > 0 || !dxv_fail.is_empty() {
        println!(
            "DXV validation: {} ok, {} failed",
            dxv_ok,
            dxv_fail.len()
        );
        for (h, e) in dxv_fail.iter().take(10) {
            println!("  dxv fail {h}: {e}");
        }
    }
    println!("\nRDNA2 target ops across ok shaders:");
    for i in 9..RDNA_KINDS.len() {
        print!("  {}={}", RDNA_KINDS[i], rdna_sum[i]);
    }
    println!();
    println!("\nDXIL category totals:");
    for (k, &v) in census::KINDS.iter().zip(&dxil_sum) {
        let pct = if dxil_sum[0] > 0 {
            100.0 * v as f64 / dxil_sum[0] as f64
        } else {
            0.0
        };
        println!("  {k:<14} {:>10} ({pct:5.1}%)", v);
    }
    if !fail_rows.is_empty() {
        let mut by_err: BTreeMap<String, usize> = BTreeMap::new();
        for r in &fail_rows {
            *by_err.entry(r.err.clone()).or_default() += 1;
        }
        println!("\nTranslation failures (top 10):");
        let mut v: Vec<_> = by_err.into_iter().collect();
        v.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
        for (e, n) in v.into_iter().take(10) {
            println!("  {n:>5}  {e}");
        }
    }

    // Heavy shaders from cardmeter logs
    let mut heavy_rows: Vec<(f64, &Row)> = rows
        .iter()
        .filter_map(|r| heavy.get(&r.hash).map(|&ms| (ms, r)))
        .collect();
    heavy_rows.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.dxil[0].cmp(&a.1.dxil[0]))
    });
    if !heavy_rows.is_empty() {
        println!("\nTop {} heavy cardmeter shaders ({} matched):", top_n, heavy_rows.len());
        println!(
            "{:<16} {:>6} {:>3} {:>3} {:>6} {:>7} {:>5} {:>6} {:>5} {:>5} {:>5} {:>5} {:>4} {:>4} {:>5} {:>5} {:>4} {}",
            "hash",
            "listms",
            "stg",
            "w64",
            "rdna",
            "dxil",
            "ratio",
            "arith",
            "math",
            "sel",
            "bload",
            "bstor",
            "barr",
            "loop",
            "c_f16",
            "c_pk",
            "c_mm",
            "dxv"
        );
        for (ms, r) in heavy_rows.iter().take(top_n) {
            let ratio = if r.rdna[0] > 0 {
                r.dxil[0] as f64 / r.rdna[0] as f64
            } else {
                0.0
            };
            println!(
                "{:<16} {:>6.2} {:>3} {:>3} {:>6} {:>7} {:>5.2} {:>6} {:>5} {:>5} {:>5} {:>5} {:>4} {:>4} {:>5} {:>5} {:>4} {}",
                r.hash,
                ms,
                r.stage,
                r.wave64,
                r.rdna[0],
                r.dxil[0],
                ratio,
                r.dxil[dxil_idx("arith")],
                r.dxil[dxil_idx("math_call")],
                r.dxil[dxil_idx("select")],
                r.dxil[dxil_idx("buffer_load")],
                r.dxil[dxil_idx("buffer_store")],
                r.dxil[dxil_idx("barrier")],
                r.dxil[dxil_idx("loop_counter")],
                r.rdna[rdna_idx("c_f16")],
                r.rdna[rdna_idx("c_pk16")],
                r.rdna[rdna_idx("c_minmax")] + r.rdna[rdna_idx("c_med3")],
                r.dxv
            );
        }
    }
}

fn compare_tsvs(before_path: &Path, after_path: &Path, heavy: &HashMap<String, f64>, top_n: usize) -> Result<(), String> {
    let before = read_tsv(before_path)?;
    let after = read_tsv(after_path)?;
    let bmap: HashMap<&str, &Row> = before.iter().map(|r| (r.hash.as_str(), r)).collect();
    let amap: HashMap<&str, &Row> = after.iter().map(|r| (r.hash.as_str(), r)).collect();

    let mut common_ok = 0usize;
    let mut b_tot = [0u64; census::KINDS.len()];
    let mut a_tot = [0u64; census::KINDS.len()];
    let mut b_bytes = 0u64;
    let mut a_bytes = 0u64;
    let mut b_live = 0u64;
    let mut a_live = 0u64;
    let mut b_mphi = 0u64;
    let mut a_mphi = 0u64;
    let mut b_uavb = 0u64;
    let mut a_uavb = 0u64;
    let mut b_priv_n = 0usize;
    let mut a_priv_n = 0usize;
    let mut b_priv_b = 0u64;
    let mut a_priv_b = 0u64;
    let mut regressed_status = 0usize;
    let mut improved_status = 0usize;
    let mut changed_shaders = 0usize;

    for (h, br) in &bmap {
        let Some(ar) = amap.get(h) else { continue };
        match (br.ok, ar.ok) {
            (true, true) => {
                common_ok += 1;
                b_bytes += br.dxil_bytes as u64;
                a_bytes += ar.dxil_bytes as u64;
                b_live += u64::from(br.peak_live);
                a_live += u64::from(ar.peak_live);
                b_mphi += u64::from(br.max_block_phis);
                a_mphi += u64::from(ar.max_block_phis);
                b_uavb += u64::from(br.uav_barriers);
                a_uavb += u64::from(ar.uav_barriers);
                b_priv_n += usize::from(br.priv_mem_bytes > 0);
                a_priv_n += usize::from(ar.priv_mem_bytes > 0);
                b_priv_b += u64::from(br.priv_mem_bytes);
                a_priv_b += u64::from(ar.priv_mem_bytes);
                if br.dxil[0] != ar.dxil[0]
                    || br.dxil_bytes != ar.dxil_bytes
                    || br.uav_barriers != ar.uav_barriers
                    || br.priv_mem_bytes != ar.priv_mem_bytes
                {
                    changed_shaders += 1;
                }
                for i in 0..census::KINDS.len() {
                    b_tot[i] += u64::from(br.dxil[i]);
                    a_tot[i] += u64::from(ar.dxil[i]);
                }
            }
            (true, false) => regressed_status += 1,
            (false, true) => improved_status += 1,
            (false, false) => {}
        }
    }
    let delta_total = a_tot[0] as i64 - b_tot[0] as i64;
    let pct_total = if b_tot[0] > 0 {
        100.0 * delta_total as f64 / b_tot[0] as f64
    } else {
        0.0
    };
    let delta_bytes = a_bytes as i64 - b_bytes as i64;
    let pct_bytes = if b_bytes > 0 {
        100.0 * delta_bytes as f64 / b_bytes as f64
    } else {
        0.0
    };
    println!(
        "=== Compare {} -> {} ({} common ok, {} changed, +{} newly ok, {} regressed) ===",
        before_path.display(),
        after_path.display(),
        common_ok,
        changed_shaders,
        improved_status,
        regressed_status
    );
    println!(
        "Total DXIL insts: {} -> {} ({:+} / {:+.2}%)",
        b_tot[0], a_tot[0], delta_total, pct_total
    );
    println!(
        "Total DXIL bytes: {} -> {} ({:+} / {:+.2}%)",
        b_bytes, a_bytes, delta_bytes, pct_bytes
    );
    if b_live > 0 || a_live > 0 || b_uavb > 0 || a_uavb > 0 {
        let dl = a_live as i64 - b_live as i64;
        let pl = if b_live > 0 { 100.0 * dl as f64 / b_live as f64 } else { 0.0 };
        let du = a_uavb as i64 - b_uavb as i64;
        let pu = if b_uavb > 0 { 100.0 * du as f64 / b_uavb as f64 } else { 0.0 };
        println!(
            "Reg-pressure proxy sum: peak_live {} -> {} ({:+} / {:+.2}%) | max_block_phis {} -> {} ({:+}) | uav_barriers {} -> {} ({:+} / {:+.2}%)",
            b_live,
            a_live,
            dl,
            pl,
            b_mphi,
            a_mphi,
            a_mphi as i64 - b_mphi as i64,
            b_uavb,
            a_uavb,
            du,
            pu
        );
    }
    if b_priv_b > 0 || a_priv_b > 0 {
        let dp = a_priv_b as i64 - b_priv_b as i64;
        let pp = if b_priv_b > 0 { 100.0 * dp as f64 / b_priv_b as f64 } else { 0.0 };
        println!(
            "Private addrspace(0) proxy: shaders {} -> {} | bytes {} -> {} ({:+} / {:+.2}%)",
            b_priv_n, a_priv_n, b_priv_b, a_priv_b, dp, pp
        );
    }
    println!("\nPer-category deltas (non-zero):");
    for (i, k) in census::KINDS.iter().enumerate() {
        let d = a_tot[i] as i64 - b_tot[i] as i64;
        if d != 0 || i == 0 {
            let pct = if b_tot[i] > 0 {
                100.0 * d as f64 / b_tot[i] as f64
            } else {
                0.0
            };
            println!("  {k:<14} {:>10} -> {:>10} ({:>+10} / {:>+6.2}%)", b_tot[i], a_tot[i], d, pct);
        }
    }

    let mut heavy_list: Vec<(f64, &Row, &Row)> = bmap
        .iter()
        .filter_map(|(h, br)| {
            let ms = *heavy.get(*h)?;
            let ar = *amap.get(h)?;
            Some((ms, *br, ar))
        })
        .collect();
    heavy_list.sort_by(|x, y| {
        y.0.total_cmp(&x.0)
            .then_with(|| y.1.dxil[0].cmp(&x.1.dxil[0]))
    });
    if !heavy_list.is_empty() {
        let mut hb = 0u64;
        let mut ha = 0u64;
        for (_, br, ar) in heavy_list.iter().take(top_n) {
            hb += u64::from(br.dxil[0]);
            ha += u64::from(ar.dxil[0]);
        }
        let hd = ha as i64 - hb as i64;
        let hp = if hb > 0 { 100.0 * hd as f64 / hb as f64 } else { 0.0 };
        println!(
            "\nTop {} heavy cardmeter shaders (sum: {} -> {} / {:+} / {:+.2}%):",
            top_n, hb, ha, hd, hp
        );
        println!(
            "{:<16} {:>6} {:>3} {:>7} {:>7} {:>7} {:>7} {:>5} {:>5} {:>4} {:>4} {:>4} {}",
            "hash", "listms", "stg", "before", "after", "delta", "pct", "blive", "alive", "buav", "auav", "pair", "dxv"
        );
        for (ms, br, ar) in heavy_list.iter().take(top_n) {
            let d = i64::from(ar.dxil[0]) - i64::from(br.dxil[0]);
            let pct = if br.dxil[0] > 0 {
                100.0 * d as f64 / f64::from(br.dxil[0])
            } else {
                0.0
            };
            println!(
                "{:<16} {:>6.2} {:>3} {:>7} {:>7} {:>+7} {:>+6.2}% {:>5} {:>5} {:>4} {:>4} {:>4} {}",
                br.hash,
                ms,
                br.stage,
                br.dxil[0],
                ar.dxil[0],
                d,
                pct,
                br.peak_live,
                ar.peak_live,
                br.uav_barriers,
                ar.uav_barriers,
                ar.paired,
                ar.dxv
            );
        }
    }
    Ok(())
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let heavy = parse_heavy_logs(&cfg.heavy_logs);
    if let Some((before, after)) = &cfg.compare {
        if let Err(e) = compare_tsvs(before, after, &heavy, cfg.top_n) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if cfg.inputs.is_empty() {
        eprintln!("error: no input paths given (see --help)");
        std::process::exit(2);
    }
    // Enable DXIL instruction census before any threads spawn.
    if std::env::var_os("VICTORY_SHADER_CENSUS").is_none() {
        // SAFETY: called single-threaded at process startup before worker threads start.
        unsafe { std::env::set_var("VICTORY_SHADER_CENSUS", "1") };
    }
    emit::set_host_max_wave(cfg.host_wave);
    emit::set_host_native_16bit(cfg.native_16bit);
    emit::set_view_heap_limit(cfg.view_limit);

    let started = Instant::now();
    let inputs = load_inputs(&cfg.inputs, &cfg.only, cfg.limit);
    eprintln!(
        "Loaded {} unique console shaders (host_wave={}, view_limit={}, jobs={})",
        inputs.len(),
        cfg.host_wave,
        cfg.view_limit,
        cfg.jobs
    );

    if let Some(dir) = &cfg.dump_dxil {
        let _ = fs::create_dir_all(dir);
    }
    let next = AtomicUsize::new(0);
    let dxv_count = AtomicUsize::new(0);
    let rows: Mutex<Vec<Row>> = Mutex::new(Vec::with_capacity(inputs.len()));

    std::thread::scope(|s| {
        for _ in 0..cfg.jobs.min(inputs.len().max(1)) {
            s.spawn(|| {
                let mut local = Vec::new();
                while let Some(item) = inputs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (stage, wave64, rdna) = analyze_rdna(&item.bytes);
                    match emit::translate(&item.bytes) {
                        Ok(shader) => {
                            let c = census::take(&shader.dxil).unwrap_or_default();
                            if let Some(dir) = &cfg.dump_dxil {
                                let _ = fs::write(
                                    dir.join(format!("{}.{}.dxil", item.hash, stage.to_ascii_lowercase())),
                                    &shader.dxil,
                                );
                            }
                            let want_dxv = match (&cfg.dxv, cfg.dxv_scope) {
                                (Some(_), DxvScope::All) => true,
                                (Some(_), DxvScope::Heavy) => heavy.contains_key(&item.hash),
                                (Some(_), DxvScope::Sample(n)) => {
                                    heavy.contains_key(&item.hash)
                                        || dxv_count.fetch_add(1, Ordering::Relaxed) < n
                                }
                                _ => false,
                            };
                            let dxv = if want_dxv {
                                validate_dxv(cfg.dxv.as_ref().unwrap(), &shader.dxil, &item.hash)
                            } else {
                                "-".into()
                            };
                            local.push(Row {
                                hash: item.hash.clone(),
                                stage,
                                wave64,
                                ok: true,
                                err: String::new(),
                                dxil_bytes: shader.dxil.len(),
                                rdna,
                                dxil: c.counts,
                                peak_live: c.peak_live,
                                max_block_phis: c.max_block_phis,
                                uav_barriers: c.uav_barriers,
                                paired: u8::from(c.paired),
                                split_lds: u8::from(c.split_lds),
                                priv_mem_bytes: c.priv_mem_bytes,
                                dxv,
                            });
                        }
                        Err(e) => {
                            local.push(Row {
                                hash: item.hash.clone(),
                                stage,
                                wave64,
                                ok: false,
                                err: e.to_string(),
                                dxil_bytes: 0,
                                rdna,
                                dxil: [0; census::KINDS.len()],
                                peak_live: 0,
                                max_block_phis: 0,
                                uav_barriers: 0,
                                paired: 0,
                                split_lds: 0,
                                priv_mem_bytes: 0,
                                dxv: "-".into(),
                            });
                        }
                    }
                }
                rows.lock().unwrap().extend(local);
            });
        }
    });

    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.hash.cmp(&b.hash));
    print_summary(&rows, &heavy, cfg.top_n, started.elapsed().as_secs_f64());
    if let Some(out) = &cfg.out_tsv {
        if let Err(e) = write_tsv(out, &rows) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        eprintln!("Wrote {}", out.display());
    }
}
