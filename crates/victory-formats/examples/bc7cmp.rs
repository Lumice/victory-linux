//! Offline BCPack comparison: decodes the chunks listed in a manifest with
//! [`victory_formats::bcpack`] and compares the blocks with the outputs of
//! other decoders (separate programs that write `<dir>/<id>.bin`).
//!
//! usage: bc7cmp <out-dir> <manifest.tsv> [<name>=<dir>]...
//! Manifest line: id, store path, chunk index, file offset, stored length
//! (with pad), unpacked length, BC number (tab separated). Writes our
//! blocks to `<out-dir>/<id>.bin` and prints, per decoder pair, chunk and
//! block agreement per format and (BC7) per mode, and the first BC7 field
//! where differing blocks part.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};

use victory_formats::bcpack::{Tables, decode};

/// One BC7 block's fields, read as the BC7 specification lays them out.
#[derive(Debug, Default, PartialEq, Eq, Clone)]
struct Bc7 {
    mode: u8,
    partition: u8,
    rotation: u8,
    isel: u8,
    /// Per channel R G B A: the endpoints' raw fields.
    ep: [Vec<u8>; 4],
    pbits: Vec<u8>,
    ix: Vec<u8>,
    ix2: Vec<u8>,
}

const ANCHOR2: [u8; 64] = [
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8,
    2, 2, 8, 8, 2, 2, 15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2,
    2, 15, 15, 15, 15, 15, 2, 2, 15,
];
const ANCHOR3A: [u8; 64] = [
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5,
    15, 15, 8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5,
    10, 8, 13, 15, 12, 3, 3,
];
const ANCHOR3B: [u8; 64] = [
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6,
    10, 15, 15, 10, 8, 15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15,
    15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
];

/// NS PB RB ISB CB AB EPB SPB IB IB2 per mode.
const MODES: [[u8; 10]; 8] = [
    [3, 4, 0, 0, 4, 0, 1, 0, 3, 0],
    [2, 6, 0, 0, 6, 0, 0, 1, 3, 0],
    [3, 6, 0, 0, 5, 0, 0, 0, 2, 0],
    [2, 6, 0, 0, 7, 0, 1, 0, 2, 0],
    [1, 0, 2, 1, 5, 6, 0, 0, 2, 3],
    [1, 0, 2, 0, 7, 8, 0, 0, 2, 2],
    [1, 0, 0, 0, 7, 7, 1, 0, 4, 0],
    [2, 6, 0, 0, 5, 5, 1, 0, 2, 0],
];

fn bc7(block: &[u8]) -> Bc7 {
    let v = u128::from_le_bytes(block.try_into().unwrap());
    let mut at = 0u32;
    let mut get = |n: u32| -> u8 {
        let r = if n == 0 { 0 } else { ((v >> at) & ((1u128 << n) - 1)) as u8 };
        at += n;
        r
    };
    let mode = (0..8).find(|&m| v >> m & 1 != 0).unwrap_or(8) as u8;
    if mode == 8 {
        return Bc7 { mode, ..Default::default() };
    }
    get(u32::from(mode) + 1);
    let [ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2] = MODES[usize::from(mode)].map(u32::from);
    let mut b = Bc7 { mode, ..Default::default() };
    b.partition = get(pb);
    b.rotation = get(rb);
    b.isel = get(isb);
    for ch in 0..4 {
        let n = if ch == 3 { ab } else { cb };
        if n == 0 {
            continue;
        }
        b.ep[ch] = (0..2 * ns).map(|_| get(n)).collect();
    }
    b.pbits = (0..2 * ns * epb + ns * spb).map(|_| get(1)).collect();
    let p = usize::from(b.partition);
    let anchors: Vec<u8> = match ns {
        2 => vec![0, ANCHOR2[p]],
        3 => vec![0, ANCHOR3A[p], ANCHOR3B[p]],
        _ => vec![0],
    };
    b.ix = (0..16u8).map(|i| get(ib - u32::from(anchors.contains(&i)))).collect();
    if ib2 > 0 {
        b.ix2 = (0..16u8).map(|i| get(ib2 - u32::from(i == 0))).collect();
    }
    b
}

const FIELDS: [&str; 11] =
    ["mode", "partition", "rotation", "isel", "R", "G", "B", "A", "pbits", "index", "index2"];

/// The first field (in [`FIELDS`] order) where two blocks part.
fn first_field(a: &Bc7, b: &Bc7) -> usize {
    let k = [
        a.mode != b.mode,
        a.partition != b.partition,
        a.rotation != b.rotation,
        a.isel != b.isel,
        a.ep[0] != b.ep[0],
        a.ep[1] != b.ep[1],
        a.ep[2] != b.ep[2],
        a.ep[3] != b.ep[3],
        a.pbits != b.pbits,
        a.ix != b.ix,
        a.ix2 != b.ix2,
    ];
    k.iter().position(|&d| d).unwrap_or(FIELDS.len())
}

#[derive(Default)]
struct Tally {
    chunks: u64,
    same_chunks: u64,
    blocks: u64,
    same: u64,
    /// BC7: per mode of the reference block, (blocks, same).
    per_mode: BTreeMap<u8, (u64, u64)>,
    /// BC7: per (reference mode, first differing field), blocks.
    first: BTreeMap<(u8, usize), u64>,
    /// BC7: per field, blocks whose field differs at all (same mode only).
    any: [u64; FIELDS.len()],
    example: Option<(String, usize)>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bc7cmp <out-dir> <manifest.tsv> [<name>=<dir>]...");
        std::process::exit(2);
    }
    let out = std::path::Path::new(&args[1]);
    fs::create_dir_all(out).unwrap();
    let refs: Vec<(String, String)> = args[3..]
        .iter()
        .map(|a| {
            let (n, d) = a.split_once('=').expect("<name>=<dir>");
            (n.to_owned(), d.to_owned())
        })
        .collect();
    let tables = Tables::builtin().unwrap();
    let mut tally: BTreeMap<(String, u8), Tally> = BTreeMap::new();
    let mut errors = 0;
    for line in fs::read_to_string(&args[2]).unwrap().lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (id, store, off, len, vlen, bc) = (
            f[0],
            f[1],
            f[3].parse::<u64>().unwrap(),
            f[4].parse::<usize>().unwrap(),
            f[5].parse::<usize>().unwrap(),
            f[6].parse::<u8>().unwrap(),
        );
        let mut src = vec![0u8; len];
        let mut file = fs::File::open(store).unwrap();
        file.seek(SeekFrom::Start(off)).unwrap();
        file.read_exact(&mut src).unwrap();
        let mut ours = vec![0u8; vlen];
        if let Err(e) = decode(bc, &src, &mut ours, &tables) {
            eprintln!("victory {id}: {e}");
            errors += 1;
            continue;
        }
        fs::write(out.join(format!("{id}.bin")), &ours).unwrap();
        let block = if matches!(bc, 1 | 4) { 8 } else { 16 };
        for (name, dir) in &refs {
            let Ok(theirs) = fs::read(format!("{dir}/{id}.bin")) else { continue };
            let t = tally.entry((name.clone(), bc)).or_default();
            t.chunks += 1;
            t.same_chunks += u64::from(theirs == ours);
            for (k, (a, b)) in ours.chunks_exact(block).zip(theirs.chunks_exact(block)).enumerate() {
                let same = a == b;
                t.blocks += 1;
                t.same += u64::from(same);
                if bc != 7 {
                    continue;
                }
                let (mine, refb) = (bc7(a), bc7(b));
                let e = t.per_mode.entry(refb.mode).or_default();
                e.0 += 1;
                e.1 += u64::from(same);
                if !same {
                    *t.first.entry((refb.mode, first_field(&mine, &refb))).or_default() += 1;
                    if mine.mode == refb.mode && mine.partition == refb.partition {
                        for (i, d) in [
                            false,
                            false,
                            mine.rotation != refb.rotation,
                            mine.isel != refb.isel,
                            mine.ep[0] != refb.ep[0],
                            mine.ep[1] != refb.ep[1],
                            mine.ep[2] != refb.ep[2],
                            mine.ep[3] != refb.ep[3],
                            mine.pbits != refb.pbits,
                            mine.ix != refb.ix,
                            mine.ix2 != refb.ix2,
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            t.any[i] += u64::from(d);
                        }
                    }
                    if t.example.is_none() {
                        t.example = Some((id.to_owned(), k));
                    }
                }
            }
        }
    }
    println!("decode errors (victory): {errors}");
    for ((name, bc), t) in &tally {
        println!(
            "\nvictory vs {name}, BC{bc}: chunks {}/{} identical, blocks {}/{} identical ({:.2}%)",
            t.same_chunks,
            t.chunks,
            t.same,
            t.blocks,
            100.0 * t.same as f64 / t.blocks.max(1) as f64
        );
        if bc != &7 {
            continue;
        }
        println!("  per mode of {name}'s block: blocks, identical");
        for (m, (n, s)) in &t.per_mode {
            println!("    mode {m}: {n} blocks, {s} identical ({:.2}%)", 100.0 * *s as f64 / (*n).max(1) as f64);
        }
        println!("  first differing field (by {name}'s mode):");
        for ((m, fi), n) in &t.first {
            println!("    mode {m} {}: {n}", FIELDS.get(*fi).unwrap_or(&"(none)"));
        }
        println!("  differing blocks with the same mode and partition, per field:");
        for (i, n) in t.any.iter().enumerate().skip(2) {
            println!("    {}: {n}", FIELDS[i]);
        }
        if let Some((id, k)) = &t.example {
            println!("  first differing block: chunk {id} block {k}");
        }
    }
}
