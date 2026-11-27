//! Static samplers given to the card's driver in one deterministic order across
//! processes (`VICTORY_SAMPLER_ORDER=1`, opt-in and off by default; ported from
//! foxhound `9f8838b1`).
//!
//! NVIDIA's D3D12 driver assigns static samplers into an internal table in the
//! order each process first creates them, and compiled pipeline cache entries
//! embed those table indices. Because worker threads create pipelines in
//! non-deterministic order, the table indices drifted across runs and
//! invalidated NVIDIA's pipeline cache on launch.
//!
//! When `VICTORY_SAMPLER_ORDER=1` is enabled, every distinct static sampler is
//! recorded in `<cache>/pipelines/static-samplers.txt` in first-seen order and
//! primed in that exact order right after `D3D12CreateDevice` (`prime`) via
//! single-sampler root signatures kept alive for the process lifetime.

#[cfg(windows)]
use std::collections::HashSet;
#[cfg(windows)]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(windows)]
use std::path::PathBuf;
#[cfg(windows)]
use std::sync::{Mutex, OnceLock, RwLock};
#[cfg(windows)]
use std::time::{Duration, Instant};

use victory_shader::emit::StaticSampler;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D::ID3DBlob;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

/// The list, beside the pipeline library.
#[cfg(windows)]
const FILE: &str = "static-samplers.txt";

/// A sampler as the host is given it: filter, the three address modes, the
/// LOD bias (bits), the anisotropy, the comparison, the border, the least
/// and the greatest LOD (bits).
pub(crate) type Words = [u32; 10];

/// Pure parser for `VICTORY_SAMPLER_ORDER`: opt-in, default off (`"1"` enables).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn words(s: &StaticSampler) -> Words {
    let [u, v, w] = s.address;
    [
        s.filter,
        u,
        v,
        w,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn line(w: &Words) -> String {
    w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn parse(line: &str) -> Option<Words> {
    let mut words = [0u32; 10];
    let mut given = line.split_ascii_whitespace();
    for w in &mut words {
        *w = u32::from_str_radix(given.next()?, 16).ok()?;
    }
    given.next().is_none().then_some(words)
}

/// Pure merge step: updates `known` with lines from `listed` (in file order)
/// followed by unseen entries in `mine`, returning `(newly_known_in_order,
/// lines_to_append)`.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn merge_list(
    known: &mut std::collections::HashSet<Words>,
    listed: &str,
    mine: &[Words],
) -> (Vec<Words>, String) {
    let mut new = Vec::new();
    for w in listed.lines().filter_map(parse) {
        if known.insert(w) {
            new.push(w);
        }
    }
    let mut added = String::new();
    for w in mine {
        if known.insert(*w) {
            new.push(*w);
            added.push_str(&line(w));
            added.push('\n');
        }
    }
    (new, added)
}

#[cfg(windows)]
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Those made so far in this process, for [`know`]'s quick answer.
#[cfg(windows)]
static SEEN: RwLock<Option<HashSet<Words>>> = RwLock::new(None);

#[cfg(windows)]
struct Made {
    known: HashSet<Words>,
    /// The root signatures that hold them: kept so the driver keeps their places.
    kept: Vec<ID3D12RootSignature>,
}

// SAFETY: D3D12 objects are free-threaded; these are only held.
#[cfg(windows)]
unsafe impl Send for Made {}

#[cfg(windows)]
static MADE: Mutex<Option<Made>> = Mutex::new(None);

#[cfg(windows)]
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = parse_enabled(std::env::var("VICTORY_SAMPLER_ORDER").ok().as_deref());
        if enabled {
            tracing::info!(
                "VICTORY_SAMPLER_ORDER=1: static samplers primed and registered in deterministic order"
            );
        }
        enabled
    })
}

/// The list is kept in `dir` (the pipelines' folder of the cache) from now on.
#[cfg(windows)]
pub(crate) fn use_folder(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// Makes the samplers of the list, in its order: called when the device is
/// made, before anything else has a static sampler.
#[cfg(windows)]
pub(crate) fn prime(device: &ID3D12Device) {
    if on() {
        let made = sync(device, &[]);
        tracing::info!(
            samplers = made,
            "static samplers made in the order of the cache's list (VICTORY_SAMPLER_ORDER=1)"
        );
    }
}

/// A shader with these static samplers is about to get a pipeline, or was
/// translated: those not yet in the list are added to it and made.
#[cfg(windows)]
pub(crate) fn know(samplers: &[StaticSampler]) {
    if samplers.is_empty() || !on() {
        return;
    }
    // Not `host()`: a translation must not open the device.
    let Some(host) = crate::host::host_made() else {
        return;
    };
    let words: Vec<Words> = samplers.iter().map(words).collect();
    {
        let seen = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if seen
            .as_ref()
            .is_some_and(|seen| words.iter().all(|w| seen.contains(w)))
        {
            return;
        }
    }
    sync(&host.device, &words);
}

/// The list's file, open for this process alone (others wait in their own
/// call of this), or `None` without a folder or after ten seconds.
#[cfg(windows)]
fn open_alone() -> Option<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    let dir = DIR.get()?;
    let _ = std::fs::create_dir_all(dir);
    let began = Instant::now();
    loop {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .open(dir.join(FILE))
        {
            Ok(file) => return Some(file),
            Err(e) if began.elapsed() < Duration::from_secs(10) => {
                let _ = e;
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "the list of static samplers could not be opened; their order is this process's own"
                );
                return None;
            }
        }
    }
}

/// Makes what the list holds and this process has not made yet, in the
/// list's order, then `mine` where new (added to the list). How many this
/// process has made in all.
#[cfg(windows)]
fn sync(device: &ID3D12Device, mine: &[Words]) -> usize {
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    let made = made.get_or_insert_with(|| Made {
        known: HashSet::new(),
        kept: Vec::new(),
    });
    let mut file = open_alone();
    let mut listed = String::new();
    if let Some(file) = &mut file {
        let _ = file.read_to_string(&mut listed);
    }
    let (new, mut added) = merge_list(&mut made.known, &listed, mine);
    for w in &new {
        match root_with(device, w) {
            Ok(root) => made.kept.push(root),
            Err(e) => tracing::warn!(
                error = %e,
                sampler = line(w),
                "a static sampler of the list was refused"
            ),
        }
    }
    if let Some(file) = &mut file
        && !added.is_empty()
    {
        if !listed.is_empty() && !listed.ends_with('\n') {
            added.insert(0, '\n');
        }
        if let Err(e) = file
            .seek(SeekFrom::End(0))
            .and_then(|_| file.write_all(added.as_bytes()))
        {
            tracing::warn!(error = %e, "the list of static samplers was not written");
        }
    }
    drop(file);
    let mut seen = SEEN.write().unwrap_or_else(|e| e.into_inner());
    seen.get_or_insert_default().extend(new);
    made.known.len()
}

/// A root signature with the one static sampler `w`.
#[cfg(windows)]
fn root_with(device: &ID3D12Device, w: &Words) -> windows::core::Result<ID3D12RootSignature> {
    let sampler = D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(w[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(w[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(w[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(w[3] as i32),
        MipLODBias: f32::from_bits(w[4]),
        MaxAnisotropy: w[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(w[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(w[7] as i32),
        MinLOD: f32::from_bits(w[8]),
        MaxLOD: f32::from_bits(w[9]),
        ShaderRegister: 0,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description points at `sampler`, which lives through the
    // call; the blob is read in full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampler_order_defaults_off_and_opts_in() {
        assert!(!parse_enabled(None));
        assert!(!parse_enabled(Some("")));
        assert!(!parse_enabled(Some("0")));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some(" 1 ")));
    }

    #[test]
    fn a_line_reads_back_as_its_sampler() {
        let w: Words = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        assert_eq!(parse(&line(&w)), Some(w));
        assert_eq!(parse("15 3 3"), None);
        assert_eq!(parse("15 3 3 3 0 1 1 0 0 41400000 7"), None);
        assert_eq!(parse(""), None);
    }

    #[test]
    fn merge_preserves_listed_order_and_appends_new_samplers_once() {
        let a: Words = [0x15, 3, 3, 3, 0, 1, 1, 0, 0, 0x4140_0000];
        let b: Words = [0x55, 1, 1, 1, 0, 16, 1, 0, 0, 0x4180_0000];
        let c: Words = [0x00, 3, 3, 3, 0, 1, 1, 0, 0, 0x0000_0000];
        let listed = format!("{}\n{}\n{}\n", line(&a), line(&b), line(&a));
        let mut known = std::collections::HashSet::new();
        let (new, added) = merge_list(&mut known, &listed, &[b, c, c, a]);
        assert_eq!(new, vec![a, b, c]);
        assert_eq!(added, format!("{}\n", line(&c)));
        // Second call with the same samplers produces no new entries.
        let (new2, added2) = merge_list(&mut known, &listed, &[a, b, c]);
        assert!(new2.is_empty());
        assert!(added2.is_empty());
    }

    #[test]
    fn static_sampler_words_round_trip() {
        let s = StaticSampler {
            filter: 0x55,
            address: [1, 2, 3],
            mip_lod_bias: -0.5,
            max_anisotropy: 8,
            comparison: 4,
            border: 2,
            min_lod: 0.0,
            max_lod: 12.0,
        };
        let w = words(&s);
        assert_eq!(parse(&line(&w)), Some(w));
        assert_eq!(f32::from_bits(w[4]), -0.5);
        assert_eq!(f32::from_bits(w[9]), 12.0);
    }
}
