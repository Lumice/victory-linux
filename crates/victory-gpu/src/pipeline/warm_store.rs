//! Compact append-only descriptor store for early/used title pipelines,
//! enabling blocking boot warm-up (`VICTORY_WARM_BLOCK_SECS`) before the
//! title's main thread starts.
//!
//! `early-pipelines.txt` only stores 32-hex pipeline keys (`Pending::key`), and
//! D3D12's `ID3D12PipelineLibrary1::Load*Pipeline` requires the full shader
//! bytecodes and `GraphicsState` description. Modelled on KytyPS5's
//! `ShaderStore` / `WarmUp`, this module records ONLY the early/used subset
//! (the same set tracked by `early-pipelines.txt`, ~1,900 pipelines instead of
//! the ~60,000+ unused pipelines the title creates) into two append-only,
//! torn-end-safe files beside `host-pipelines.bin` in `<cache>/pipelines/`:
//!
//! - `early-shaders.bin`: `b"VES1"`, then `(u8 stage, [u8; 32] blake3, u32 len, [u8; len])`
//! - `early-descs.bin`: `b"VED1"`, then `(u32 entry_len, [u8; 16] key, u8 count, (u8 stage, [u8; 32] hash)*, u8 has_graphics, [GraphicsState])`
//!
//! Shaders are always flushed before descriptors so a crash mid-flush never
//! leaves a descriptor referencing an unwritten shader; any torn tail record at
//! EOF is ignored on load and truncated on the next write open.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::GraphicsState;
use super::make::Pending;

const SHADERS_FILE: &str = "early-shaders.bin";
const DESCS_FILE: &str = "early-descs.bin";
const SHADERS_MAGIC: &[u8; 4] = b"VES1";
const DESCS_MAGIC: &[u8; 4] = b"VED1";

const MAX_SHADER_BYTES: u32 = 64 << 20;
const MAX_DESC_BYTES: usize = 1 << 20;
const FLUSH_EVERY: Duration = Duration::from_secs(5);

const STAGES: [&str; 8] = [
    "vertex",
    "pixel",
    "domain",
    "hull",
    "geometry",
    "compute",
    "amplification",
    "mesh",
];

fn stage_index(stage: &str) -> Option<u8> {
    STAGES.iter().position(|&s| s == stage).map(|i| i as u8)
}

fn parse_key_hex(key: &str) -> Option<[u8; 16]> {
    if key.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(key.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

fn format_key_hex(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

struct StoreState {
    dir: PathBuf,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    pending_shaders: Vec<u8>,
    pending_descs: Vec<u8>,
    pending_count: usize,
    last_flush: Option<Instant>,
}

impl StoreState {
    fn open(dir: PathBuf) -> Self {
        let mut keys = HashSet::new();
        let mut shaders = HashSet::new();
        let shaders_end = scan_shaders(&dir.join(SHADERS_FILE), |_, hash, _, _| {
            shaders.insert(hash);
        });
        let descs_end = scan_descs(&dir.join(DESCS_FILE), |entry| {
            if let Some(id) = entry.first_chunk::<16>() {
                keys.insert(*id);
            }
        });
        truncate_tail(&dir.join(SHADERS_FILE), shaders_end);
        truncate_tail(&dir.join(DESCS_FILE), descs_end);
        Self {
            dir,
            keys,
            shaders,
            pending_shaders: Vec::new(),
            pending_descs: Vec::new(),
            pending_count: 0,
            last_flush: None,
        }
    }

    fn record(&mut self, key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
        let Some(id) = parse_key_hex(key) else {
            return false;
        };
        if shaders.is_empty() || shaders.len() > usize::from(u8::MAX) {
            return false;
        }
        if !self.keys.insert(id) {
            return false;
        }
        let mut entry = Vec::with_capacity(64 + shaders.len() * 33);
        entry.extend_from_slice(&id);
        entry.push(shaders.len() as u8);
        let mut staged_shaders: Vec<(u8, [u8; 32], &[u8])> = Vec::with_capacity(shaders.len());
        for s in shaders {
            let Some(stage) = stage_index(s.stage) else {
                self.keys.remove(&id);
                return false;
            };
            let Ok(len) = u32::try_from(s.container.len()) else {
                self.keys.remove(&id);
                return false;
            };
            if len > MAX_SHADER_BYTES {
                self.keys.remove(&id);
                return false;
            }
            let hash = *blake3::hash(&s.container).as_bytes();
            entry.push(stage);
            entry.extend_from_slice(&hash);
            staged_shaders.push((stage, hash, &s.container));
        }
        entry.push(u8::from(graphics.is_some()));
        if let Some(g) = graphics {
            g.put(&mut entry);
        }
        if entry.len() > MAX_DESC_BYTES {
            self.keys.remove(&id);
            return false;
        }
        for (stage, hash, bytes) in staged_shaders {
            if self.shaders.insert(hash) {
                self.pending_shaders.push(stage);
                self.pending_shaders.extend_from_slice(&hash);
                self.pending_shaders
                    .extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                self.pending_shaders.extend_from_slice(bytes);
            }
        }
        self.pending_descs
            .extend_from_slice(&(entry.len() as u32).to_le_bytes());
        self.pending_descs.extend_from_slice(&entry);
        self.pending_count += 1;
        true
    }
}

static STORE: OnceLock<Mutex<StoreState>> = OnceLock::new();
static FLUSH_LOCK: Mutex<()> = Mutex::new(());

fn store() -> Option<&'static Mutex<StoreState>> {
    let dir = super::library::cache_dir()?;
    Some(STORE.get_or_init(|| Mutex::new(StoreState::open(dir.clone()))))
}

/// Records an early/used pipeline's shaders and graphics state so future runs
/// can warm it before starting the title.
pub(crate) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(store) = store() else { return };
    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
    guard.record(key, shaders, graphics);
}

/// Flushes newly recorded early pipeline descriptors to disk (shaders first,
/// then descriptors). When `force` is false, throttled to [`FLUSH_EVERY`].
pub(crate) fn flush(force: bool) {
    let Some(store) = STORE.get() else { return };
    flush_state(store, force);
}

fn flush_state(store: &Mutex<StoreState>, force: bool) {
    let _writer = FLUSH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dir, mut shaders_buf, mut descs_buf, count) = {
        let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
        if s.pending_count == 0 {
            return;
        }
        if !force && s.last_flush.is_some_and(|t| t.elapsed() < FLUSH_EVERY) {
            return;
        }
        s.last_flush = Some(Instant::now());
        (
            s.dir.clone(),
            std::mem::take(&mut s.pending_shaders),
            std::mem::take(&mut s.pending_descs),
            std::mem::take(&mut s.pending_count),
        )
    };
    if let Err(e) = std::fs::create_dir_all(&dir) {
        restore_unwritten(store, shaders_buf, descs_buf, count);
        tracing::warn!(error = %e, "early pipeline descriptor directory not created");
        return;
    }
    if !shaders_buf.is_empty()
        && let Err(e) = append_with_magic(&dir.join(SHADERS_FILE), SHADERS_MAGIC, &mut shaders_buf)
    {
        restore_unwritten(store, shaders_buf, descs_buf, count);
        tracing::warn!(error = %e, "early pipeline shaders not saved; keeping for retry");
        return;
    }
    if !descs_buf.is_empty()
        && let Err(e) = append_with_magic(&dir.join(DESCS_FILE), DESCS_MAGIC, &mut descs_buf)
    {
        restore_unwritten(store, shaders_buf, descs_buf, count);
        tracing::warn!(error = %e, "early pipeline descriptors not saved; keeping for retry");
        return;
    }
    tracing::info!(pipelines = count, "early pipeline descriptors saved");
}

fn restore_unwritten(
    store: &Mutex<StoreState>,
    mut older_shaders: Vec<u8>,
    mut older_descs: Vec<u8>,
    count: usize,
) {
    let mut s = store.lock().unwrap_or_else(|e| e.into_inner());
    if !older_shaders.is_empty() {
        older_shaders.append(&mut s.pending_shaders);
        s.pending_shaders = older_shaders;
    }
    if !older_descs.is_empty() {
        older_descs.append(&mut s.pending_descs);
        s.pending_descs = older_descs;
    }
    s.pending_count += count;
}

fn truncate_tail(path: &Path, valid_end: u64) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    if meta.len() > valid_end
        && let Ok(file) = std::fs::OpenOptions::new().write(true).open(path)
    {
        let _ = file.set_len(valid_end);
    }
}

fn append_with_magic(path: &Path, magic: &[u8; 4], bytes: &mut Vec<u8>) -> std::io::Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    if file.metadata()?.len() == 0 {
        file.write_all(magic)?;
    }
    append_bytes(&mut file, bytes)
}

fn append_bytes(mut out: impl Write, bytes: &mut Vec<u8>) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let mut written = 0usize;
    let result = loop {
        if written == bytes.len() {
            break Ok(());
        }
        match out.write(&bytes[written..]) {
            Ok(0) => break Err(Error::from(ErrorKind::WriteZero)),
            Ok(n) => written += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => break Err(e),
        }
    };
    bytes.drain(..written);
    result
}

/// Scans `early-shaders.bin`, yielding `(stage, hash, offset, len)` for each
/// complete record, and returns the byte offset of the end of the last valid
/// record (0 if missing or invalid magic).
fn scan_shaders(path: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(path) else {
        return 0;
    };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut reader = std::io::BufReader::new(file);
    let mut magic = [0u8; 4];
    if reader.read_exact(&mut magic).is_err() || &magic != SHADERS_MAGIC {
        return 0;
    }
    let mut at = 4u64;
    let mut head = [0u8; 37];
    while reader.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        let payload_end = at.saturating_add(37).saturating_add(u64::from(size));
        if size > MAX_SHADER_BYTES
            || payload_end > len
            || reader.seek_relative(i64::from(size)).is_err()
        {
            break;
        }
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at = payload_end;
    }
    at
}

/// Scans `early-descs.bin`, yielding each complete record slice, and returns the
/// byte offset of the end of the last valid record (0 if missing or invalid magic).
fn scan_descs(path: &Path, mut f: impl FnMut(&[u8])) -> u64 {
    let Ok(bytes) = std::fs::read(path) else {
        return 0;
    };
    if bytes.get(..4) != Some(&DESCS_MAGIC[..]) {
        return 0;
    }
    let mut at = 4usize;
    while let Some(head) = bytes.get(at..at + 4) {
        let size = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
        if size > MAX_DESC_BYTES {
            break;
        }
        let Some(entry) = bytes.get(at + 4..at + 4 + size) else {
            break;
        };
        f(entry);
        at += 4 + size;
    }
    at as u64
}

pub(crate) struct LoadReport {
    pub(crate) pipelines: Vec<Arc<Pending>>,
    pub(crate) skipped: usize,
}

/// Loads saved early pipeline descriptors in `dir` whose keys appear in
/// `wanted` (`early-pipelines.txt`), deduplicated by key.
pub(crate) fn load_for_keys(dir: &Path, wanted: &HashSet<String>) -> LoadReport {
    if wanted.is_empty() {
        return LoadReport {
            pipelines: Vec::new(),
            skipped: 0,
        };
    }
    let shaders_path = dir.join(SHADERS_FILE);
    let descs_path = dir.join(DESCS_FILE);
    let mut places: HashMap<[u8; 32], (u8, u64, u32)> = HashMap::new();
    scan_shaders(&shaders_path, |stage, hash, offset, size| {
        places.entry(hash).or_insert((stage, offset, size));
    });
    if places.is_empty() {
        return LoadReport {
            pipelines: Vec::new(),
            skipped: 0,
        };
    }
    let Ok(mut shader_file) = std::fs::File::open(&shaders_path) else {
        return LoadReport {
            pipelines: Vec::new(),
            skipped: 0,
        };
    };
    let mut read_shader = |hash: &[u8; 32]| -> Option<Vec<u8>> {
        let &(_, offset, size) = places.get(hash)?;
        let mut bytes = vec![0u8; size as usize];
        shader_file.seek(SeekFrom::Start(offset)).ok()?;
        shader_file.read_exact(&mut bytes).ok()?;
        if blake3::hash(&bytes).as_bytes() != hash {
            return None;
        }
        Some(bytes)
    };

    let mut pipelines = Vec::new();
    let mut seen = HashSet::new();
    let mut skipped = 0usize;
    scan_descs(&descs_path, |entry| {
        let Some(id) = entry.first_chunk::<16>() else {
            skipped += 1;
            return;
        };
        let key = format_key_hex(id);
        if !wanted.contains(&key) || !seen.insert(key.clone()) {
            return;
        }
        let Some((shaders, graphics)) = parse_desc_entry(entry, &mut read_shader) else {
            skipped += 1;
            return;
        };
        let pending = Pending::new(shaders, graphics);
        if pending.key() != key {
            skipped += 1;
            return;
        }
        pipelines.push(Arc::new(pending));
    });
    LoadReport { pipelines, skipped }
}

#[allow(clippy::type_complexity)]
fn parse_desc_entry(
    entry: &[u8],
    read_shader: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let rest = entry.get(16..)?;
    let (&count, mut rest) = rest.split_first()?;
    if count == 0 {
        return None;
    }
    let mut shaders = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let stage = *STAGES.get(usize::from(head[0]))?;
        let mut hash = [0u8; 32];
        hash.copy_from_slice(&head[1..]);
        let bytes = read_shader(&hash)?;
        shaders.push(super::shader(stage, &bytes));
    }
    let (&has_graphics, rest) = rest.split_first()?;
    let graphics = match has_graphics {
        0 if rest.is_empty() => None,
        1 => Some(Box::new(GraphicsState::get(rest)?)),
        _ => return None,
    };
    Some((shaders, graphics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

    #[test]
    fn round_trips_early_descriptors_filters_by_wanted_and_ignores_torn_tail() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let store = Mutex::new(StoreState::open(dir.clone()));

        let vs = super::super::shader("vertex", b"warm-store-test-vs-container");
        let ps = super::super::shader("pixel", b"warm-store-test-ps-container");
        let cs = super::super::shader("compute", b"warm-store-test-cs-container");

        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let expected_describe = g.describe();

        let p_gfx = Pending::new(vec![vs.clone(), ps.clone()], Some(Box::new(g)));
        let p_cs = Pending::new(vec![cs.clone()], None);
        let key_gfx = p_gfx.key().to_owned();
        let key_cs = p_cs.key().to_owned();

        {
            let mut s = store.lock().unwrap();
            assert!(s.record(&key_gfx, p_gfx.shaders(), p_gfx.graphics.as_deref()));
            // Duplicate key is ignored.
            assert!(!s.record(&key_gfx, p_gfx.shaders(), p_gfx.graphics.as_deref()));
            assert!(s.record(&key_cs, p_cs.shaders(), None));
            assert_eq!(s.pending_count, 2);
        }
        flush_state(&store, true);
        assert_eq!(store.lock().unwrap().pending_count, 0);

        // Append torn bytes to both files to simulate a crash mid-write.
        for file in [SHADERS_FILE, DESCS_FILE] {
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(dir.join(file))
                .unwrap();
            f.write_all(&[0xde, 0xad, 0xbe, 0xef, 0x01]).unwrap();
        }

        // Only request the graphics pipeline key; compute key is filtered out.
        let wanted = HashSet::from([key_gfx.clone()]);
        let report = load_for_keys(&dir, &wanted);
        assert_eq!(report.skipped, 0);
        assert_eq!(report.pipelines.len(), 1);
        assert_eq!(report.pipelines[0].key(), key_gfx);
        assert_eq!(
            report.pipelines[0].graphics.as_deref().unwrap().describe(),
            expected_describe
        );
        assert!(Arc::ptr_eq(&report.pipelines[0].shaders()[0], &vs));
        assert!(Arc::ptr_eq(&report.pipelines[0].shaders()[1], &ps));

        // Request both keys.
        let both = HashSet::from([key_gfx.clone(), key_cs.clone()]);
        let report = load_for_keys(&dir, &both);
        assert_eq!(report.skipped, 0);
        assert_eq!(report.pipelines.len(), 2);

        // Re-opening trims the torn tail cleanly and remembers existing keys.
        let reopened = StoreState::open(dir.clone());
        assert!(reopened.keys.contains(&parse_key_hex(&key_gfx).unwrap()));
        assert!(reopened.keys.contains(&parse_key_hex(&key_cs).unwrap()));
    }

    #[test]
    fn corrupt_shader_or_bad_magic_is_skipped_safely() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join(SHADERS_FILE), b"BAD!123456").unwrap();
        std::fs::write(dir.join(DESCS_FILE), b"BAD!123456").unwrap();
        let wanted = HashSet::from(["00".repeat(16)]);
        let report = load_for_keys(dir, &wanted);
        assert!(report.pipelines.is_empty());
    }
}
