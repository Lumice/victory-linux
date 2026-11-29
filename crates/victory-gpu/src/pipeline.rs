//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light (`crate::ambient`).
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// Whether its code walks the ray-tracing structures, once looked at
    /// ([`Shader::walks`]).
    #[cfg(windows)]
    walks: OnceLock<bool>,
    /// Static memory/UAV write flags extracted directly from the console
    /// shader container before DXIL translation (`pipeline_wait`).
    static_writes: OnceLock<crate::segment_hazard::WriteFlags>,
    /// Per-binding static buffer UAV write set (`VICTORY_PAGE_WRITES_TRACK=1`),
    /// computed lazily on first bind when the switch is enabled.
    #[cfg(windows)]
    uav_writes: OnceLock<crate::page_writes::BufferWriteBindings>,
}

impl Shader {
    /// Program name as spelled in the shader container (`CS_...`, `MS_...`, `PS_...`),
    /// skipping `SV_*` system-value semantics (Flamingo 03479ddf).
    pub(crate) fn program_name(&self) -> Option<&str> {
        crate::drawdebug::program_name(&self.container)
    }

    /// Static memory/UAV write flags for cold-start wait classification,
    /// computed lazily from the console shader container without waiting for
    /// DXIL translation.
    pub(crate) fn static_writes(&self) -> crate::segment_hazard::WriteFlags {
        *self
            .static_writes
            .get_or_init(|| crate::pipeline_wait::classify_shader_container_writes(&self.container))
    }

    /// Whether this container carries a valid console `DXIL` part (used to skip
    /// non-DXIL blobs during cold speculative compute precompile).
    #[cfg(windows)]
    pub(crate) fn has_dxil_part(&self) -> bool {
        use victory_shader::{Container, FourCC};
        Container::parse(&self.container).is_ok_and(|c| c.part(FourCC::DXIL).is_some())
    }
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)?;
        match self.program_name() {
            Some(name) => write!(f, " {name}"),
            None => Ok(()),
        }
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(bytes)).flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                walks: OnceLock::new(),
                static_writes: OnceLock::new(),
                #[cfg(windows)]
                uav_writes: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group (victory-nvidia 59e76d10:
    /// a `DispatchX` counted in threads becomes groups of these).
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Instruction-level memory write flags from GFX10 machine code
    /// (`segment_hazard::classify_gfx10_writes`), or `WriteFlags::UNKNOWN`
    /// when native programs are absent.
    pub(crate) code_writes: crate::segment_hazard::WriteFlags,
    /// Whether any native program in the container or its translated user data
    /// references `RootType::ResourceHeap` (SM 6.6 bindless resource heap).
    pub(crate) has_resource_heap: bool,
    /// Whether any native program declares an unrecognized `ResourceType::Other`.
    pub(crate) has_other_resource: bool,
    /// Whether any native program declares a 4-dword (buffer) or 8-dword
    /// (image/texture) `ResourceType::Uav` in `UsedResource`.
    pub(crate) has_table_buffer_uav: bool,
    pub(crate) has_table_image_uav: bool,
    /// True when `host.dxil` came from `VICTORY_SHADER_OVERRIDE_DIR`.
    pub(crate) overridden: bool,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.hash, self.stage, &self.container);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                let name = self.program_name().unwrap_or("?");
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        name,
                        overridden = t.overridden,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        name,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
fn translate(hash: &str, stage: &'static str, container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let mut host = crate::shader_cache::host_shader(container)?;
    let overridden =
        if let Some((path, bytes)) = crate::drawdebug::load_shader_override(hash, stage) {
            let override_hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
            tracing::info!(
                stage,
                hash,
                name = crate::drawdebug::program_name(container).unwrap_or("?"),
                path = %path.display(),
                orig_bytes = host.dxil.len(),
                override_bytes = bytes.len(),
                override_hash = %override_hash,
                "VICTORY_SHADER_OVERRIDE_DIR: replacing translated DXIL"
            );
            host.dxil = bytes;
            true
        } else {
            false
        };
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let code_writes = if programs.is_empty() {
        crate::segment_hazard::WriteFlags::UNKNOWN
    } else {
        programs
            .iter()
            .fold(crate::segment_hazard::WriteFlags::NONE, |acc, p| {
                acc | crate::segment_hazard::classify_gfx10_writes(&p.code)
            })
    };
    let has_resource_heap = programs.iter().any(|p| {
        p.layout
            .iter()
            .any(|rp| rp.root == victory_shader::RootType::ResourceHeap)
    }) || host
        .user_data
        .iter()
        .any(|u| u.root == victory_shader::RootType::ResourceHeap);
    let mut has_other_resource = false;
    let mut has_table_buffer_uav = false;
    let mut has_table_image_uav = false;
    for u in programs.iter().flat_map(|p| &p.used) {
        match u.kind {
            victory_shader::ResourceType::Uav => {
                if u.dwords == 8 {
                    has_table_image_uav = true;
                } else {
                    has_table_buffer_uav = true;
                }
            }
            victory_shader::ResourceType::Other(_) => has_other_resource = true,
            _ => {}
        }
    }
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Ok(Translated {
        host,
        threads,
        used,
        stores,
        code_writes,
        has_resource_heap,
        has_other_resource,
        has_table_buffer_uav,
        has_table_image_uav,
        overridden,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). One that cannot be made turns the
/// builder off for the rest of the run.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none): looked at again once
    /// the title creates another (victory-nv-lite 2c4b6f5d).
    off: usize,
    /// No stage runs before this frame ([`builder_rests`]).
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    is_builder(this) && quarantine_on()
}

/// `VICTORY_BVH_QUARANTINE=1` ([`builder_quarantined`]).
#[cfg(windows)]
pub(crate) fn quarantine_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
impl Shader {
    /// Whether the program walks the ray-tracing structures: its code has
    /// an `image_bvh_intersect_ray` or `image_bvh64_intersect_ray`. Looked
    /// at once, when a dispatch first asks.
    fn walks(&self) -> bool {
        *self.walks.get_or_init(|| container_walks(&self.container))
    }

    /// Per-binding static buffer UAV store set (`VICTORY_PAGE_WRITES_TRACK=1`),
    /// computed lazily once per unique shader container without modifying
    /// `victory-shader` or invalidating the disk shader cache.
    pub(crate) fn uav_writes(&self) -> &crate::page_writes::BufferWriteBindings {
        self.uav_writes.get_or_init(|| {
            if let Some(t) = self.translated.get().and_then(Option::as_ref)
                && !t.code_writes.contains(crate::segment_hazard::WriteFlags::BUFFER_STORE)
                && !t.code_writes.contains(crate::segment_hazard::WriteFlags::UNKNOWN)
            {
                return crate::page_writes::BufferWriteBindings::default();
            }
            container_uav_writes(&self.container)
        })
    }
}

/// Computes per-binding buffer UAV write targets from a console container's
/// native GFX10 programs.
#[cfg(windows)]
fn container_uav_writes(container: &[u8]) -> crate::page_writes::BufferWriteBindings {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return crate::page_writes::BufferWriteBindings::conservative(
            crate::page_writes::ShaderFallbackReason::NoNativePrograms,
        );
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return crate::page_writes::BufferWriteBindings::conservative(
            crate::page_writes::ShaderFallbackReason::NoNativePrograms,
        );
    };
    let Ok(programs) = victory_shader::native_programs(part.data) else {
        return crate::page_writes::BufferWriteBindings::conservative(
            crate::page_writes::ShaderFallbackReason::DecodeFailed,
        );
    };
    crate::page_writes::analyze_programs_buffer_writes(&programs)
}

/// Whether a console container's code tests rays against the nodes of a
/// ray-tracing structure.
#[cfg(windows)]
fn container_walks(container: &[u8]) -> bool {
    use victory_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(|p| code_walks(&p.code)))
}

/// Whether native code has a ray-tracing node test.
#[cfg(windows)]
fn code_walks(code: &[u8]) -> bool {
    victory_shader::gfx10::decode(code).is_ok_and(|code| code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))))
}

/// Dispatches held back by [`walk_held`] since the last frame line.
#[cfg(windows)]
pub(crate) static WALKS_HELD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a dispatch with the title's pipeline `this` is held back
/// because its program walks ray-tracing structures nothing has built
/// (`VICTORY_BVH_HOLD=1`; off by default).
///
/// The structure builder does not run (see [`Builder`]: only with
/// `VICTORY_BVH_BUILDER=1`, and then only whole, which a host of 32-lane
/// waves does not manage yet). The title's ray-traced passes run all the
/// same: 64 programs of its shader pack test rays against structure nodes
/// (ray-traced shadows, screen probes, reflections, the irradiance cache;
/// one of them, `CS_IrradianceCache_ShadowTrace_WithFar` f607780aa8e502d0,
/// from the first world frame on in every run). Each walks, in a loop the
/// title bounds at 65,535 steps a wave, whatever bytes lie where the
/// structure would be: what it returns is not a picture of the scene, and
/// how long it runs depends on those bytes. Upstream's pull request 2311
/// measured a card hung in exactly that dispatch on an NVIDIA card, every
/// run, and both card losses of ours since the draw windows' own fault was
/// fixed (runs 208 and 224) came within a second of the first use of the
/// programs that shade those rays' hits (`CS_RaytracingResolve`).
///
/// With the switch such a dispatch is dropped until the builder has run
/// whole. What the passes would have written stays as the title left it
/// (their targets are not cleared by us): the picture has to be looked at.
#[cfg(windows)]
pub(crate) fn walk_hold_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_HOLD").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
pub(crate) fn walk_held(this: This) -> bool {
    if this.is_null() || !walk_hold_enabled() {
        return false;
    }
    let p = pipeline(this);
    if !p.shaders.iter().any(|s| s.stage == "compute" && s.walks()) {
        return false;
    }
    // (Asked only for the few programs that walk: the lock is the builder's.)
    if BUILDER.lock().unwrap_or_else(|e| e.into_inner()).whole {
        return false;
    }
    if WALKS_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                shaders = ?p.shaders,
                "a dispatch of a program that walks ray-tracing structures is held back: the structure builder has not                  built them (VICTORY_BVH_HOLD=1); the first one"
            );
        });
    }
    true
}

/// Whether a console compute shader container is one of the title's ray-tracing
/// skinning passes (`CSComputeSkinning*`, ~30 programs across the title; 10
/// pipelines / 96 dispatches per frame in the opening rooms). With the BVH
/// builder off (`VICTORY_BVH_BUILDER != 1`), nothing reads what they write.
///
/// Explicitly does NOT match `CSGenerateHairVB` (read by
/// `CS_GenerateShadowMasks_HairOnly`; skipping it causes blocky orange hair per
/// edsuuu/VI-BR-PORT@b120167f) or raster skinning (`CS_PedStandardSkinning*`,
/// `CS_PosOnlyLodSkinning*`, `computeclothSkinning`).
pub(crate) fn is_rt_skinning_container(container: &[u8]) -> bool {
    const PREFIX: &[u8] = b"CSComputeSkinning";
    container.windows(PREFIX.len()).any(|w| w == PREFIX)
}

/// Pure evaluation of `VICTORY_SKIP_RT_SKIN` (opt-in, default off): active only
/// when `VICTORY_SKIP_RT_SKIN=1` and neither `VICTORY_BVH_BUILDER=1` nor
/// `VICTORY_RT_SKIN=1` is set.
pub(crate) fn skip_rt_skin_from(
    skip: Option<&str>,
    builder: Option<&str>,
    rt_skin: Option<&str>,
) -> bool {
    skip.is_some_and(|v| v.trim() == "1")
        && builder.is_none_or(|v| v.trim() != "1")
        && rt_skin.is_none_or(|v| v.trim() != "1")
}

/// Parses 16-hex shader container hashes (`Shader::hash`) for
/// `VICTORY_LEAVE_OUT=<hash>,...` (opt-in, default empty). Splits on ASCII
/// whitespace, `,`, or `;` and ignores `#` comments.
pub(crate) fn parse_leave_out(value: &str) -> std::collections::HashSet<String> {
    let mut set = std::collections::HashSet::new();
    for line in value.lines() {
        let line = line.split('#').next().unwrap_or("");
        for token in line.split(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';')) {
            if token.len() == 16 && token.bytes().all(|b| b.is_ascii_hexdigit()) {
                set.insert(token.to_ascii_lowercase());
            }
        }
    }
    set
}

/// Returns the matching 16-hex shader hash if any stage in `shaders` is listed
/// in `list` (`VICTORY_LEAVE_OUT`).
pub(crate) fn match_leave_out<'a>(
    shaders: &'a [Arc<Shader>],
    list: &std::collections::HashSet<String>,
) -> Option<&'a str> {
    if list.is_empty() {
        return None;
    }
    shaders
        .iter()
        .find(|s| list.contains(&s.hash))
        .map(|s| s.hash.as_str())
}

/// Dispatches skipped by [`skips_rt_skin`] since the last frame line.
#[cfg(windows)]
pub(crate) static RT_SKIN_SKIPPED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Whether `VICTORY_SKIP_RT_SKIN=1` skips dead RT skinning passes
/// (`CSComputeSkinning*`) while the BVH builder is off. Opt-in, default off.
#[cfg(windows)]
pub(crate) fn skip_rt_skin_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let skip = std::env::var("VICTORY_SKIP_RT_SKIN").ok();
        let builder = std::env::var("VICTORY_BVH_BUILDER").ok();
        let rt_skin = std::env::var("VICTORY_RT_SKIN").ok();
        let on = skip_rt_skin_from(skip.as_deref(), builder.as_deref(), rt_skin.as_deref());
        if on {
            tracing::info!(
                "VICTORY_SKIP_RT_SKIN=1: skipping CSComputeSkinning* RT skinning passes (BVH builder off; CSGenerateHairVB kept)"
            );
        }
        on
    })
}

#[cfg(windows)]
pub(crate) fn is_rt_skin_shaders(shaders: &[Arc<Shader>]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && is_rt_skinning_container(&s.container))
}

/// Whether a dispatch of `this` is skipped as a dead RT skinning pass
/// (`VICTORY_SKIP_RT_SKIN=1`).
#[cfg(windows)]
pub(crate) fn skips_rt_skin(this: This) -> bool {
    if this.is_null() || !skip_rt_skin_enabled() {
        return false;
    }
    let p = pipeline(this);
    if !p.rt_skin {
        return false;
    }
    if RT_SKIN_SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                shaders = ?p.shaders,
                "first RT skinning dispatch skipped (VICTORY_SKIP_RT_SKIN=1; BVH builder off)"
            );
        });
    }
    true
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there). It turned the
/// builder off for the rest of the run before (victory-nv-lite 2c4b6f5d).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// Whether `VICTORY_BVH_BUILDER=1` enables the console ray-tracing structure
/// builder.
#[cfg(windows)]
pub(crate) fn builder_allowed() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    *ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"))
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// One of the dead RT skinning passes (`CSComputeSkinning*`).
    #[cfg(windows)]
    rt_skin: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(
            pipeline = ?this,
            frame,
            stage = shader.stage,
            size = shader.container.len(),
            hash = %shader.hash,
            name = shader.program_name().unwrap_or("?"),
            "first bind"
        );
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Fast path for graphics draws: returns the host pipeline immediately when it
/// is already built and recorded as used, avoiding render-target descriptor
/// reads on the warm draw hot path.
#[cfg(windows)]
pub(crate) fn host_pipeline_ready_fast<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let host = &pipeline(this).host;
    let hp = host.peek()?;
    host.is_used().then_some(hp)
}

/// The host pipeline of a title graphics/mesh pipeline, classifying its
/// cold-start wait rule from static shader writes plus the bound render targets
/// and depth attachment.
#[cfg(windows)]
pub(crate) fn host_pipeline_for_draw<'a>(
    this: This,
    targets: &[crate::pipeline_wait::TargetDesc],
    has_depth: bool,
) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let host = &pipeline(this).host;
    let rule = crate::pipeline_wait::classify_draw_wait_rule(
        host.class(),
        crate::pipeline_wait::DrawTargetContext {
            targets,
            has_depth,
            pipeline_first_draw: !host.was_drawn(),
        },
    );
    make::ready_with_rule(host, rule)
}

/// Marks a pipeline as having completed at least one draw (used by
/// [`crate::pipeline_wait::WaitRule::TargetFirstWrite`]).
#[cfg(windows)]
pub(crate) fn mark_drawn(this: This) {
    if this.is_null() {
        return;
    }
    pipeline(this).host.mark_drawn();
}

/// Non-blocking `SetPipelineState` prefetch: if `VICTORY_PIPELINE_WAIT_COMPUTE`
/// is active and `this` is a still-unbuilt statically critical pipeline
/// (`Compute`, `GraphicsWrite`, or `BakeFallback`), promote it to `URGENT` at
/// bind time so workers start compiling before the first dispatch/draw waits.
#[cfg(windows)]
pub(crate) fn prefetch_on_bind(this: This) {
    if this.is_null() || crate::pipeline_wait::compute_wait_budget().is_none() {
        return;
    }
    let p = pipeline(this);
    if p.host.is_made() || p.host.queue_state_is_at_least_urgent() {
        return;
    }
    if p.builder && !builder_allowed() {
        return;
    }
    if p.rt_skin && skip_rt_skin_enabled() {
        return;
    }
    if walk_hold_enabled() && p.shaders.iter().any(|s| s.stage == "compute" && s.walks()) {
        return;
    }
    if p.host.class().is_critical() {
        make::start_urgent_nowait(&p.host);
    }
}

/// Notifies the cold speculative compute precompiler that a frame presented
/// with `draws_this_frame` host draws.
#[cfg(windows)]
pub(crate) fn note_frame_presented(draws_this_frame: u64) {
    make::note_frame_presented(draws_this_frame);
}

/// Returns the already-built host pipeline without queueing, bumping priority,
/// or waiting. Used by non-execution state probes (`may_store`,
/// `draw_ends_window`, diagnostics, post-draw capture).
#[cfg(windows)]
pub(crate) fn host_pipeline_peek<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    pipeline(this).host.peek()
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Per-frame cold-start pipeline wait/drop summary line, if any cold-start
/// wait, drop, bump, or speculative compile activity occurred since the last call.
#[cfg(windows)]
pub(crate) fn wait_stats_line(frames: f64) -> Option<String> {
    let interval = crate::pipeline_wait::take_interval();
    let totals = crate::pipeline_wait::totals();
    crate::pipeline_wait::format_interval_line(
        &interval,
        &totals,
        frames,
        crate::pipeline_wait::policy_summary(),
    )
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (release builds too: the reasons name the shaders that do not
/// translate and the pipelines the host refused, by how many draws each
/// costs).
#[cfg(windows)]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Checks `VICTORY_SKIP_PIPELINES` (and `_FILE`) for a draw/dispatch of `this`
/// in `frame`, returning `Some(reason)` when skipped. Advances any per-frame
/// `@n` counter once per call.
#[cfg(windows)]
pub(crate) fn check_skip(this: This, frame: u64) -> Option<String> {
    crate::stale::note_pipeline(this);
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let stage_hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    crate::drawdebug::check_skip(p.host.key(), &stage_hashes, frame)
}

/// For the stale-copy detector (`crate::stale`): how output names `this`
/// (program names and stage hashes), and the hashes `VICTORY_STALE_PIPELINES`
/// is matched with (the pipeline's key and its stage hashes).
#[cfg(windows)]
pub(crate) fn stale_label(this: This) -> (String, Vec<String>) {
    if this.is_null() {
        return ("no pipeline".to_owned(), Vec::new());
    }
    let p = pipeline(this);
    let names: Vec<&str> = p.shaders.iter().map(|s| s.program_name().unwrap_or("?")).collect();
    let stages: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    let mut hashes = vec![p.host.key().to_owned()];
    hashes.extend(stages.iter().map(|h| (*h).to_owned()));
    (format!("{} [{}]", names.join("+"), stages.join(",")), hashes)
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline.
#[cfg(windows)]
pub(crate) fn note_drop(this: This) {
    let (why, rule, being_made) = if this.is_null() {
        (
            Some("no pipeline set".to_owned()),
            crate::pipeline_wait::WaitRule::GraphicsPlain,
            false,
        )
    } else {
        let host = &pipeline(this).host;
        let why = make::missing(host);
        let being_made = why.as_deref() == Some("being made");
        (why, host.class(), being_made)
    };
    if let Some(why) = why {
        crate::pipeline_wait::record_drop(rule, being_made);
        note_why(why);
    }
}

/// Counts a graphics/mesh draw dropped for want of a host pipeline, attributing
/// the drop to its draw-time effective [`crate::pipeline_wait::WaitRule`].
#[cfg(windows)]
pub(crate) fn note_drop_for_draw(
    this: This,
    targets: &[crate::pipeline_wait::TargetDesc],
    has_depth: bool,
) {
    let (why, rule, being_made) = if this.is_null() {
        (
            Some("no pipeline set".to_owned()),
            crate::pipeline_wait::WaitRule::GraphicsPlain,
            false,
        )
    } else {
        let host = &pipeline(this).host;
        let why = make::missing(host);
        let being_made = why.as_deref() == Some("being made");
        let rule = crate::pipeline_wait::classify_draw_wait_rule(
            host.class(),
            crate::pipeline_wait::DrawTargetContext {
                targets,
                has_depth,
                pipeline_first_draw: !host.was_drawn(),
            },
        );
        (why, rule, being_made)
    };
    if let Some(why) = why {
        crate::pipeline_wait::record_drop(rule, being_made);
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why`.
#[cfg(windows)]
pub(crate) fn note_why(why: String) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first.
#[cfg(windows)]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = make::pending(shaders.clone(), graphics);
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    let rt_skin = is_rt_skin_shaders(&shaders);
    #[cfg(windows)]
    let walk_held_early =
        walk_hold_enabled() && shaders.iter().any(|s| s.stage == "compute" && s.walks());
    #[cfg(windows)]
    make::early(&host, builder, walk_held_early);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        rt_skin,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        // A subobject cut short by the stream's end is not read (it was,
        // past the title's bytes).
        if size > desc.size - at {
            tracing::warn!(kind, at, size, total = desc.size, "truncated pipeline subobject; the rest is ignored");
            break;
        }
        if let Some(stage) = stage {
            // SAFETY: `at + size <= desc.size`, and a shader subobject
            // (24 bytes) has its bytecode at +8, not necessarily aligned.
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
mod library;

/// Host pipelines created and loaded from the library since the start
/// (`crate::framelog`).
#[cfg(windows)]
pub(crate) fn frame_log_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (library::MADE.load(Relaxed), library::LOADED.load(Relaxed))
}
#[cfg(windows)]
mod make;
pub(crate) mod samplers;
#[cfg(windows)]
mod warm_store;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    samplers::use_folder(dir.clone());
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

/// Runs blocking boot pipeline warm-up (`VICTORY_WARM_BLOCK_SECS=<N>`):
/// hands saved early pipelines to the compile workers before title start and
/// waits until all resolve or N seconds elapse.
#[cfg(windows)]
pub fn warm_boot() {
    make::warm_boot();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    #[test]
    fn rt_skinning_container_matches_cs_compute_skinning_only() {
        for matched in [
            b"DXBC...\0CSComputeSkinningDefaultVelocity\0".as_slice(),
            b"DXBC...\0CSComputeSkinningRigidVelocity\0".as_slice(),
            b"DXBC...\0CSComputeSkinningPedBlendShapesSecMotionVelocity\0".as_slice(),
        ] {
            assert!(
                is_rt_skinning_container(matched),
                "expected RT skinning match for {:?}",
                String::from_utf8_lossy(matched)
            );
        }
        // CSGenerateHairVB is read by CS_GenerateShadowMasks_HairOnly (must NOT
        // be skipped); raster skinning and cloth skinning must also remain.
        for kept in [
            b"DXBC...\0CSGenerateHairVB\0".as_slice(),
            b"DXBC...\0CS_PedStandardSkinning_0\0".as_slice(),
            b"DXBC...\0CS_PosOnlyLodSkinning\0".as_slice(),
            b"DXBC...\0computeclothSkinning\0".as_slice(),
            b"DXBC...\0bvh_skinningCS\0".as_slice(),
            b"".as_slice(),
        ] {
            assert!(
                !is_rt_skinning_container(kept),
                "unexpected RT skinning match for {:?}",
                String::from_utf8_lossy(kept)
            );
        }
    }

    #[test]
    fn skip_rt_skin_defaults_off_and_respects_overrides() {
        assert!(!skip_rt_skin_from(None, None, None));
        assert!(!skip_rt_skin_from(Some("0"), None, None));
        assert!(skip_rt_skin_from(Some("1"), None, None));
        assert!(skip_rt_skin_from(Some(" 1 "), Some("0"), Some("0")));
        assert!(!skip_rt_skin_from(Some("1"), Some("1"), None));
        assert!(!skip_rt_skin_from(Some("1"), None, Some("1")));
    }

    #[test]
    fn leave_out_parses_hex_hashes_and_matches_stages() {
        assert!(parse_leave_out("").is_empty());
        let list = parse_leave_out(
            "02384A60FDA6F2D0, 731a39171b568298 # decal defrag + heat haze\nnot-a-hash; 1234",
        );
        assert_eq!(list.len(), 2);
        assert!(list.contains("02384a60fda6f2d0"));
        assert!(list.contains("731a39171b568298"));

        let s = shader("compute", b"leave-out-test-shader");
        assert_eq!(match_leave_out(std::slice::from_ref(&s), &list), None);
        let mut with_s = list.clone();
        with_s.insert(s.hash.clone());
        assert_eq!(match_leave_out(std::slice::from_ref(&s), &with_s), Some(s.hash.as_str()));
    }

    #[test]
    fn truncated_pipeline_stream_is_not_read_past_size() {
        let vs = [1u8, 2, 3, 4];
        let mut buf = [0u8; 40];
        let put = |buf: &mut [u8], at: usize, v: u64| buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
        // A vertex shader subobject (kind 1, 24 bytes) in a stream of 8.
        put(&mut buf, 0, 1);
        put(&mut buf, 8, vs.as_ptr() as u64);
        put(&mut buf, 16, vs.len() as u64);
        let desc = StreamDesc { size: 8, stream: buf.as_ptr() };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        assert!(shaders(p).is_empty());
        release(p);
        // Render-target formats (kind 15, 40 bytes) in a stream of 8.
        buf.fill(0);
        put(&mut buf, 0, 15 | (28u64 << 32));
        put(&mut buf, 32, 1u64 << 32);
        let desc = StreamDesc { size: 8, stream: buf.as_ptr() };
        let mut p = std::ptr::null();
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p), S_OK);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.targets.NumRenderTargets, 0);
        }
        release(p);
    }
}
