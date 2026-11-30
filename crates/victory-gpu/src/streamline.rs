//! NVIDIA DLSS Super Resolution, DLSS Frame Generation and Reflex through
//! NVIDIA Streamline, loaded at run time from a folder of the user's; all
//! off by default. Off, nothing here runs: no library is loaded, the device,
//! queues, swap chain, present and memory are as before.
//!
//! - `VICTORY_DLSS=1`: the title's FidelityFX upscaling (its `ffxDispatch`,
//!   taken by `victory_hle::modules::ffx`) is done by DLSS instead, from the
//!   same colour, depth, motion vectors, exposure and reactive mask into the
//!   same output, at the same place of the title's command list.
//!   `VICTORY_DLSS_MODE` (quality, balanced, performance, ultraperformance,
//!   dlaa) is the scene scale the app patches the title's FidelityFX path to;
//!   the DLSS mode follows the sizes the title then passes.
//!   `VICTORY_DLSS_PRESET` (default, auto, e, f, j, k, l, m) picks the model.
//! - `VICTORY_FRAMEGEN=1`: DLSS Frame Generation on our present, with Reflex
//!   low latency on while it is (it needs Reflex's markers). The swap chain
//!   is made through Streamline's factory proxy, on a queue made through its
//!   device proxy: the direct queue, or with `VICTORY_PRESENT_QUEUE=1` the
//!   swap chain's own queue. `VICTORY_FRAMEGEN_X=2..6`: frames shown for
//!   each one rendered (2). `VICTORY_FRAMEGEN_UI=0`: the Series S interface
//!   plane is not tagged.
//! - `VICTORY_STREAMLINE_DIR`: the folder of `sl.interposer.dll`, its plugins
//!   and NGX's DLLs (default [`DEFAULT_DIR`]); `VICTORY_STREAMLINE_LOG=<dir>`:
//!   Streamline's own verbose log there.
//!
//! Frame generation reads the depth and motion vectors of the title's last
//! upscaling. They are copied, at the upscaling's place in the title's list,
//! into textures of ours ([`INPUT_SLOTS`] in turn), and the present tags the
//! copies, in a state that never changes: the title's own textures are
//! rewritten by the next frame while the present (on the present queue, which
//! the direct queue never waits for) may still read them. The two planes of a
//! Series S present (the scene, and the interface over it) are copied the
//! same way in the present's own list and tagged as the colour without the
//! interface and the interface.
//!
//! Anything missing (the folder, a signature, a feature on this GPU, the
//! device hand-over) leaves the title's upscaling as it was and our plain
//! present, with a warning in the log. Streamline is used with manual
//! hooking: nothing of D3D12 or DXGI is hooked globally; only the objects
//! handed to `slUpgradeInterface` are proxies.
//!
//! Ported from victory-nvidia (trustno1-coder/victory-nvidia @ 829188e9,
//! `crates/victory-gpu/src/streamline.rs`, GPL-3.0-or-later): the switches,
//! the library's loading and checks, the device and swap chain hand-over,
//! the DLSS evaluation and the frame-generation present (markers, constants,
//! tags, options, state). Left out: FSR 3 frame generation, the settings
//! menu, the movie gate, the hudless copy for Series X, `upscaler-check`.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;
pub mod plan;

pub use plan::Mode;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

/// Where `sl.interposer.dll` is looked for without `VICTORY_STREAMLINE_DIR`.
pub const DEFAULT_DIR: &str = r"C:\dev\sdk\streamline-sdk-v2.14.16\bin\x64";
const INTERPOSER: &str = "sl.interposer.dll";
/// The project id NGX is given (engine "custom", no NVIDIA application id);
/// victory-nvidia's.
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"VIctory 0.1";
/// The viewport of the upscaling; frame generation wants 0.
const VIEWPORT_DLSS: u32 = 1;
const VIEWPORT_FG: u32 = 0;

/// What the user asked for, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    pub dlss: bool,
    pub framegen: bool,
    pub mode: Mode,
    pub preset: u32,
    pub dir: PathBuf,
    /// `VICTORY_DLSS_JITTER` and `VICTORY_DLSS_MV`: sign or scale fixes.
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    /// `VICTORY_DLSS_REACTIVE=0`: the reactive mask is not given to DLSS.
    pub reactive: bool,
    /// `VICTORY_STREAMLINE_LOG=<folder>`: Streamline's own log there, verbose.
    pub log_dir: Option<PathBuf>,
    /// `VICTORY_FRAMEGEN_UI=0`: a two-plane present's planes are not tagged
    /// as the colour without the interface and the interface.
    pub interface: bool,
}

impl Asked {
    /// The switches; an unknown mode or preset name is an error.
    pub fn from_env() -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let on = |name: &str| var(name).is_some_and(|v| v.trim() == "1");
        let mode = match var("VICTORY_DLSS_MODE") {
            Some(name) => Mode::from_name(&name).ok_or_else(|| {
                format!("VICTORY_DLSS_MODE={name}: not one of dlaa, quality, balanced, performance, ultraperformance")
            })?,
            None => Mode::Quality,
        };
        let preset = match var("VICTORY_DLSS_PRESET") {
            Some(name) => plan::preset(&name)
                .ok_or_else(|| format!("VICTORY_DLSS_PRESET={name}: not one of default, auto, e, f, j, k, l, m"))?,
            None => 0,
        };
        Ok(Asked {
            dlss: on("VICTORY_DLSS"),
            framegen: on("VICTORY_FRAMEGEN"),
            mode,
            preset,
            dir: var("VICTORY_STREAMLINE_DIR").map_or_else(|| PathBuf::from(DEFAULT_DIR), PathBuf::from),
            jitter: plan::pair(var("VICTORY_DLSS_JITTER").as_deref()),
            mvec: plan::pair(var("VICTORY_DLSS_MV").as_deref()),
            reactive: var("VICTORY_DLSS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            log_dir: var("VICTORY_STREAMLINE_LOG").filter(|v| !v.trim().is_empty() && v.trim() != "0").map(PathBuf::from),
            interface: var("VICTORY_FRAMEGEN_UI").is_none_or(|v| v.trim() != "0"),
        })
    }

    pub fn any(&self) -> bool {
        self.dlss || self.framegen
    }

    /// The mode the console's title takes in its place ([`Mode::on_console`]:
    /// on Series S, quality for DLAA); true if it changed.
    pub fn fit_console(&mut self, series_s: bool) -> bool {
        let mode = self.mode.on_console(series_s);
        let changed = mode != self.mode;
        self.mode = mode;
        changed
    }
}

/// What [`init`] made available.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    pub dlss: bool,
    pub framegen: bool,
}

/// One upscaling the title asked for: a FidelityFX `ffxDispatch` of an
/// upscale, in its own terms (`victory_hle::modules::ffx` reads it).
#[derive(Clone, Copy, Debug)]
pub struct Upscale {
    /// The FidelityFX context.
    pub context: usize,
    /// The title's command list.
    pub list: *const c_void,
    /// Colour, depth, motion vectors, exposure, reactive mask, transparency
    /// and composition mask, output: the title's resource (null if none) and
    /// the FidelityFX state it is in.
    pub resources: [(*const c_void, u32); 7],
    pub camera: plan::Camera,
    pub pre_exposure: f32,
    pub frame_ms: f32,
}

// SAFETY: pointers to title objects that live until the list has run (the
// title's part, as on the console); nothing else is shared.
unsafe impl Send for Upscale {}

pub const COLOUR: usize = 0;
pub const DEPTH: usize = 1;
pub const MOTION: usize = 2;
pub const EXPOSURE: usize = 3;
pub const REACTIVE: usize = 4;
pub const OUTPUT: usize = 6;

/// What became of an upscaling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// DLSS did it: nothing else must run.
    Dlss,
    /// Only noted for frame generation: the caller upscales as before.
    Noted,
    /// Neither: the caller upscales as before. Why, for the log.
    No(&'static str),
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this owns the reference LoadLibraryExW took.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: a module handle.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

/// The library's exported functions.
struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    evaluate_feature: abi::SlEvaluateFeature,
    free_resources: abi::SlFreeResources,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

/// What is on once the library is in: the switches and the features found.
struct Plan {
    asked: Asked,
    dlss: bool,
    framegen: bool,
}

static PLAN: OnceLock<Plan> = OnceLock::new();

/// The per-feature functions, once the device is set.
#[derive(Default)]
struct Functions {
    dlss_optimal: Option<abi::SlDlssGetOptimalSettings>,
    dlss_set_options: Option<abi::SlDlssSetOptions>,
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
static DLSS_READY: AtomicBool = AtomicBool::new(false);
static FG_READY: AtomicBool = AtomicBool::new(false);

/// Streamline's proxies kept for frame generation: its proxy of the device,
/// which makes the queue the swap chain is made on, and that queue's proxy.
struct Proxies {
    device: ID3D12Device,
    queue: Mutex<Option<ID3D12CommandQueue>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: as above.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();
/// Our present goes through Streamline's swap chain.
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);

/// Library calls that are not thread safe, and what the upscaling keeps
/// between frames, one caller at a time.
struct Calls {
    /// What DLSS answered by output size and mode: the optimal render size
    /// and the mode's minimum and maximum (none where it answered no size).
    optimal: Vec<([u32; 2], u32, Option<[[u32; 2]; 3]>)>,
    /// The mode and sizes the last options named.
    last: Option<(u32, [u32; 2], [u32; 2])>,
    /// Frame generation: on, the frames for each rendered one last asked of
    /// it (0 off), and the frame whose simulation began.
    framegen_on: bool,
    framegen_times: u32,
    simulating: Option<u32>,
    /// Whether Reflex low latency is on ([`set_reflex`]).
    reflex_on: bool,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
    framegen_on: false,
    framegen_times: 0,
    simulating: None,
    reflex_on: false,
});

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// Counters since the last frame-rate line: upscalings done by DLSS, failed,
// left to the title's path; presents with frame generation on and off,
// frames it reported shown; and in all.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static FG_ON: AtomicU64 = AtomicU64::new(0);
static FG_OFF: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN: AtomicU64 = AtomicU64::new(0);
static EVALUATED_ALL: AtomicU64 = AtomicU64::new(0);
static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
static OVER_BUDGET_ALL: AtomicU64 = AtomicU64::new(0);
static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static FG_ON_ALL: AtomicU64 = AtomicU64::new(0);
/// Upscalings noted so far (their ids).
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The driver's DLSS refused the evaluations Streamline gave it ("NGX
/// evaluate feature failed", through [`log_message`]): once nearly every one
/// fails ([`dlss_failing`]) DLSS is left alone for the run and the title's
/// upscaling runs as before (victory-nvidia #449: a driver-side DLSS
/// override, 599 of 600 evaluations refused, a black picture).
static NGX_FAILED: AtomicU64 = AtomicU64::new(0);
static DLSS_GIVEN_UP: AtomicBool = AtomicBool::new(false);
const NGX_FAILED_ENOUGH: u64 = 90;

fn dlss_failing(failed: u64, evaluated: u64) -> bool {
    failed >= NGX_FAILED_ENOUGH && failed * 10 >= evaluated * 9
}

fn ngx_evaluate_failed(text: &str) {
    let failed = NGX_FAILED.fetch_add(1, Relaxed) + 1;
    if !DLSS_GIVEN_UP.load(Relaxed) && dlss_failing(failed, EVALUATED_ALL.load(Relaxed)) && !DLSS_GIVEN_UP.swap(true, Relaxed) {
        tracing::error!(
            failed,
            evaluated = EVALUATED_ALL.load(Relaxed),
            last = text,
            "DLSS: the driver refused nearly every upscaling; DLSS and frame generation are off for this run (a driver-side DLSS override does this)"
        );
        FG_WANTED.store(0, Relaxed);
    }
}

/// Loads Streamline from `asked.dir` and asks for what `asked` names; call
/// once, before the host device is made (`crate::host::host`) and before the
/// title's imports are bound. Fails soft: what is not there is logged and
/// left off.
pub fn init(asked: &Asked) -> Available {
    if !asked.any() {
        return Available::default();
    }
    match load_and_init(asked) {
        Ok(available) => available,
        Err(why) => {
            tracing::warn!(
                folder = %asked.dir.display(),
                "Streamline: {why}; DLSS and frame generation stay off, the title's upscaling and our present run as before"
            );
            Available::default()
        }
    }
}

fn load_and_init(asked: &Asked) -> Result<Available, String> {
    let path = std::path::absolute(asked.dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {INTERPOSER} in that folder (VICTORY_STREAMLINE_DIR)"));
    }
    verify_signature(&path)?;
    let sl = load(&path)?;
    let sl = SL.get_or_init(|| sl);
    let dir_wide: Vec<u16> = wide(&asked.dir);
    let paths = [dir_wide.as_ptr()];
    let log_wide = asked.log_dir.as_deref().map(wide);
    let mut features = Vec::new();
    if asked.dlss {
        features.push(abi::FEATURE_DLSS);
    }
    if asked.framegen {
        features.extend([abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL]);
    }
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if asked.log_dir.is_some() { abi::LOG_VERBOSE } else { abi::LOG_DEFAULT },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        // No downloads (OTA): only what is in the folder runs.
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: a filled preferences structure; the library copies what it keeps.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!("slInit failed: {} ({code})", abi::result_name(code)));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    let supported = |feature: u32| -> Result<(), Option<i32>> {
        let Some(luid) = luid else { return Err(None) };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: an adapter description that lives through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        if code == abi::RESULT_OK { Ok(()) } else { Err(Some(code)) }
    };
    let dlss = asked.dlss && report("DLSS Super Resolution", abi::FEATURE_DLSS, supported(abi::FEATURE_DLSS), sl).is_ok();
    let framegen = asked.framegen
        && report("DLSS Frame Generation", abi::FEATURE_DLSS_G, supported(abi::FEATURE_DLSS_G), sl).is_ok()
        && report("Reflex", abi::FEATURE_REFLEX, supported(abi::FEATURE_REFLEX), sl).is_ok();
    tracing::info!(
        library = %path.display(),
        sdk = "2.14.16",
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        dlss,
        framegen,
        mode = asked.mode.name(),
        preset = plan::preset_name(asked.preset),
        "Streamline loaded (manual hooking, no downloads)"
    );
    let _ = PLAN.set(Plan { asked: asked.clone(), dlss, framegen });
    Ok(Available { dlss, framegen })
}

/// Logs whether a feature is supported, with its requirements; passes through the result.
fn report(name: &str, feature: u32, supported: Result<(), Option<i32>>, sl: &Sl) -> Result<(), Option<i32>> {
    // SAFETY: plain data; pointers null, counts zero.
    let mut requirements: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    requirements.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    // SAFETY: a structure to fill.
    let asked = unsafe { (sl.get_feature_requirements)(feature, &mut requirements) };
    let needs = (asked == 0).then(|| {
        format!(
            "OS {} (needs {}), driver {} (needs {}){}{}",
            requirements.os_version_detected,
            requirements.os_version_required,
            requirements.driver_version_detected,
            requirements.driver_version_required,
            if requirements.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 { ", hardware GPU scheduling" } else { "" },
            if requirements.flags & abi::REQUIRES_VSYNC_OFF != 0 { ", v-sync off" } else { "" },
        )
    });
    match supported {
        Ok(()) => {
            tracing::info!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is supported on this GPU");
            Ok(())
        }
        Err(code) => {
            let why = match code {
                Some(c) => format!("{} ({c})", abi::result_name(c)),
                None => "no adapter".into(),
            };
            tracing::warn!(requirements = needs.as_deref().unwrap_or("?"), "Streamline: {name} is not supported here: {why}");
            Err(code)
        }
    }
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated message for the call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    // (Every plugin in the folder that was not asked for says so.)
    let noise = text.contains("since it is was not requested by the host");
    match kind {
        abi::LOG_ERROR => {
            tracing::error!(target: "streamline", "{text}");
            if text.contains("NGX evaluate feature failed") {
                ngx_evaluate_failed(text);
            }
        }
        abi::LOG_WARN if !noise => tracing::warn!(target: "streamline", "{text}"),
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

/// The adapter a device made with none named is on (as the host device is,
/// `crate::host`): its name and LUID.
fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain DXGI queries.
    unsafe {
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let len = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        Some((String::from_utf16_lossy(&desc.Description[..len]), desc.AdapterLuid))
    }
}

/// Whether `path` carries a valid Authenticode signature (the library and
/// what it loads come from the user's folder).
pub fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Security::WinTrust::*;
    let file = wide(path);
    let mut info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: file.as_ptr(),
        hFile: std::ptr::null_mut(),
        pgKnownSubject: std::ptr::null_mut(),
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut info },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: filled structures that live through both calls.
    let code = unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: as above; closes the state the first call opened.
    unsafe { WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast()) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{} is not validly signed ({:#x})", path.display(), code as u32))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let file = wide(path);
    // Its own folder and System32 only, never the current folder.
    // SAFETY: a NUL-terminated full path.
    let module =
        unsafe { LoadLibraryExW(file.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{INTERPOSER} did not load ({})", std::io::Error::last_os_error()));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} has no {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: the export of that name has the header's signature.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

/// Whether the title's FidelityFX calls are to be served (DLSS or frame
/// generation is on): `victory_hle` then puts its own in front of them.
pub fn serving() -> bool {
    PLAN.get().is_some_and(|p| p.dlss || p.framegen)
}

/// Whether DLSS is to take the title's upscale dispatches.
pub fn upscaling() -> bool {
    PLAN.get().is_some_and(|p| p.dlss)
}

/// Whether frame generation was planned at the start (the library offers
/// it): the swap chain gets [`buffers`] and is made through the proxies.
pub(crate) fn framegen_planned() -> bool {
    PLAN.get().is_some_and(|p| p.framegen)
}

/// Back buffers of our swap chain: 2 as before, 4 with frame generation
/// planned (it presents its generated frames between ours; victory-nvidia
/// takes 8 for up to 6x).
pub(crate) fn buffers(usual: u32) -> u32 {
    if framegen_planned() { usual.max(4) } else { usual }
}

/// The host device is made: Streamline is given it (`slSetD3DDevice`), the
/// feature functions are fetched, and, for frame generation, its proxy of
/// the device is kept. With `direct_queue`, the direct queue is made through
/// that proxy (the swap chain will be made on it): the native queue to use
/// for everything is returned. Without (`VICTORY_PRESENT_QUEUE=1`), the swap
/// chain's own queue is made through it later ([`present_queue`]).
pub(crate) fn device_made(device: &ID3D12Device, direct_queue: bool) -> Option<ID3D12CommandQueue> {
    let plan = PLAN.get()?;
    let sl = SL.get()?;
    // SAFETY: the native device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!("Streamline: slSetD3DDevice failed: {} ({code}); DLSS and frame generation stay off", abi::result_name(code));
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: a NUL-terminated name and an out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!("Streamline: no {} ({}, {code})", name.to_string_lossy(), abi::result_name(code));
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: the function of that name has the header's signature.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let mut functions = Functions::default();
    if plan.dlss {
        functions.dlss_optimal = f!(abi::FEATURE_DLSS, c"slDLSSGetOptimalSettings", abi::SlDlssGetOptimalSettings);
        functions.dlss_set_options = f!(abi::FEATURE_DLSS, c"slDLSSSetOptions", abi::SlDlssSetOptions);
        log_version(sl, abi::FEATURE_DLSS, "DLSS Super Resolution");
        DLSS_READY.store(functions.dlss_optimal.is_some() && functions.dlss_set_options.is_some(), Release);
    }
    let mut queue = None;
    if plan.framegen {
        functions.dlssg_set_options = f!(abi::FEATURE_DLSS_G, c"slDLSSGSetOptions", abi::SlDlssgSetOptions);
        functions.dlssg_get_state = f!(abi::FEATURE_DLSS_G, c"slDLSSGGetState", abi::SlDlssgGetState);
        functions.reflex_set_options = f!(abi::FEATURE_REFLEX, c"slReflexSetOptions", abi::SlReflexSetOptions);
        functions.pcl_set_marker = f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker);
        log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
        log_version(sl, abi::FEATURE_REFLEX, "Reflex");
        let have = functions.dlssg_set_options.is_some()
            && functions.dlssg_get_state.is_some()
            && functions.reflex_set_options.is_some()
            && functions.pcl_set_marker.is_some();
        let mut handed = false;
        if have && let Some(proxy) = proxy_device(sl, device) {
            let _ = PROXIES.set(Proxies { device: proxy, queue: Mutex::new(None) });
            handed = if direct_queue {
                queue = queue_through_proxy("the direct queue");
                queue.is_some()
            } else {
                true
            };
        }
        if handed {
            // Only while frame generation is on (victory-nvidia a920cbf1):
            // ready but off, Reflex's pacing put the presenting thread to
            // sleep in the present with the card idle behind it.
            if framegen_times() != 0 {
                set_reflex(&functions, true);
                calls().reflex_on = true;
            }
        } else {
            tracing::warn!("DLSS Frame Generation stays off: the device hand-over to Streamline did not complete");
        }
        FG_READY.store(handed, Release);
    }
    let _ = FUNCTIONS.set(functions);
    queue
}

/// Reflex low latency on (frame generation needs it) or off.
fn set_reflex(functions: &Functions, on: bool) {
    let Some(reflex) = functions.reflex_set_options else { return };
    let options = abi::ReflexOptions {
        base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
        mode: if on { abi::REFLEX_LOW_LATENCY } else { abi::REFLEX_OFF },
        frame_limit_us: 0,
        use_markers_to_optimize: false,
        virtual_key: 0,
        id_thread: 0,
    };
    // SAFETY: filled options.
    let code = unsafe { reflex(&options) };
    tracing::info!(on, code, result = abi::result_name(code), "Streamline: Reflex low latency (needed by frame generation, only while it is on)");
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: a structure to fill.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(streamline = %version.version_sl, ngx = %version.version_ngx, "Streamline: {name} loaded");
    } else {
        tracing::warn!("Streamline: {name} has no version: {} ({code})", abi::result_name(code));
    }
}

/// Streamline's proxy of `device` (frame generation hooks queue creation
/// on it), holding its own reference to the device.
fn proxy_device(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12Device> {
    let mut raw = device.as_raw();
    // SAFETY: an owned reference of ours; on success `raw` is a new proxy
    // that holds its own reference to the device.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!("Streamline: the device was not upgraded: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the proxy's one reference, now ours.
    Some(unsafe { ID3D12Device::from_raw(raw) })
}

/// A direct queue made through the device proxy: its proxy is kept for the
/// swap chain ([`swap_chain_factory`]) and the native queue returned, for
/// all our own use of it. `what` names it in the log.
fn queue_through_proxy(what: &str) -> Option<ID3D12CommandQueue> {
    let sl = SL.get()?;
    let proxies = PROXIES.get()?;
    let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() };
    // SAFETY: plain queue creation through the proxy.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxies.device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: no queue from the device proxy");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: a proxy queue; the native one comes back with a reference.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!("Streamline: no native queue behind the proxy: {} ({code})", abi::result_name(code));
        return None;
    }
    // SAFETY: the reference slGetNativeInterface added.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    tracing::info!("Streamline: {what} was made through the device proxy (frame generation)");
    *lock(&proxies.queue) = Some(proxy_queue);
    Some(native)
}

/// With `VICTORY_PRESENT_QUEUE=1` and frame generation: the swap chain's own
/// queue, made through the device proxy (the native queue; its proxy is kept
/// for the swap chain). `None` to make it as before.
pub(crate) fn present_queue() -> Option<ID3D12CommandQueue> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let queue = queue_through_proxy("the swap chain's own queue (VICTORY_PRESENT_QUEUE=1)");
    if queue.is_none() {
        FG_READY.store(false, Release);
    }
    queue
}

/// For frame generation: Streamline's proxy of `factory` and the queue
/// proxy to make the swap chain with; `None` to make it as before.
pub(crate) fn swap_chain_factory(factory: &IDXGIFactory2) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let Some(queue) = PROXIES.get().and_then(|p| lock(&p.queue).clone()) else {
        tracing::warn!("Streamline: no queue proxy to make the swap chain on; frame generation off");
        FG_READY.store(false, Release);
        return None;
    };
    let mut raw = factory.as_raw();
    // SAFETY: as for the device: a new proxy with its own reference.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!("Streamline: the DXGI factory was not upgraded: {} ({code})", abi::result_name(code));
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: the proxy's reference, now ours.
    let proxy = unsafe { IDXGIFactory2::from_raw(raw) };
    Some((proxy, queue))
}

/// The swap chain was made through the proxy (or not, after all: then
/// frame generation stays off).
pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    if proxied {
        tracing::info!("Streamline: our swap chain is Streamline's proxy; DLSS Frame Generation can run on its presents");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: the swap chain could not be made through the proxy; made as before, frame generation off"
        );
    }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: an out pointer and an index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// The upscaling `up` asked for on the title's thread: DLSS records it at
/// this place of the title's list (and with frame generation its depth and
/// motion vectors are copied there for the present); otherwise the caller
/// upscales as before.
pub fn upscale(up: &Upscale) -> Taken {
    if DLSS_GIVEN_UP.load(Relaxed) {
        return Taken::No("the driver refused DLSS's upscalings (DLSS and frame generation are off for the run)");
    }
    let plan = PLAN.get();
    let dlss = plan.is_some_and(|p| p.dlss) && DLSS_READY.load(Acquire);
    let framegen = plan.is_some_and(|p| p.framegen) && FG_READY.load(Acquire);
    if !dlss && !framegen {
        return Taken::No(if plan.is_none() {
            "Streamline is not loaded"
        } else {
            "Streamline has no device yet, or its features did not start"
        });
    }
    if [COLOUR, DEPTH, MOTION, OUTPUT].iter().any(|&i| up.resources[i].0.is_null()) {
        return Taken::No("a required texture (colour, depth, motion vectors, output) is missing");
    }
    if up.camera.render.contains(&0) || up.camera.output.contains(&0) {
        return Taken::No("an empty render or output size");
    }
    if dlss && let Err(why) = validate(up) {
        return Taken::No(why);
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
    let mut recorded = false;
    let asked = crate::list::external(up.list, |host| {
        if framegen {
            note(host, up, id);
        }
        recorded = dlss && evaluate(host, up, id);
        recorded
    });
    if !asked {
        return Taken::No("the title's list records nowhere (no host list)");
    }
    if recorded {
        Taken::Dlss
    } else if framegen {
        Taken::Noted
    } else {
        Taken::No("DLSS did not record the upscaling (see the warning above)")
    }
}

/// The caller's own upscaling ran for this one.
pub fn forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

/// What an upscaling's textures must be for DLSS, checked on the title's
/// thread: host textures, in states they can be in.
fn validate(up: &Upscale) -> Result<(), &'static str> {
    for (i, &(resource, state)) in up.resources.iter().enumerate() {
        if resource.is_null() || i == 5 {
            continue;
        }
        let resource: crate::object::This = resource.cast();
        let Some(copy) = crate::resource::host_copy(resource) else {
            return Err("a texture of the upscaling has no host copy (a buffer?)");
        };
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        if crate::host::legal_state(&copy.texture, wanted) != wanted {
            return Err(if i == OUTPUT {
                "the output cannot be written by a shader (no unordered access)"
            } else {
                "an input cannot be read by a shader"
            });
        }
    }
    Ok(())
}

/// How many sets of frame generation's inputs are taken in turn. A set is
/// written again only [`INPUT_SLOTS`] upscalings later: by then the present
/// that tagged it has run, also on the present queue, which the direct
/// queue never waits for on the card (the direct queue waits on the CPU for
/// the present queue's copy two presents back before it writes a frame
/// image, `crate::host`'s `PresentQueue::frame`).
const INPUT_SLOTS: usize = 4;

/// A texture of ours that holds a copy of a title texture for the present:
/// made like it, left in the copy destination state for good.
struct Held {
    texture: ID3D12Resource,
    /// The description it was made from (re-made when that changes).
    like: D3D12_RESOURCE_DESC,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Held {}

/// Depth and motion vectors for frame generation, by slot.
static INPUTS: Mutex<[[Option<Held>; 2]; INPUT_SLOTS]> = Mutex::new([const { [None, None] }; INPUT_SLOTS]);
/// The present's planes (the scene, the interface), by slot.
static PLANES: Mutex<[[Option<Held>; 2]; INPUT_SLOTS]> = Mutex::new([const { [None, None] }; INPUT_SLOTS]);

/// The resources the copy destination is a host copy of keep its state.
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

/// `slot`'s texture made like `like` (same size, format and levels; only
/// the depth-stencil flag kept, so a shader can read it), in the copy
/// destination state.
fn copy_like(slot: &mut Option<Held>, like: &ID3D12Resource) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let source = unsafe { like.GetDesc() };
    if let Some(c) = slot.as_ref()
        && c.like == source
    {
        return Some(c.texture.clone());
    }
    *slot = None;
    let device = crate::host::host()?.device.clone();
    let mut desc = source;
    desc.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    desc.Alignment = 0;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    let made = unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture)
    };
    match (made, texture) {
        (Ok(()), Some(texture)) => {
            tracing::info!(
                width = desc.Width,
                height = desc.Height,
                format = desc.Format.0,
                "DLSS Frame Generation: a texture of ours for a copy of what the present tags"
            );
            *slot = Some(Held { texture: texture.clone(), like: source });
            Some(texture)
        }
        (made, _) => {
            once!(warn, error = ?made.err(), "DLSS Frame Generation: no texture for a copy of what the present tags");
            None
        }
    }
}

/// Frame generation: the upscaling's depth and motion vectors copied, here
/// in the title's list, into slot `id % INPUT_SLOTS` of ours; the present
/// after this list's submission tags them ([`submitted`]).
fn note(host: &crate::host::HostList, up: &Upscale, id: u64) {
    let slot = (id % INPUT_SLOTS as u64) as usize;
    let mut copies: [Option<ID3D12Resource>; 2] = [None, None];
    let mut inputs = lock(&INPUTS);
    for (k, i) in [DEPTH, MOTION].into_iter().enumerate() {
        let (resource, state) = up.resources[i];
        let resource: crate::object::This = resource.cast();
        if crate::external::prepare_input(host, resource).is_none() {
            return;
        }
        let Some((texture, _)) = crate::external::host_texture(host, resource, COPY_SOURCE) else {
            return;
        };
        let Some(copy) = copy_like(&mut inputs[slot][k], &texture) else { return };
        // SAFETY: an open list; the title's texture is a copy source now, ours
        // a copy destination (always), of the same description.
        unsafe { host.list.CopyResource(&copy, &texture) };
        crate::list::ensure_state(host, resource, plan::input_state(state));
        copies[k] = Some(copy);
    }
    drop(inputs);
    let [Some(depth), Some(motion)] = copies else { return };
    let mut pending = lock(&PENDING);
    pending.retain(|n| id.saturating_sub(n.id) < 16);
    pending.push(Noted { id, depth, motion, camera: up.camera });
    drop(pending);
    host.mark_upscale(id);
}

/// The inputs of an upscaling for frame generation: our copies of its depth
/// and motion vectors, and its camera.
pub(crate) struct Noted {
    id: u64,
    depth: ID3D12Resource,
    motion: ID3D12Resource,
    camera: plan::Camera,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Noted {}

static PENDING: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
/// The latest upscaling submitted, and the one the last present tagged.
static SUBMITTED: Mutex<Option<Noted>> = Mutex::new(None);
static PRESENTED_ID: AtomicU64 = AtomicU64::new(0);

/// A host list that recorded upscaling `id` is submitted (in submission
/// order, before the present that follows it).
pub(crate) fn submitted(id: u64) {
    let noted = {
        let mut pending = lock(&PENDING);
        pending.iter().position(|n| n.id == id).map(|i| pending.swap_remove(i))
    };
    if let Some(noted) = noted {
        let mut latest = lock(&SUBMITTED);
        if latest.as_ref().is_none_or(|l| l.id < noted.id) {
            *latest = Some(noted);
        }
    }
}

/// DLSS in place of the title's upscaling, recorded into `host` (where the
/// title's list is now). Whether it recorded anything.
fn evaluate(host: &crate::host::HostList, up: &Upscale, id: u64) -> bool {
    let Some(plan) = PLAN.get() else { return false };
    let camera = up.camera;
    let fail = |why: &str| {
        FAILED.fetch_add(1, Relaxed);
        tracing::warn!(id, "DLSS: the upscaling was not recorded: {why} (the title's path upscales instead)");
        false
    };
    // The inputs as a compute shader's would be (aliased views, uploads of
    // title-written textures, depth twins), then in the states DLSS is told.
    let used = |i: usize| {
        !up.resources[i].0.is_null()
            && (i != REACTIVE || plan.asked.reactive)
            && (i != EXPOSURE || camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
    };
    let mut textures: Textures = Default::default();
    for i in [COLOUR, DEPTH, MOTION, EXPOSURE, REACTIVE, OUTPUT] {
        if !used(i) {
            continue;
        }
        let (resource, state) = up.resources[i];
        let resource: crate::object::This = resource.cast();
        if i != OUTPUT && crate::external::prepare_input(host, resource).is_none() {
            return fail("an input could not be prepared");
        }
        let wanted = if i == OUTPUT { plan::output_state(state) } else { plan::input_state(state) };
        let Some((texture, legal)) = crate::external::host_texture(host, resource, wanted) else {
            return fail("a texture has no host copy");
        };
        if legal != wanted {
            return fail("a texture cannot be in the state DLSS needs");
        }
        textures[i] = Some((texture, legal));
    }
    let recorded = match record(host.list.as_raw(), &textures, &camera, up.pre_exposure, id) {
        Ok(recorded) => recorded,
        Err(why) => return fail(&why),
    };
    crate::external::output_written(host, up.resources[OUTPUT].0.cast());
    EVALUATED.fetch_add(1, Relaxed);
    let all = EVALUATED_ALL.fetch_add(1, Relaxed) + 1;
    if recorded.over_budget {
        OVER_BUDGET.fetch_add(1, Relaxed);
        if OVER_BUDGET_ALL.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(id, "DLSS: Streamline recorded an upscaling with the card's memory past its budget (warning: out of VRAM, 39); DLSS goes on");
        }
    }
    if all == 1 || recorded.changed {
        tracing::info!(
            render = ?camera.render,
            output = ?camera.output,
            mode = plan::sl_mode_name(recorded.mode),
            asked = plan.asked.mode.name(),
            preset = plan::preset_name(plan::resolve(plan.asked.preset, recorded.mode)),
            optimal = ?recorded.optimal,
            hdr = camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted = camera.depth_inverted(),
            auto_exposure = textures[EXPOSURE].is_none(),
            reactive = textures[REACTIVE].is_some(),
            display_motion_vectors = camera.display_motion_vectors(),
            jitter = ?recorded.jitter,
            mvec_scale = ?recorded.mvec_scale,
            near = camera.near,
            far = camera.far,
            fov = camera.fov_y,
            formats = ?formats(&textures),
            evaluations = all,
            "DLSS: upscaling recorded in place of the title's FidelityFX"
        );
    }
    true
}

/// Colour, depth, motion vectors, exposure, reactive mask, (transparency),
/// output: the host textures DLSS is given and the states they are in.
type Textures = [Option<(ID3D12Resource, u32)>; 7];

fn formats(textures: &Textures) -> Vec<i32> {
    textures
        .iter()
        .flatten()
        .map(|(t, _)| {
            // SAFETY: a live texture.
            unsafe { t.GetDesc() }.Format.0
        })
        .collect()
}

/// What [`record`] recorded.
struct Recorded {
    mode: u32,
    optimal: Option<[u32; 2]>,
    /// Another mode or size than the last time.
    changed: bool,
    jitter: [f32; 2],
    mvec_scale: [f32; 2],
    /// Recorded with the card's memory past its budget ([`evaluated`]).
    over_budget: bool,
}

/// Streamline's "warning: out of VRAM" (`sl::Result::eWarnOutOfVRAM`).
const OUT_OF_VRAM: i32 = 39;

/// Whether an evaluation that `slEvaluateFeature` returned `code` for is in
/// the list: `Some(false)` for ok, `Some(true)` for [`OUT_OF_VRAM`] (a
/// warning: the evaluation is recorded), `None` for an error.
fn evaluated(code: i32) -> Option<bool> {
    match code {
        0 => Some(false),
        OUT_OF_VRAM => Some(true),
        _ => None,
    }
}

/// Whether `slDLSSGGetState` filled the state it returned `code` for.
fn state_read(code: i32) -> bool {
    matches!(code, 0 | OUT_OF_VRAM)
}

/// The DLSS evaluation of `textures` recorded into the open command list
/// `list`: the mode whose render size holds the title's, the options, the
/// frame's constants (frame `id` of the upscaling's viewport), the textures
/// as local tags. The textures are left in the states given.
fn record(list: *mut c_void, textures: &Textures, camera: &plan::Camera, pre_exposure: f32, id: u64) -> Result<Recorded, String> {
    let (Some(plan), Some(sl), Some(functions)) = (PLAN.get(), SL.get(), FUNCTIONS.get()) else {
        return Err("Streamline is not ready".into());
    };
    let (Some(optimal_of), Some(set_options)) = (functions.dlss_optimal, functions.dlss_set_options) else {
        return Err("no DLSS functions".into());
    };
    let mut calls = calls();
    let output = camera.output;
    let answered = |calls: &mut Calls, mode: u32| -> Option<[[u32; 2]; 3]> {
        if let Some(&(_, _, sizes)) = calls.optimal.iter().find(|(o, m, _)| *o == output && *m == mode) {
            return sizes;
        }
        let options = abi::DlssOptions::new(mode, output, plan::resolve(plan.asked.preset, mode));
        let mut settings = abi::DlssOptimalSettings::default();
        // SAFETY: filled options and a structure to fill.
        let code = unsafe { optimal_of(&options, &mut settings) };
        tracing::info!(
            mode = plan::sl_mode_name(mode),
            ?output,
            code,
            result = abi::result_name(code),
            width = settings.optimal_render_width,
            height = settings.optimal_render_height,
            min = ?[settings.render_width_min, settings.render_height_min],
            max = ?[settings.render_width_max, settings.render_height_max],
            "DLSS: slDLSSGetOptimalSettings"
        );
        let sizes = (code == 0 && settings.optimal_render_width > 0).then_some([
            [settings.optimal_render_width, settings.optimal_render_height],
            [settings.render_width_min, settings.render_height_min],
            [settings.render_width_max, settings.render_height_max],
        ]);
        calls.optimal.push((output, mode, sizes));
        sizes
    };
    // A driver-side DLSS override answers every mode with its own optimal
    // size; DLSS takes any render between the mode's minimum and maximum,
    // so where the optimal size is smaller than the scene but the range
    // holds it, the mode is offered at its maximum (victory-nvidia
    // 3f4c5bc8). `VICTORY_DLSS_RANGE=0`: not.
    let range = std::env::var_os("VICTORY_DLSS_RANGE").is_none_or(|v| v != "0");
    let render = camera.render;
    let optimal = |calls: &mut Calls, mode: u32| -> Option<[u32; 2]> {
        let [opt, min, max] = answered(calls, mode)?;
        let smaller = opt[0] < render[0] || opt[1] < render[1];
        let held = min[0] <= render[0] && min[1] <= render[1] && max[0] >= render[0] && max[1] >= render[1];
        if range && smaller && held {
            once!(info, ?render, optimal = ?opt, ?max, "DLSS: the scene is larger than the optimal size (a driver override?); offered at the mode's maximum");
            return Some(max);
        }
        Some(opt)
    };
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES.iter().map(|&m| (m, optimal(&mut calls, m))).collect();
    let optimal_of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    let Some(mode) = plan::pick_mode(camera.render, output, optimal_of_mode) else {
        if let Some(fixed) = plan::one_size_for_all(&sizes) {
            once!(
                warn,
                "DLSS answers {fixed:?} for every mode, so the {:?} scene fits none and nothing is upscaled by DLSS: a driver-side DLSS override does this",
                camera.render
            );
        }
        return Err(format!("no DLSS mode takes a {:?} render for a {output:?} output", camera.render));
    };
    let mut options = abi::DlssOptions::new(mode, output, plan::resolve(plan.asked.preset, mode));
    options.pre_exposure = if pre_exposure > 0.0 { pre_exposure } else { 1.0 };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.use_auto_exposure = abi::boolean(textures[EXPOSURE].is_none());
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    // SAFETY: filled options for our viewport.
    let code = unsafe { set_options(&viewport, &options) };
    if code != 0 {
        return Err(format!("slDLSSSetOptions: {} ({code})", abi::result_name(code)));
    }
    let changed = calls.last != Some((mode, camera.render, output));
    calls.last = Some((mode, camera.render, output));
    let token = frame_token(sl, id as u32).ok_or("no frame token")?;
    let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
    // SAFETY: constants for this frame and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != 0 {
        return Err(format!("slSetConstants: {} ({code})", abi::result_name(code)));
    }
    let kinds = [
        (COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, camera.render),
        (DEPTH, abi::BUFFER_DEPTH, camera.render),
        (MOTION, abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        (EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        (REACTIVE, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, camera.render),
        (OUTPUT, abi::BUFFER_SCALING_OUTPUT_COLOR, output),
    ];
    let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = kinds
        .iter()
        .filter_map(|&(i, kind, size)| textures[i].as_ref().map(|(t, state)| (abi::Resource::texture(t.as_raw(), *state), kind, size)))
        .collect();
    let mut tags: Vec<abi::ResourceTag> = resources
        .iter_mut()
        .map(|(r, kind, size)| abi::ResourceTag::new(r, *kind, abi::VALID_UNTIL_EVALUATE, abi::Extent::sized(*size)))
        .collect();
    let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&viewport.base)];
    inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));
    // SAFETY: an open command list; inputs that live through the call.
    let code = unsafe { (sl.evaluate_feature)(abi::FEATURE_DLSS, token, inputs.as_ptr(), inputs.len() as u32, list) };
    let Some(over_budget) = evaluated(code) else {
        return Err(format!("slEvaluateFeature: {} ({code})", abi::result_name(code)));
    };
    Ok(Recorded {
        mode,
        optimal: optimal_of_mode(mode),
        changed,
        jitter: constants.jitter_offset,
        mvec_scale: constants.mvec_scale,
        over_budget,
    })
}

/// The title's FidelityFX upscaler is destroyed: what DLSS made for it goes
/// once submitted work has run.
pub fn upscaler_destroyed() {
    let (Some(sl), true) = (SL.get(), DLSS_READY.load(Acquire)) else { return };
    crate::external::finish_submitted();
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let mut calls = calls();
    // SAFETY: our viewport; nothing that names it is in flight.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    tracing::info!(code, result = abi::result_name(code), "DLSS: the title's upscaler was destroyed; DLSS let go of its resources");
}

/// Whether frame generation runs on our presents now: its features are
/// ready and our swap chain is Streamline's proxy. Asked by the present
/// before it records its list (`crate::host`).
pub(crate) fn presenting() -> bool {
    FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire)
}

/// The latest upscaling submitted since the last present that took one,
/// if any; taken by the present before its own list is sent, so that the
/// upscaling's copies are ahead of the present on the card.
pub(crate) fn take_fresh() -> Option<Noted> {
    let latest = lock(&SUBMITTED);
    let n = latest.as_ref().filter(|n| n.id > PRESENTED_ID.load(Relaxed))?;
    PRESENTED_ID.store(n.id, Relaxed);
    Some(Noted { id: n.id, depth: n.depth.clone(), motion: n.motion.clone(), camera: n.camera })
}

/// Whether the present tags its planes ([`Asked::interface`]).
pub(crate) fn tags_planes() -> bool {
    PLAN.get().is_some_and(|p| p.asked.interface)
}

/// For present `frame`: our texture like `like` (`kind` 0, the scene plane;
/// 1, the interface plane) that its list copies the plane into, in the
/// copy destination state.
pub(crate) fn plane_copy(kind: usize, frame: u64, like: &ID3D12Resource) -> Option<ID3D12Resource> {
    let slot = (frame % INPUT_SLOTS as u64) as usize;
    copy_like(&mut lock(&PLANES)[slot][kind], like)
}

/// What [`present_begins`] began, for [`present_ends`].
pub(crate) struct Presenting {
    token: *mut abi::FrameToken,
    frame: u32,
}

/// Before our swap chain's Present of title frame `frame`: the frame's
/// latency markers, constants and tags, and whether frame generation runs on
/// it (it does when an upscaling was submitted since the last present:
/// `fresh`). `planes`: our copies of the scene plane and the interface plane
/// (in the copy destination state) when the present has two; `size`, the
/// back buffer's.
pub(crate) fn present_begins(
    frame: u64,
    fresh: Option<Noted>,
    planes: Option<(ID3D12Resource, ID3D12Resource)>,
    size: [u32; 2],
) -> Option<Presenting> {
    if !presenting() {
        return None;
    }
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return None };
    let (Some(set_options), Some(marker)) = (functions.dlssg_set_options, functions.pcl_set_marker) else {
        return None;
    };
    let frame = frame as u32;
    let token = frame_token(sl, frame)?;
    // SAFETY: a marker for a token of ours.
    let mark = |m: u32| unsafe {
        marker(m, token);
    };
    let mut calls = calls();
    if calls.simulating != Some(frame) {
        mark(abi::SIMULATION_START);
    }
    calls.simulating = None;
    mark(abi::SIMULATION_END);
    mark(abi::RENDER_SUBMIT_START);
    mark(abi::RENDER_SUBMIT_END);
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = if let Some(noted) = fresh {
        let plan = PLAN.get()?;
        // (Frame generation reads the camera's planes and matrices: the
        // nearer plane is the near one, whichever way the title names them.)
        let camera = noted.camera.planes_in_order();
        let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
        // SAFETY: constants for this frame and viewport.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(warn, "frame generation: slSetConstants: {} ({code})", abi::result_name(code));
        }
        // Our copies, in the copy destination state for good.
        let mut resources = vec![
            (abi::Resource::texture(noted.depth.as_raw(), COPY_DEST), abi::BUFFER_DEPTH, camera.render),
            (abi::Resource::texture(noted.motion.as_raw(), COPY_DEST), abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        ];
        // Two planes: the scene is the colour without the interface, the
        // interface plane its colour and alpha (premultiplied, as
        // `crate::over` blends it).
        if let Some((scene, interface)) = &planes {
            resources.push((abi::Resource::texture(scene.as_raw(), COPY_DEST), abi::BUFFER_HUDLESS_COLOR, size));
            resources.push((abi::Resource::texture(interface.as_raw(), COPY_DEST), abi::BUFFER_UI_COLOR_AND_ALPHA, size));
        }
        let tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| abi::ResourceTag::new(r, *kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(*size)))
            .collect();
        // SAFETY: tags of live textures in the states they are in at the
        // present (copies the card made ahead of it, never moved).
        let code = unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
        if code != 0 {
            once!(warn, "frame generation: slSetTagForFrame: {} ({code})", abi::result_name(code));
        }
        once!(
            info,
            id = noted.id,
            render = ?camera.render,
            output = ?camera.output,
            back_buffer = ?size,
            interface_plane = planes.is_some(),
            near = constants.camera_near,
            far = constants.camera_far,
            fov = constants.camera_fov,
            depth_inverted = camera.depth_inverted(),
            jitter = ?constants.jitter_offset,
            mvec_scale = ?constants.mvec_scale,
            "DLSS Frame Generation: first frame with depth and motion vectors tagged"
        );
        code == 0
    } else {
        if calls.framegen_on {
            // No upscaling this frame (a menu, a load): what was tagged may
            // no longer hold what it did. (A zero extent makes Streamline
            // warn; the back buffer's size says the same quietly.)
            let tags = [abi::BUFFER_DEPTH, abi::BUFFER_MOTION_VECTORS, abi::BUFFER_HUDLESS_COLOR, abi::BUFFER_UI_COLOR_AND_ALPHA]
                .map(|kind| abi::ResourceTag::new(std::ptr::null_mut(), kind, abi::VALID_UNTIL_PRESENT, abi::Extent::sized(size)));
            // SAFETY: null tags.
            unsafe { (sl.set_tag_for_frame)(token, &viewport, tags.as_ptr(), tags.len() as u32, std::ptr::null_mut()) };
        }
        false
    };
    let wanted = framegen_wanted();
    if (wanted != 0) != calls.reflex_on {
        set_reflex(functions, wanted != 0);
        calls.reflex_on = wanted != 0;
    }
    let on = on && wanted != 0;
    let times = if on { wanted } else { 0 };
    if on != calls.framegen_on || times != calls.framegen_times {
        let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        options.num_back_buffers = crate::host::swap_buffers();
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.color_width = size[0];
        options.color_height = size[1];
        // `numFramesToGenerate` is checked against the card's most also when
        // off (victory-nvidia 335d4af4): 1 then; asked - 1, no more than
        // the card generates, when on.
        let generated = if on {
            let asked = wanted.max(2) - 1;
            let most = if asked > 1 {
                functions.dlssg_get_state.map_or(1, |get_state| {
                    let mut state = abi::DlssgState::default();
                    options.num_frames_to_generate = asked;
                    // SAFETY: a structure to fill, with the options the switch sets.
                    let code = unsafe { get_state(&viewport, &mut state, &options) };
                    if state_read(code) { state.num_frames_to_generate_max.max(1) } else { 1 }
                })
            } else {
                1
            };
            if asked > most {
                tracing::warn!(asked = asked + 1, given = most + 1, "DLSS Frame Generation: more frames asked than this card generates");
            }
            asked.min(most)
        } else {
            1
        };
        options.num_frames_to_generate = generated;
        options.on_error_callback = Some(present_error);
        // SAFETY: filled options for viewport 0, on the presenting thread.
        let code = unsafe { set_options(&viewport, &options) };
        tracing::info!(frame, on, times = if on { generated + 1 } else { 0 }, code, result = abi::result_name(code), "DLSS Frame Generation switched");
        if on && code == OUT_OF_VRAM {
            tracing::warn!(times = generated + 1, "DLSS Frame Generation is on with the card's memory past its budget: frames may come unevenly");
        }
        if code == abi::RESULT_OK || code == OUT_OF_VRAM {
            calls.framegen_on = on;
            calls.framegen_times = times;
        }
    }
    if calls.framegen_on {
        FG_ON.fetch_add(1, Relaxed);
        // What it takes of the card's memory: before its first present and
        // some seconds of presents later.
        let presents = FG_ON_ALL.fetch_add(1, Relaxed) + 1;
        if (presents == 1 || presents == 240)
            && let Some(host) = crate::host::host()
        {
            host.log_video_memory(if presents == 1 {
                "right before the first present with frame generation on"
            } else {
                "240 presents with frame generation on later"
            });
        }
    } else {
        FG_OFF.fetch_add(1, Relaxed);
    }
    drop(calls);
    mark(abi::PRESENT_START);
    Some(Presenting { token, frame })
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: the error for the call.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(warn, hresult = format_args!("{:#x}", code as u32), "DLSS Frame Generation: a present failed");
}

/// Frames shown for each one rendered with frame generation on, as asked at
/// the start: `VICTORY_FRAMEGEN_X=2..6` (2 unless set); 0: ready but off.
pub(crate) fn framegen_times() -> u32 {
    static TIMES: OnceLock<u32> = OnceLock::new();
    *TIMES.get_or_init(|| {
        std::env::var("VICTORY_FRAMEGEN_X").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(2, |n| if n == 0 { 0 } else { n.clamp(2, 6) })
    })
}

/// What is asked of frame generation now: 0 off, 2..6; `u32::MAX`: not asked
/// since the start ([`framegen_times`]).
static FG_WANTED: AtomicU32 = AtomicU32::new(u32::MAX);

fn framegen_wanted() -> u32 {
    match FG_WANTED.load(Relaxed) {
        u32::MAX => framegen_times(),
        n => n,
    }
}

/// After our swap chain's Present: the frame's last marker, the next
/// frame's first, and what frame generation reports.
pub(crate) fn present_ends(presenting: Option<Presenting>) {
    let Some(Presenting { token, frame }) = presenting else { return };
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else { return };
    let (Some(marker), Some(get_state)) = (functions.pcl_set_marker, functions.dlssg_get_state) else { return };
    // SAFETY: a marker for this frame's token.
    unsafe { marker(abi::PRESENT_END, token) };
    let mut calls = calls();
    if let Some(next) = frame_token(sl, frame.wrapping_add(1)) {
        // SAFETY: as above, for the next frame.
        unsafe { marker(abi::SIMULATION_START, next) };
        calls.simulating = Some(frame.wrapping_add(1));
    }
    if !calls.framegen_on {
        return;
    }
    let mut state = abi::DlssgState::default();
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    // SAFETY: a structure to fill, no options (no estimate asked).
    let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
    static ASKED: AtomicU32 = AtomicU32::new(0);
    let n = ASKED.fetch_add(1, Relaxed);
    if n < 4 || n.is_multiple_of(600) {
        tracing::info!(
            n,
            code,
            status = format_args!("{:#x}", state.status),
            presented = state.num_frames_actually_presented,
            generate_max = state.num_frames_to_generate_max,
            min_size = state.min_width_or_height,
            "DLSS Frame Generation: slDLSSGGetState after the present"
        );
    }
    if !state_read(code) {
        return;
    }
    FG_SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
    let before = FG_STATUS.swap(state.status, Relaxed);
    if state.status != before {
        tracing::warn!(
            status = format_args!("{:#x}", state.status),
            "DLSS Frame Generation status changed (0 ok, 1 output too small, 2 Reflex not seen, 4 HDR format, 8 constants invalid, 16 back buffer index not asked)"
        );
    }
    // One frame a present for long with more asked (victory-nvidia: after
    // Streamline's "Couldn't lock the mutex on sync present" it stayed so):
    // off now, on again at the next present with an upscaling.
    let shown = state.num_frames_actually_presented;
    let stuck = if shown >= 2 || calls.framegen_times < 2 { 0 } else { FG_STUCK.fetch_add(1, Relaxed) + 1 };
    if stuck == 0 {
        FG_STUCK.store(0, Relaxed);
    } else if stuck >= REARM_AFTER && FG_REARMS.load(Relaxed) < REARM_TRIES {
        FG_STUCK.store(0, Relaxed);
        let rearms = FG_REARMS.fetch_add(1, Relaxed) + 1;
        if let Some(set_options) = functions.dlssg_set_options {
            let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
            // SAFETY: filled options for viewport 0, on the presenting thread.
            let code = unsafe { set_options(&viewport, &options) };
            calls.framegen_on = false;
            calls.framegen_times = 0;
            tracing::warn!(frame, rearms, code, "DLSS Frame Generation showed one frame a present for long with more asked: switched off to be asked on again");
        }
    }
    if shown >= 2 {
        FG_REARMS.store(0, Relaxed);
    }
}

static FG_STUCK: AtomicU32 = AtomicU32::new(0);
static FG_REARMS: AtomicU32 = AtomicU32::new(0);
/// Presents in a row with one frame shown before frame generation is
/// switched off and on again, and switches in a row before it is left so.
const REARM_AFTER: u32 = 90;
const REARM_TRIES: u32 = 3;

/// Our swap chain's buffers are about to be made again: frame generation is
/// off until the next present with an upscaling.
pub(crate) fn resizing() {
    if !presenting() {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else { return };
    let mut calls = calls();
    if calls.framegen_on {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: filled options.
        unsafe { set_options(&viewport, &options) };
        calls.framegen_on = false;
        calls.framegen_times = 0;
    }
}

/// The frame-rate line's part (`crate::host`'s meter, every few seconds):
/// upscalings by DLSS a frame, and frame generation's presents.
pub(crate) fn line(frames: f64) {
    let Some(plan) = PLAN.get() else { return };
    let frames = frames.max(1.0);
    let [done, failed, forwarded, on, off, shown, over_budget] =
        [&EVALUATED, &FAILED, &FORWARDED, &FG_ON, &FG_OFF, &FG_SHOWN, &OVER_BUDGET].map(|c| c.swap(0, Relaxed));
    if plan.dlss || forwarded > 0 {
        tracing::info!(
            "DLSS per frame: {:.2} upscalings by DLSS, {:.2} failed, {:.2} left to the title's path ({} by DLSS so far{})",
            done as f64 / frames,
            failed as f64 / frames,
            forwarded as f64 / frames,
            EVALUATED_ALL.load(Relaxed),
            if over_budget > 0 { format!(", {over_budget} past the card's budget") } else { String::new() }
        );
    }
    if plan.framegen {
        tracing::info!(
            "DLSS Frame Generation: {on} presents with it on, {off} off, {shown} frames shown by it (status {:#x}){}",
            FG_STATUS.load(Relaxed),
            if presenting() { "" } else { "; not running (see above)" }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlss_is_given_up_only_when_nearly_every_evaluation_failed() {
        assert!(!dlss_failing(89, 89));
        assert!(dlss_failing(90, 100));
        assert!(!dlss_failing(90, 101));
        assert!(!dlss_failing(5, 5));
    }

    #[test]
    fn out_of_vram_is_a_recorded_evaluation() {
        assert_eq!(evaluated(0), Some(false));
        assert_eq!(evaluated(OUT_OF_VRAM), Some(true));
        assert_eq!(evaluated(1), None);
        assert!(state_read(OUT_OF_VRAM));
        assert!(!state_read(3));
    }

    #[test]
    fn nothing_is_planned_without_the_switches() {
        // No library is loaded in a test: the present and swap chain are as before.
        assert!(!serving());
        assert!(!framegen_planned());
        assert_eq!(buffers(2), 2);
        assert!(!presenting());
        assert!(take_fresh().is_none());
    }
}
