//! Overrides of shared Windows APIs whose console meaning differs.
//!
//! Only the differences live here; everything else passes through to the
//! host (see `HostPolicy`).
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::{HleModule, HostPolicy, hle_export, registry, runtime};

/// `GetModuleHandleW(NULL)` must return the title's image, not our exe;
/// title images and our console modules are found by name.
pub extern "system" fn GetModuleHandleW(name: *const u16) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    find_module(&wide(name), false).unwrap_or_else(|| host::get_module_handle_w(name))
}

/// See [`GetModuleHandleW`].
pub extern "system" fn GetModuleHandleA(name: *const u8) -> *mut c_void {
    if name.is_null() {
        return runtime::main_image().unwrap_or(0) as *mut c_void;
    }
    find_module(&narrow(name), false).unwrap_or_else(|| host::get_module_handle_a(name))
}

/// A NUL-terminated string from the title.
fn narrow(text: *const u8) -> String {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe { CStr::from_ptr(text.cast()) }
        .to_string_lossy()
        .into_owned()
}

/// See [`narrow`].
fn wide(text: *const u16) -> String {
    // SAFETY: the title passes a NUL-terminated string.
    unsafe {
        let len = (0..).take_while(|&i| *text.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(text, len))
    }
}

/// A title image's path is its original file, not our cache copy;
/// `NULL` means the title's exe.
pub extern "system" fn GetModuleFileNameW(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_w(module, out, size);
    };
    let wide: Vec<u16> = path.encode_utf16().collect();
    // SAFETY: the title passes a buffer of `size` characters.
    copy_truncated(&wide, unsafe {
        std::slice::from_raw_parts_mut(out, size as usize)
    })
}

/// See [`GetModuleFileNameW`].
pub extern "system" fn GetModuleFileNameA(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
    let Some(path) = title_path(module) else {
        return host::get_module_file_name_a(module, out, size);
    };
    // SAFETY: the title passes a buffer of `size` bytes.
    copy_truncated(path.as_bytes(), unsafe {
        std::slice::from_raw_parts_mut(out, size as usize)
    })
}

fn title_path(module: *mut c_void) -> Option<String> {
    let base = if module.is_null() {
        runtime::main_image()?
    } else {
        module as usize
    };
    Some(runtime::image_path(base)?.to_string_lossy().into_owned())
}

/// `GetModuleFileName`'s contract: copy with a NUL; if it does not fit,
/// truncate to the buffer, report `ERROR_INSUFFICIENT_BUFFER` and return
/// the buffer size.
fn copy_truncated<T: Copy + Default>(text: &[T], out: &mut [T]) -> u32 {
    let Some(room) = out.len().checked_sub(1) else {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    };
    let n = text.len().min(room);
    out[..n].copy_from_slice(&text[..n]);
    out[n] = T::default();
    if n < text.len() {
        host::set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return out.len() as u32;
    }
    n as u32
}

const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

/// Console-only DLLs we implement load as a pseudo handle (titles load
/// `xgameruntime.dll` this way), the title's DLLs as the images we map
/// (on first use if nothing imports them); anything else loads on the host.
pub extern "system" fn LoadLibraryExA(
    name: *const u8,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = find_module(&narrow(name), runs_code(flags))
    {
        return handle;
    }
    host::load_library_ex_a(name, file, flags)
}

/// See [`LoadLibraryExA`].
pub extern "system" fn LoadLibraryExW(
    name: *const u16,
    file: *mut c_void,
    flags: u32,
) -> *mut c_void {
    if !name.is_null()
        && let Some(handle) = find_module(&wide(name), runs_code(flags))
    {
        return handle;
    }
    host::load_library_ex_w(name, file, flags)
}

/// False for loads as data or resources (`DONT_RESOLVE_DLL_REFERENCES`,
/// `LOAD_LIBRARY_AS_DATAFILE(_EXCLUSIVE)`, `AS_IMAGE_RESOURCE`): those run
/// no code, so a title DLL we have not mapped can go to the host.
fn runs_code(flags: u32) -> bool {
    flags & (0x1 | 0x2 | 0x20 | 0x40) == 0
}

pub extern "system" fn LoadLibraryA(name: *const u8) -> *mut c_void {
    LoadLibraryExA(name, std::ptr::null_mut(), 0)
}

pub extern "system" fn LoadLibraryW(name: *const u16) -> *mut c_void {
    LoadLibraryExW(name, std::ptr::null_mut(), 0)
}

/// Looks up our implementations behind a pseudo handle; real modules go to
/// the host.
pub extern "system" fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void {
    // `NULL` is the process's exe, which for the title is its own image.
    let module = if module.is_null() {
        runtime::main_image().unwrap_or(0) as *mut c_void
    } else {
        module
    };
    let Some(m) = registry().iter().find(|m| handle(m) == module) else {
        return host_override(module, name).unwrap_or_else(|| host::get_proc_address(module, name));
    };
    // Values below 0x10000 are ordinals; we export by name only.
    if (name as usize) < 0x1_0000 {
        tracing::warn!(
            module = m.name,
            ordinal = name as usize,
            "GetProcAddress by ordinal"
        );
        return std::ptr::null_mut();
    }
    // SAFETY: not an ordinal, so the title passes a NUL-terminated name.
    let name = unsafe { CStr::from_ptr(name.cast()) }.to_string_lossy();
    match m.exports.iter().find(|e| e.name == name) {
        Some(e) => e.address as *mut c_void,
        None => {
            tracing::warn!(module = m.name, %name, "GetProcAddress: not implemented");
            std::ptr::null_mut()
        }
    }
}

/// What a host module's `name` (or ordinal) is bound to at import binding
/// when we override it: a title that looks a function up by name must not
/// get past our overrides (the network guard, path rewriting).
fn host_override(module: *mut c_void, name: *const u8) -> Option<*mut c_void> {
    if module.is_null() || runtime::image_path(module as usize).is_some() {
        return None;
    }
    let symbol = if (name as usize) < 0x1_0000 {
        format!("#{}", name as usize)
    } else {
        narrow(name)
    };
    let mut path = [0u16; 260];
    let len = host::get_module_file_name_w(module, path.as_mut_ptr(), path.len() as u32) as usize;
    let path = String::from_utf16_lossy(&path[..len.min(path.len())]);
    let file = path.rsplit('\\').next()?;
    crate::registry::lookup(file, &symbol).map(|address| address as *mut c_void)
}

/// Our pseudo modules and the title's images stay loaded: `LoadLibrary`
/// took no reference on them, so the host's count must not drop.
pub extern "system" fn FreeLibrary(module: *mut c_void) -> i32 {
    if registry().iter().any(|m| handle(m) == module)
        || runtime::image_path(module as usize).is_some()
    {
        return 1;
    }
    host::free_library(module)
}

/// Title images hear of thread starts and ends from us, not from the
/// Windows loader (`victory_loader::disable_thread_calls`).
pub extern "system" fn DisableThreadLibraryCalls(module: *mut c_void) -> i32 {
    host::disable_thread_library_calls(module)
}

/// Title debug output goes to our log (no debugger needs to be attached).
pub extern "system" fn OutputDebugStringA(text: *const u8) {
    if !text.is_null() {
        let text = narrow(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// See [`OutputDebugStringA`].
pub extern "system" fn OutputDebugStringW(text: *const u16) {
    if !text.is_null() {
        let text = wide(text);
        host::note_title_output(text.trim());
        tracing::info!(target: "title", "{}", text.trim_end());
    }
}

/// Set once the first process-ending HLE entry point starts recording, so
/// nested calls from `detach_all`, `atexit`, or a title exception filter never
/// re-enter logging or crash-file writes.
static EXIT_RECORDED: AtomicBool = AtomicBool::new(false);

/// Active depth of `report_unhandled` on any thread, so a title exception
/// filter that ends the process skips recursive exit recording.
static UNHANDLED_DEPTH: AtomicUsize = AtomicUsize::new(0);

struct UnhandledGuard;

impl UnhandledGuard {
    fn enter() -> Option<Self> {
        let prev = UNHANDLED_DEPTH.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            Some(Self)
        } else {
            UNHANDLED_DEPTH.fetch_sub(1, Ordering::AcqRel);
            None
        }
    }
}

impl Drop for UnhandledGuard {
    fn drop(&mut self) {
        UNHANDLED_DEPTH.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Claims the single process-ending exit record unless `detach_all` or
/// `report_unhandled` is already tearing down the process.
fn begin_process_exit() -> bool {
    if UNHANDLED_DEPTH.load(Ordering::Acquire) != 0 || host::is_exiting() {
        return false;
    }
    !EXIT_RECORDED.swap(true, Ordering::AcqRel)
}

#[inline(never)]
fn record_process_exit(api: &str, code: Option<i64>, fatal: bool, from: &str) {
    let summary = match code {
        Some(code) => format!(
            "VIctory: title called {api}(code={code} / {:#x}) from {from}",
            code as u32
        ),
        None => format!("VIctory: title called {api}() (abort / exit code 3) from {from}"),
    };
    match (fatal, code) {
        (true, Some(code)) => tracing::error!(api, code, from, "title terminates via fatal exit"),
        (true, None) => tracing::error!(api, code = 3i32, from, "title aborts"),
        (false, Some(code)) => tracing::warn!(api, code, from, "title exits"),
        (false, None) => tracing::warn!(api, from, "title exits"),
    }
    if fatal || code != Some(0) {
        host::log_fatal_crash(&summary);
    } else {
        host::log_crash(&summary);
    }
}

/// Win32's `ExitProcess`: logs the exit code, caller backtrace and recent
/// title debug output, then ends the process on the host.
pub extern "system" fn ExitProcess(code: u32) -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("ExitProcess", Some(i64::from(code)), false, &from);
    }
    host::exit_process(code)
}

/// The CRT's `exit`, through which the title's entry point returns: logs
/// the code and the caller, appends to the crash log, then exits on the host.
pub extern "C" fn exit(code: i32) -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("exit", Some(i64::from(code)), false, &from);
    }
    host::exit(code)
}

/// The CRT's `_exit` fast exit: logged and appended to the crash log like [`exit`].
pub extern "C" fn _exit(code: i32) -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("_exit", Some(i64::from(code)), false, &from);
    }
    host::fast_exit(code)
}

/// The CRT's `_cexit` cleanup (returns without ending the process): logs the
/// caller without tripping the process-ending guard, then forwards to host.
pub extern "C" fn _cexit() {
    if UNHANDLED_DEPTH.load(Ordering::Acquire) == 0
        && !host::is_exiting()
        && !EXIT_RECORDED.load(Ordering::Acquire)
    {
        tracing::warn!(from = %host::callers(), "title calls _cexit");
    }
    host::cexit();
}

/// The CRT's `quick_exit`: logged and appended to the crash log like [`exit`].
pub extern "C" fn quick_exit(code: i32) -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("quick_exit", Some(i64::from(code)), false, &from);
    }
    host::quick_exit(code)
}

/// The CRT's `abort` (also reached from `terminate`): logged and recorded like [`exit`].
pub extern "C" fn abort() -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("abort", None, true, &from);
    }
    host::abort()
}

/// The CRT's `terminate` and the STL's invalid-argument exit: logged and
/// recorded, then the host's `abort`.
pub extern "C" fn terminate() -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("terminate", None, true, &from);
    }
    host::abort()
}

/// See [`terminate`].
pub extern "C" fn _invalid_parameter_noinfo_noreturn() -> ! {
    if begin_process_exit() {
        let from = host::callers();
        record_process_exit("_invalid_parameter_noinfo_noreturn", None, true, &from);
    }
    host::abort()
}

/// Windows CRT `SIGABRT` signal number (`<signal.h>`).
const SIGABRT: i32 = 22;

/// The title's registered `SIGABRT` handler, kept behind our crash logger so
/// CRT aborts always write `crashes.log` and flush `stderr`.
static TITLE_SIGABRT_HANDLER: AtomicUsize = AtomicUsize::new(0);

/// CRT `signal`: prevents title code from overwriting VIctory's `SIGABRT`
/// crash handler while preserving the expected previous-handler return value.
/// Non-`SIGABRT` signals forward to the host CRT.
#[inline(never)]
pub extern "C" fn signal(sig: i32, handler: usize) -> usize {
    if sig == SIGABRT {
        let prev = TITLE_SIGABRT_HANDLER.swap(handler, Ordering::AcqRel);
        tracing::info!(
            handler = format_args!("{handler:#x}"),
            from = %host::callers(),
            "title set SIGABRT handler (kept behind VIctory crash logger)"
        );
        host::reinstall_crt_abort_handlers();
        return prev;
    }
    host::signal(sig, handler)
}

/// CRT `_set_abort_behavior`: keeps interactive abort dialogs and Watson fault
/// reporting disabled so title CRT startup cannot re-enable them.
#[inline(never)]
pub extern "C" fn _set_abort_behavior(_flags: u32, _mask: u32) -> u32 {
    0
}

/// The title's unhandled-exception filter. Ours stands in front of it and
/// reports the crash first; the title still gets its own back.
static TITLE_FILTER: AtomicUsize = AtomicUsize::new(0);

pub extern "system" fn SetUnhandledExceptionFilter(filter: usize) -> usize {
    host::set_unhandled_exception_filter(report_unhandled);
    TITLE_FILTER.swap(filter, Ordering::AcqRel)
}

extern "system" fn report_unhandled(info: *const c_void) -> i32 {
    let Some(_guard) = UnhandledGuard::enter() else {
        return 0; // EXCEPTION_CONTINUE_SEARCH: avoid recursive reentry
    };
    host::report_unhandled(info);
    match TITLE_FILTER.load(Ordering::Acquire) {
        0 => 0, // EXCEPTION_CONTINUE_SEARCH
        filter => {
            type Filter = extern "system" fn(*const c_void) -> i32;
            // SAFETY: the title registered this filter.
            let filter: Filter = unsafe { std::mem::transmute(filter) };
            filter(info)
        }
    }
}

/// Title `VirtualFree`: synchronizes with GPU title-memory readers before releasing/decommitting.
pub extern "system" fn VirtualFree(address: *mut c_void, size: usize, free_type: u32) -> i32 {
    virtual_free_impl(None, address, size, free_type)
}

/// Title `VirtualFreeEx`: synchronizes with GPU title-memory readers when targeting self.
pub extern "system" fn VirtualFreeEx(
    process: *mut c_void,
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    virtual_free_impl(Some(process), address, size, free_type)
}

fn virtual_free_impl(
    process: Option<*mut c_void>,
    address: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    const MEM_DECOMMIT: u32 = 0x4000;
    const MEM_RELEASE: u32 = 0x8000;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x0000_0002;
    let is_self = process.is_none_or(host::is_current_process);
    let forward = |p| match p {
        Some(proc_handle) => host::virtual_free_ex(proc_handle, address, size, free_type),
        None => host::virtual_free(address, size, free_type),
    };
    if !is_self
        || address.is_null()
        || (free_type & (MEM_DECOMMIT | MEM_RELEASE)) == 0
        || (free_type & MEM_PRESERVE_PLACEHOLDER) != 0
    {
        return forward(process);
    }
    #[cfg(windows)]
    {
        if !victory_gpu::reading_on_this_thread() {
            let _changing = victory_gpu::title_memory_remapping();
            let span = if size != 0 {
                size
            } else {
                victory_gpu::allocation_span(address as usize)
            };
            if span != 0 {
                victory_gpu::title_memory_freeing(address as usize, span);
            }
            let ok = forward(process);
            if ok != 0 && span != 0 {
                victory_gpu::title_memory_remapped(address as usize, span);
            }
            return ok;
        }
        let span = if size != 0 {
            size
        } else {
            victory_gpu::allocation_span(address as usize)
        };
        if span != 0 {
            tracing::warn!(
                address = format_args!("{:#x}", address as usize),
                span,
                "VirtualFree called while thread holds title_memory_reading"
            );
            victory_gpu::title_memory_freeing(address as usize, span);
        }
        let ok = forward(process);
        if ok != 0 && span != 0 {
            victory_gpu::title_memory_remapped(address as usize, span);
        }
        return ok;
    }
    #[cfg(not(windows))]
    forward(process)
}

/// See [`exit`]; only self-targeted termination (`-1` or a handle to our PID)
/// is logged and recorded in the crash log.
pub extern "system" fn TerminateProcess(process: *mut c_void, code: u32) -> i32 {
    if host::is_current_process(process) && begin_process_exit() {
        let from = host::callers();
        record_process_exit("TerminateProcess", Some(i64::from(code)), false, &from);
    }
    host::terminate_process(process, code)
}

/// The pseudo handle of one of our modules: its address, never a real image.
fn handle(m: &HleModule) -> *mut c_void {
    m as *const HleModule as *mut c_void
}

/// The title's images and our console modules by name; `None` leaves the
/// name to the host, which only DLLs `HostPolicy` passes through get (as at
/// import binding); others fail. With `load`, a title DLL not mapped yet is
/// mapped now.
fn find_module(path: &str, load: bool) -> Option<*mut c_void> {
    let file = path.rsplit(['\\', '/']).next().unwrap_or(path);
    // As the Windows loader does, a name without extension means a DLL.
    let file = if file.contains('.') {
        file.to_owned()
    } else {
        format!("{file}.dll")
    };
    // Loads go through the title DLL loader first: it waits for a DLL that
    // another thread is still initialising, as the Windows loader lock does.
    if load {
        match runtime::load_title_dll(&file) {
            Ok(Some(base)) => return Some(base as *mut c_void),
            Ok(None) => {}
            // Not the host: it would load the unpatched DLL from the title's folder.
            Err(error) => {
                tracing::error!(dll = file, %error, "mapping a title DLL failed");
                host::set_last_error(ERROR_MOD_NOT_FOUND);
                return Some(std::ptr::null_mut());
            }
        }
    }
    if let Some(base) = runtime::image_named(&file) {
        return Some(base as *mut c_void);
    }
    // DLLs the host has too are real host modules, whatever `--strict` says.
    let host_dll = HostPolicy::default().allows(&file);
    if !host_dll && let Some(m) = registry().iter().find(|m| m.serves(&file)) {
        if load {
            tracing::info!(dll = file, "loaded as a pseudo module");
        }
        return Some(handle(m));
    }
    if host_dll {
        return None;
    }
    // Any other host DLL (wininet, urlmon, ...) is beyond what we guard, and
    // the console does not have it.
    refuse(&file);
    host::set_last_error(ERROR_MOD_NOT_FOUND);
    Some(std::ptr::null_mut())
}

/// Logs a DLL name the title is refused, once.
fn refuse(file: &str) {
    static REFUSED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let file = file.to_ascii_lowercase();
    let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if !refused.contains(&file) {
        tracing::warn!(dll = file, "a host DLL outside the host policy: refused");
        refused.push(file);
    }
}

const ERROR_MOD_NOT_FOUND: u32 = 126;

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "kernel",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-libraryloader-*",
            "api-ms-win-core-processthreads-*",
            "api-ms-win-core-debug-*",
            "api-ms-win-core-errorhandling-*",
            "api-ms-win-core-memory-*",
            "api-ms-win-crt-runtime-*",
            "ucrtbase.dll",
        ],
        exports: vec![
            hle_export!(GetModuleHandleW),
            hle_export!(GetModuleHandleA),
            hle_export!(GetModuleFileNameW),
            hle_export!(GetModuleFileNameA),
            hle_export!(LoadLibraryExA),
            hle_export!(LoadLibraryExW),
            hle_export!(LoadLibraryA),
            hle_export!(LoadLibraryW),
            hle_export!(GetProcAddress),
            hle_export!(FreeLibrary),
            hle_export!(DisableThreadLibraryCalls),
            hle_export!(VirtualFree),
            hle_export!(VirtualFreeEx),
            hle_export!(OutputDebugStringA),
            hle_export!(OutputDebugStringW),
            hle_export!(ExitProcess),
            hle_export!(exit),
            hle_export!(_exit),
            hle_export!(_cexit),
            hle_export!(quick_exit),
            hle_export!(abort),
            hle_export!(terminate),
            hle_export!(_invalid_parameter_noinfo_noreturn),
            hle_export!(signal),
            hle_export!(_set_abort_behavior),
            hle_export!(TerminateProcess),
            hle_export!(SetUnhandledExceptionFilter),
        ],
    }
}

/// The return addresses above the caller, as `module+rva`, for logs.
#[cfg(feature = "diagnostics")]
pub(crate) fn callers() -> String {
    host::callers()
}

#[cfg(windows)]
mod host {
    use std::ffi::c_void;

    use windows_sys::Win32::Foundation::{FreeLibrary, SetLastError};
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    use windows_sys::Win32::System::LibraryLoader::{
        DisableThreadLibraryCalls, GetModuleFileNameA, GetModuleFileNameW, GetModuleHandleA,
        GetModuleHandleW, GetProcAddress, LoadLibraryExA, LoadLibraryExW,
    };
    use windows_sys::Win32::System::Memory::{VirtualFree, VirtualFreeEx};
    use windows_sys::Win32::System::Threading::{
        ExitProcess, GetCurrentProcessId, GetProcessId, TerminateProcess,
    };

    unsafe extern "C" {
        #[link_name = "exit"]
        fn crt_exit(code: i32) -> !;
        #[link_name = "_exit"]
        fn crt_fast_exit(code: i32) -> !;
        #[link_name = "_cexit"]
        fn crt_cexit();
        #[link_name = "abort"]
        fn crt_abort() -> !;
    }

    // SAFETY (every function): forwarding the title's own arguments to the
    // host API of the same name.

    pub(super) fn get_module_handle_w(name: *const u16) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetModuleHandleW(name) }
    }

    pub(super) fn get_module_handle_a(name: *const u8) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetModuleHandleA(name) }
    }

    pub(super) fn get_module_file_name_w(module: *mut c_void, out: *mut u16, size: u32) -> u32 {
        // SAFETY: see above.
        unsafe { GetModuleFileNameW(module, out, size) }
    }

    pub(super) fn get_module_file_name_a(module: *mut c_void, out: *mut u8, size: u32) -> u32 {
        // SAFETY: see above.
        unsafe { GetModuleFileNameA(module, out, size) }
    }

    pub(super) fn set_last_error(code: u32) {
        // SAFETY: see above.
        unsafe { SetLastError(code) }
    }

    pub(super) fn load_library_ex_a(name: *const u8, file: *mut c_void, flags: u32) -> *mut c_void {
        // SAFETY: see above.
        unsafe { LoadLibraryExA(name, file, flags) }
    }

    pub(super) fn load_library_ex_w(
        name: *const u16,
        file: *mut c_void,
        flags: u32,
    ) -> *mut c_void {
        // SAFETY: see above.
        unsafe { LoadLibraryExW(name, file, flags) }
    }

    pub(super) fn get_proc_address(module: *mut c_void, name: *const u8) -> *mut c_void {
        // SAFETY: see above.
        unsafe { GetProcAddress(module, name) }.map_or(std::ptr::null_mut(), |f| f as *mut c_void)
    }

    pub(super) fn free_library(module: *mut c_void) -> i32 {
        // SAFETY: see above.
        unsafe { FreeLibrary(module) }
    }

    pub(super) fn disable_thread_library_calls(module: *mut c_void) -> i32 {
        match victory_loader::disable_thread_calls(module as usize) {
            Some(done) => i32::from(done),
            // SAFETY: see above.
            None => unsafe { DisableThreadLibraryCalls(module) },
        }
    }

    pub(super) fn virtual_free(address: *mut c_void, size: usize, free_type: u32) -> i32 {
        // SAFETY: forwarding the title's own arguments.
        unsafe { VirtualFree(address, size, free_type) }
    }

    pub(super) fn virtual_free_ex(
        process: *mut c_void,
        address: *mut c_void,
        size: usize,
        free_type: u32,
    ) -> i32 {
        // SAFETY: forwarding the title's own arguments.
        unsafe { VirtualFreeEx(process, address, size, free_type) }
    }

    pub(super) fn exit_process(code: u32) -> ! {
        // SAFETY: see above.
        unsafe { ExitProcess(code) }
    }

    pub(super) fn exit(code: i32) -> ! {
        // SAFETY: see above.
        unsafe { crt_exit(code) }
    }

    pub(super) fn fast_exit(code: i32) -> ! {
        if let Some(f) = crate::host::function("ucrtbase.dll", "_exit") {
            type FastExit = unsafe extern "C" fn(i32) -> !;
            // SAFETY: resolved `_exit` from host `ucrtbase.dll`.
            let f: FastExit = unsafe { std::mem::transmute(f) };
            // SAFETY: forwarding the title's exit code to host `_exit`.
            unsafe { f(code) }
        }
        // SAFETY: see above.
        unsafe { crt_fast_exit(code) }
    }

    pub(super) fn cexit() {
        if let Some(f) = crate::host::function("ucrtbase.dll", "_cexit") {
            type CExit = unsafe extern "C" fn();
            // SAFETY: resolved `_cexit` from host `ucrtbase.dll`.
            let f: CExit = unsafe { std::mem::transmute(f) };
            // SAFETY: forwarding `_cexit` to host UCRT cleanup.
            unsafe { f() };
            return;
        }
        // SAFETY: see above.
        unsafe { crt_cexit() };
    }

    pub(super) fn quick_exit(code: i32) -> ! {
        if let Some(f) = crate::host::function("ucrtbase.dll", "quick_exit") {
            type QuickExit = unsafe extern "C" fn(i32) -> !;
            // SAFETY: resolved `quick_exit` from host `ucrtbase.dll`.
            let f: QuickExit = unsafe { std::mem::transmute(f) };
            // SAFETY: forwarding the title's exit code to host `quick_exit`.
            unsafe { f(code) }
        }
        // SAFETY: host UCRT lacks `quick_exit`; fall back to `_exit`.
        unsafe { crt_fast_exit(code) }
    }

    pub(super) fn abort() -> ! {
        // SAFETY: see above.
        unsafe { crt_abort() }
    }

    pub(super) fn signal(sig: i32, handler: usize) -> usize {
        if let Some(f) = crate::host::function("ucrtbase.dll", "signal") {
            type SignalFn = unsafe extern "C" fn(i32, usize) -> usize;
            // SAFETY: resolved `signal` from host `ucrtbase.dll`.
            let f: SignalFn = unsafe { std::mem::transmute(f) };
            // SAFETY: forwarding non-SIGABRT signal registration to host UCRT.
            return unsafe { f(sig, handler) };
        }
        unsafe extern "C" {
            #[link_name = "signal"]
            fn crt_signal(sig: i32, handler: usize) -> usize;
        }
        // SAFETY: forwarding non-SIGABRT signal registration to linked CRT.
        unsafe { crt_signal(sig, handler) }
    }

    pub(super) fn reinstall_crt_abort_handlers() {
        victory_loader::reinstall_crt_abort_handlers();
    }

    pub(super) fn is_current_process(process: *mut c_void) -> bool {
        if process as isize == -1 {
            return true;
        }
        if process.is_null() {
            return false;
        }
        // SAFETY: `GetProcessId` returns 0 for invalid handles; comparing with
        // our own non-zero PID catches real or duplicated handles to self.
        unsafe { GetProcessId(process) == GetCurrentProcessId() }
    }

    pub(super) fn terminate_process(process: *mut c_void, code: u32) -> i32 {
        // SAFETY: see above.
        unsafe { TerminateProcess(process, code) }
    }

    pub(super) fn is_exiting() -> bool {
        victory_loader::is_exiting()
    }

    pub(super) fn log_crash(text: &str) {
        victory_loader::log_crash(text);
    }

    pub(super) fn log_fatal_crash(text: &str) {
        victory_loader::log_fatal_crash(text);
    }

    pub(super) fn set_unhandled_exception_filter(filter: extern "system" fn(*const c_void) -> i32) {
        // SAFETY: our filter takes the exception pointers as an opaque pointer.
        unsafe {
            windows_sys::Win32::System::Diagnostics::Debug::SetUnhandledExceptionFilter(
                std::mem::transmute::<
                    extern "system" fn(*const c_void) -> i32,
                    windows_sys::Win32::System::Diagnostics::Debug::LPTOP_LEVEL_EXCEPTION_FILTER,
                >(filter),
            )
        };
    }

    pub(super) fn report_unhandled(info: *const c_void) {
        // SAFETY: the system's exception pointers, passed to the filter.
        unsafe { victory_loader::report_unhandled(info.cast()) };
    }

    pub(super) fn note_title_output(line: &str) {
        victory_loader::note_title_output(line);
    }

    /// Our caller's callers, as `module+rva`.
    #[inline(never)]
    pub(super) fn callers() -> String {
        let mut frames = [std::ptr::null_mut(); 12];
        // SAFETY: fills at most `frames.len()` return addresses.
        let n = unsafe {
            RtlCaptureStackBackTrace(
                2,
                frames.len() as u32,
                frames.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        let names: Vec<_> = frames[..usize::from(n)]
            .iter()
            .map(|&f| victory_loader::locate(f as usize))
            .collect();
        names.join(" < ")
    }
}

#[cfg(not(windows))]
mod host {
    use std::ffi::c_void;

    pub(super) fn get_module_handle_w(_: *const u16) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_module_handle_a(_: *const u8) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn load_library_ex_a(_: *const u8, _: *mut c_void, _: u32) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_module_file_name_w(_: *mut c_void, _: *mut u16, _: u32) -> u32 {
        0
    }

    pub(super) fn get_module_file_name_a(_: *mut c_void, _: *mut u8, _: u32) -> u32 {
        0
    }

    pub(super) fn set_last_error(_: u32) {}

    pub(super) fn load_library_ex_w(_: *const u16, _: *mut c_void, _: u32) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn get_proc_address(_: *mut c_void, _: *const u8) -> *mut c_void {
        std::ptr::null_mut()
    }

    pub(super) fn free_library(_: *mut c_void) -> i32 {
        0
    }

    pub(super) fn disable_thread_library_calls(_: *mut c_void) -> i32 {
        0
    }

    pub(super) fn virtual_free(_: *mut c_void, _: usize, _: u32) -> i32 {
        0
    }

    pub(super) fn virtual_free_ex(
        _: *mut c_void,
        _: *mut c_void,
        _: usize,
        _: u32,
    ) -> i32 {
        0
    }

    pub(super) fn exit_process(code: u32) -> ! {
        std::process::exit(code as i32)
    }

    pub(super) fn exit(code: i32) -> ! {
        std::process::exit(code)
    }

    pub(super) fn fast_exit(code: i32) -> ! {
        std::process::exit(code)
    }

    pub(super) fn cexit() {}

    pub(super) fn quick_exit(code: i32) -> ! {
        std::process::exit(code)
    }

    pub(super) fn abort() -> ! {
        std::process::abort()
    }

    pub(super) fn signal(_: i32, _: usize) -> usize {
        0
    }

    pub(super) fn reinstall_crt_abort_handlers() {}

    pub(super) fn is_current_process(process: *mut c_void) -> bool {
        process as isize == -1
    }

    pub(super) fn terminate_process(_: *mut c_void, code: u32) -> i32 {
        std::process::exit(code as i32)
    }

    pub(super) fn is_exiting() -> bool {
        false
    }

    pub(super) fn log_crash(_: &str) {}

    pub(super) fn log_fatal_crash(_: &str) {}

    pub(super) fn set_unhandled_exception_filter(_: extern "system" fn(*const c_void) -> i32) {}

    pub(super) fn report_unhandled(_: *const c_void) {}

    pub(super) fn note_title_output(_: &str) {}

    pub(super) fn callers() -> String {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_images_report_their_original_path() {
        let base = 0x7000_0000_0000;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\game.exe"));
        let module = base as *mut c_void;
        let mut buf = [0xFFFFu16; 32];
        let n = GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32);
        assert_eq!(
            String::from_utf16_lossy(&buf[..n as usize]),
            r"C:\title\game.exe"
        );
        assert_eq!(buf[n as usize], 0);

        // Too small: truncated, NUL-terminated, the buffer size returned.
        let mut small = [0u8; 4];
        assert_eq!(GetModuleFileNameA(module, small.as_mut_ptr(), 4), 4);
        assert_eq!(&small, &[b'C', b':', b'\\', 0]);
    }

    fn w(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(Some(0)).collect()
    }

    #[cfg(windows)]
    #[test]
    fn host_lookups_by_name_get_our_overrides() {
        let kernel32 = GetModuleHandleW(w("kernel32.dll").as_ptr());
        assert!(!kernel32.is_null());
        let ours = crate::registry::lookup("kernel32.dll", "CreateFileW").unwrap();
        assert_eq!(
            GetProcAddress(kernel32, c"CreateFileW".as_ptr().cast()) as usize,
            ours
        );
        // A plain name stays the host's.
        let host = host::get_proc_address(kernel32, c"GetTickCount".as_ptr().cast());
        assert!(!host.is_null());
        assert_eq!(
            GetProcAddress(kernel32, c"GetTickCount".as_ptr().cast()),
            host
        );
        // Host DLLs outside the host policy do not exist for the title.
        assert!(LoadLibraryW(w("wininet.dll").as_ptr()).is_null());
        assert!(LoadLibraryA(c"C:\\Windows\\System32\\urlmon".as_ptr().cast()).is_null());
        assert!(GetModuleHandleW(w("WININET.DLL").as_ptr()).is_null());
        assert_eq!(
            // SAFETY: reads this thread's last error.
            unsafe { windows_sys::Win32::Foundation::GetLastError() },
            ERROR_MOD_NOT_FOUND
        );
        assert!(!LoadLibraryW(w("kernel32").as_ptr()).is_null());
        // By ordinal too (ws2_32 #4 is `connect`).
        let ws2 = LoadLibraryW(w("ws2_32.dll").as_ptr());
        assert_eq!(
            GetProcAddress(ws2, 4 as *const u8) as usize,
            crate::registry::lookup("ws2_32.dll", "connect").unwrap()
        );
    }

    #[test]
    fn title_dlls_and_pseudo_modules_are_found_by_name() {
        let base = 0x7100_0000_0000usize;
        runtime::set_image_path(base, std::path::Path::new(r"C:\title\Mapped.dll"));
        runtime::set_title_dll_loader(Box::new(|file| match file {
            "late.dll" => Ok(Some(0x7200_0000_0000)),
            "broken.dll" => Err("bad image".into()),
            _ => Ok(None),
        }));
        let mapped = base as *mut c_void;
        assert_eq!(GetModuleHandleW(w("MAPPED").as_ptr()), mapped);
        assert_eq!(GetModuleHandleA(c"sub\\mapped.dll".as_ptr().cast()), mapped);
        assert_eq!(LoadLibraryW(w("mapped.dll").as_ptr()), mapped);
        assert_eq!(FreeLibrary(mapped), 1, "title images stay loaded");

        // Not mapped yet: `LoadLibrary` maps it, `GetModuleHandle` does not.
        assert!(GetModuleHandleW(w("late.dll").as_ptr()).is_null());
        assert_eq!(
            LoadLibraryA(c"late".as_ptr().cast()) as usize,
            0x7200_0000_0000
        );
        assert!(LoadLibraryA(c"broken.dll".as_ptr().cast()).is_null());
        // As data it runs no code, so the host loads it (and finds nothing).
        let data = LoadLibraryExW(w("late.dll").as_ptr(), std::ptr::null_mut(), 0x2);
        assert_ne!(data as usize, 0x7200_0000_0000);

        let runtime = LoadLibraryA(c"xgameruntime.dll".as_ptr().cast());
        assert!(!runtime.is_null());
        assert_eq!(GetModuleHandleW(w("XGameRuntime.dll").as_ptr()), runtime);
    }

    #[test]
    fn exit_and_termination_hooks_are_exported_across_kernel_and_crt_dlls() {
        for (dll, sym, expected) in [
            ("kernel32.dll", "ExitProcess", ExitProcess as *const () as usize),
            ("kernelbase.dll", "ExitProcess", ExitProcess as *const () as usize),
            (
                "api-ms-win-core-processthreads-l1-1-0.dll",
                "ExitProcess",
                ExitProcess as *const () as usize,
            ),
            (
                "api-ms-win-core-processthreads-l1-1-0.dll",
                "TerminateProcess",
                TerminateProcess as *const () as usize,
            ),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "exit", exit as *const () as usize),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "_exit", _exit as *const () as usize),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "_cexit", _cexit as *const () as usize),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "quick_exit",
                quick_exit as *const () as usize,
            ),
            ("api-ms-win-crt-runtime-l1-1-0.dll", "abort", abort as *const () as usize),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "terminate",
                terminate as *const () as usize,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_invalid_parameter_noinfo_noreturn",
                _invalid_parameter_noinfo_noreturn as *const () as usize,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "signal",
                signal as *const () as usize,
            ),
            (
                "api-ms-win-crt-runtime-l1-1-0.dll",
                "_set_abort_behavior",
                _set_abort_behavior as *const () as usize,
            ),
            ("ucrtbase.dll", "exit", exit as *const () as usize),
            ("ucrtbase.dll", "_exit", _exit as *const () as usize),
            ("ucrtbase.dll", "_cexit", _cexit as *const () as usize),
            ("ucrtbase.dll", "quick_exit", quick_exit as *const () as usize),
            ("ucrtbase.dll", "abort", abort as *const () as usize),
            ("ucrtbase.dll", "terminate", terminate as *const () as usize),
            (
                "ucrtbase.dll",
                "_invalid_parameter_noinfo_noreturn",
                _invalid_parameter_noinfo_noreturn as *const () as usize,
            ),
            ("ucrtbase.dll", "signal", signal as *const () as usize),
            (
                "ucrtbase.dll",
                "_set_abort_behavior",
                _set_abort_behavior as *const () as usize,
            ),
        ] {
            assert_eq!(
                crate::registry::lookup(dll, sym),
                Some(expected),
                "{dll}!{sym}"
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn exit_observability_child() {
        let Some(case) = std::env::var("VICTORY_EXIT_TEST_CASE").ok() else {
            return;
        };
        let log = std::env::var_os("VICTORY_EXIT_TEST_LOG").expect("log path");
        victory_loader::log_crashes_to(log.into());
        OutputDebugStringA(c"sentinel debug output before exit\n".as_ptr().cast());
        match case.as_str() {
            "ExitProcess" => ExitProcess(3),
            "exit" => exit(3),
            "_exit" => _exit(3),
            "quick_exit" => quick_exit(3),
            "abort" => abort(),
            "terminate" => terminate(),
            "_invalid_parameter_noinfo_noreturn" => _invalid_parameter_noinfo_noreturn(),
            "TerminateProcess_pseudo" => {
                TerminateProcess((-1isize) as *mut c_void, 3);
                unreachable!("TerminateProcess(-1, 3) returned");
            }
            "TerminateProcess_dup" => {
                use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle};
                use windows_sys::Win32::System::Threading::GetCurrentProcess;
                let mut dup = std::ptr::null_mut();
                // SAFETY: duplicates our own process pseudo-handle into a real handle.
                let ok = unsafe {
                    DuplicateHandle(
                        GetCurrentProcess(),
                        GetCurrentProcess(),
                        GetCurrentProcess(),
                        &mut dup,
                        0,
                        0,
                        DUPLICATE_SAME_ACCESS,
                    )
                };
                assert_ne!(ok, 0);
                assert_ne!(dup as isize, -1);
                TerminateProcess(dup, 3);
                unreachable!("TerminateProcess(dup, 3) returned");
            }
            "cexit_then_ExitProcess" => {
                // `_cexit` returns normally and must NOT block subsequent `ExitProcess` logging.
                _cexit();
                ExitProcess(3);
            }
            "reentrant_atexit" => {
                unsafe extern "C" {
                    fn atexit(f: extern "C" fn()) -> i32;
                }
                extern "C" fn nested_exit() {
                    ExitProcess(3);
                }
                // SAFETY: registers a plain `extern "C"` callback for this child exit.
                unsafe { atexit(nested_exit) };
                exit(3);
            }
            "under_unhandled_guard" => {
                let _guard = UnhandledGuard::enter().expect("outer guard");
                // Nested entry must be rejected.
                assert!(UnhandledGuard::enter().is_none());
                // Process termination while unhandled exception is being reported must skip
                // recursive crash-log recording and still end with code 3.
                ExitProcess(3);
            }
            other => panic!("unknown case {other}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn process_ending_hooks_write_flushed_crash_log_and_prevent_reentry() {
        let run_case = |case: &str| {
            let dir = tempfile::tempdir().unwrap();
            let log = dir.path().join("crashes.log");
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "modules::kernel::tests::exit_observability_child",
                    "--nocapture",
                ])
                .env("VICTORY_EXIT_TEST_CASE", case)
                .env("VICTORY_EXIT_TEST_LOG", &log)
                .output()
                .unwrap();
            let log_text = std::fs::read_to_string(&log).unwrap_or_default();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            (out.status.code(), log_text, stderr)
        };

        for (case, expected_code, expected_needle) in [
            ("ExitProcess", Some(3), "title called ExitProcess(code=3 / 0x3) from "),
            ("exit", Some(3), "title called exit(code=3 / 0x3) from "),
            ("_exit", Some(3), "title called _exit(code=3 / 0x3) from "),
            ("quick_exit", Some(3), "title called quick_exit(code=3 / 0x3) from "),
            ("abort", None, "title called abort() (abort / exit code 3) from "),
            ("terminate", None, "title called terminate() (abort / exit code 3) from "),
            (
                "_invalid_parameter_noinfo_noreturn",
                None,
                "title called _invalid_parameter_noinfo_noreturn() (abort / exit code 3) from ",
            ),
            (
                "TerminateProcess_pseudo",
                Some(3),
                "title called TerminateProcess(code=3 / 0x3) from ",
            ),
            (
                "TerminateProcess_dup",
                Some(3),
                "title called TerminateProcess(code=3 / 0x3) from ",
            ),
            (
                "cexit_then_ExitProcess",
                Some(3),
                "title called ExitProcess(code=3 / 0x3) from ",
            ),
        ] {
            let (code, log_text, stderr) = run_case(case);
            if let Some(want) = expected_code {
                assert_eq!(code, Some(want), "{case}: stderr={stderr:?} log={log_text:?}");
            } else {
                assert_ne!(code, Some(0), "{case}: expected non-zero exit");
            }
            assert!(
                log_text.contains(expected_needle),
                "{case}: missing {expected_needle:?} in log: {log_text:?}"
            );
            assert!(
                log_text.contains("+0x"),
                "{case}: missing caller module+rva backtrace in log: {log_text:?}"
            );
            assert!(
                log_text.contains("title said: sentinel debug output before exit"),
                "{case}: missing recent title debug output in log: {log_text:?}"
            );
            assert!(
                stderr.contains(expected_needle),
                "{case}: stderr was not flushed with exit record: {stderr:?}"
            );
            assert_eq!(
                log_text.matches("VIctory: title called ").count(),
                1,
                "{case}: expected single crash-log entry: {log_text:?}"
            );
        }

        // Reentrant `atexit` calling `ExitProcess(3)` inside `exit(3)` must record only once.
        let (code, log_text, stderr) = run_case("reentrant_atexit");
        assert_eq!(code, Some(3), "reentrant_atexit: stderr={stderr:?}");
        assert_eq!(
            log_text.matches("VIctory: title called ").count(),
            1,
            "reentrant_atexit should not double-record: {log_text:?}"
        );
        assert!(
            log_text.contains("title called exit(code=3 / 0x3) from "),
            "reentrant_atexit: {log_text:?}"
        );

        // Termination triggered while `report_unhandled` is active must not recursively log.
        let (code, log_text, stderr) = run_case("under_unhandled_guard");
        assert_eq!(code, Some(3), "under_unhandled_guard: stderr={stderr:?}");
        assert!(
            log_text.is_empty(),
            "under_unhandled_guard should suppress recursive exit crash log: {log_text:?}"
        );

        // Non-self TerminateProcess(NULL, 3) must not mark EXIT_RECORDED.
        assert!(!host::is_current_process(std::ptr::null_mut()));
        let _ = TerminateProcess(std::ptr::null_mut(), 3);
        assert!(!EXIT_RECORDED.load(Ordering::Acquire));
    }

    #[cfg(windows)]
    #[test]
    #[inline(never)]
    fn hle_signal_guard_child() {
        if std::env::var_os("VICTORY_SIGNAL_GUARD_TEST").is_none() {
            return;
        }
        extern "C" fn dummy_sigabrt_handler(_sig: i32) {
            eprintln!("DUMMY_SIGABRT_HANDLER_CALLED");
        }
        extern "C" fn dummy_sigabrt_handler_2(_sig: i32) {
            eprintln!("DUMMY_SIGABRT_HANDLER_2_CALLED");
        }

        let log = std::env::var_os("VICTORY_SIGNAL_GUARD_LOG").expect("log path");
        victory_loader::log_crashes_to(log.into());
        victory_loader::report_crashes();
        OutputDebugStringA(c"sentinel before signal guard abort\n".as_ptr().cast());

        assert_eq!(_set_abort_behavior(0x3, 0x3), 0);
        let first = dummy_sigabrt_handler as *const () as usize;
        let second = dummy_sigabrt_handler_2 as *const () as usize;
        assert_eq!(signal(SIGABRT, first), 0);
        assert_eq!(signal(SIGABRT, second), first);

        // SAFETY: `report_crashes()` loaded `ucrtbase.dll`; call host `abort()`
        // directly to prove HLE `signal(SIGABRT, ...)` kept `on_sigabrt` active.
        unsafe {
            let ucrt = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(
                c"ucrtbase.dll".as_ptr().cast(),
            );
            assert!(!ucrt.is_null(), "ucrtbase.dll not loaded");
            let proc = windows_sys::Win32::System::LibraryLoader::GetProcAddress(
                ucrt,
                c"abort".as_ptr().cast(),
            )
            .expect("ucrtbase.dll!abort");
            let host_abort: unsafe extern "C" fn() -> ! = std::mem::transmute(proc);
            host_abort();
        }
    }

    #[cfg(windows)]
    #[test]
    fn hle_signal_keeps_sigabrt_crash_logger_active() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("crashes.log");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "modules::kernel::tests::hle_signal_guard_child",
                "--nocapture",
            ])
            .env("VICTORY_SIGNAL_GUARD_TEST", "1")
            .env("VICTORY_SIGNAL_GUARD_LOG", &log)
            .output()
            .unwrap();
        let log_text = std::fs::read_to_string(&log).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(
            out.status.code(),
            Some(3),
            "expected exit code 3; stderr={stderr:?} log={log_text:?}"
        );
        assert!(
            !stderr.contains("DUMMY_SIGABRT_HANDLER"),
            "title SIGABRT handler should not have replaced VIctory handler: {stderr:?}"
        );
        assert!(
            log_text.contains("VIctory: process received SIGABRT (signal 22) on thread "),
            "missing SIGABRT entry in crashes.log: {log_text:?}"
        );
        assert!(
            log_text.contains("VIctory: ntdll process exit via "),
            "missing ntdll exit trace in crashes.log: {log_text:?}"
        );
        assert!(
            log_text.contains("ucrtbase.dll+0x"),
            "missing ucrtbase.dll frame in crashes.log: {log_text:?}"
        );
        assert!(
            log_text.contains("title said: sentinel before signal guard abort"),
            "missing title debug output in crashes.log: {log_text:?}"
        );
    }
}
