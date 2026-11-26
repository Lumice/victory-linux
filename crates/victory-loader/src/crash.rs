//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Panics of ours go to the crash log too.

use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD,
    FlushInstructionCache, M128A, RtlCaptureStackBackTrace, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleA, GetModuleHandleExW, GetProcAddress, LoadLibraryA,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetCurrentThreadStackLimits,
    GetProcessId,
};

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// Memory saved to files when a crash is reported: (address, length, file).
#[cfg(feature = "diagnostics")]
static SAVE: std::sync::OnceLock<Vec<(usize, usize, std::path::PathBuf)>> =
    std::sync::OnceLock::new();

/// Debugging aid: on a reported crash, also write each `[address, address
/// + len)` (readable title memory, e.g. an engine table) to its file.
#[cfg(feature = "diagnostics")]
pub fn save_on_crash(ranges: Vec<(usize, usize, std::path::PathBuf)>) {
    let _ = SAVE.set(ranges);
}

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    if LOG.set(file).is_ok() {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            use std::io::Write;
            print(info);
            let _ = std::io::stderr().flush();
            let stack = capture_stack(1);
            let psos = active_pso_context();
            let gpu_ops = active_gpu_op_context();
            let runtime = runtime_state_context();
            let body = if stack.is_empty() {
                format!(
                    "VIctory: panic on thread {:?}: {info}\n{psos}{gpu_ops}{runtime}{}",
                    std::thread::current().name().unwrap_or("?"),
                    title_output()
                )
            } else {
                format!(
                    "VIctory: panic on thread {:?}: {info}\n{stack}\n{psos}{gpu_ops}{runtime}{}",
                    std::thread::current().name().unwrap_or("?"),
                    title_output()
                )
            };
            append_to_log(&body);
            append_other_thread_stacks_once();
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's, or a
/// process-ending title exit) to the crash log, with active PSO compilation
/// and GPU operation breadcrumbs, recent C++ throws, and the title's last debug
/// output, and prints it to flushed stderr.
fn log_crash_inner(text: &str, dump_threads: bool) {
    use std::io::Write;
    let text = format!(
        "{text}\n{}{}{}{}{}",
        active_pso_context(),
        active_gpu_op_context(),
        runtime_state_context(),
        recent_throws(),
        title_output()
    );
    let mut stderr = std::io::stderr();
    let _ = stderr.write_all(text.as_bytes());
    let _ = stderr.flush();
    append_to_log(&text);
    if dump_threads {
        append_other_thread_stacks_once();
    }
}

pub fn log_crash(text: &str) {
    log_crash_inner(text, false);
}

/// Fatal equivalent of [`log_crash`]: also captures sibling thread stacks once
/// per process before termination.
pub fn log_fatal_crash(text: &str) {
    log_crash_inner(text, true);
}

fn append_to_log(text: &str) {
    use std::io::Write;
    let Some(file) = LOG.get() else { return };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let opened = std::fs::OpenOptions::new().create(true).append(true).open(file);
    if let Ok(mut f) = opened {
        let _ = write!(f, "unix time {now}, process {}\n{text}\n", std::process::id());
        let _ = f.flush();
    }
}

/// The title's last lines of debug output, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_LINES: usize = 8;

/// Keeps a line of the title's debug output for the next crash report.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds
/// them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    said.iter().map(|l| format!("  title said: {l}\n")).collect()
}

/// The last C++ `throw` exceptions observed by the vectored handler.
static RECENT_THROWS: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const RECENT_THROW_SLOTS: usize = 4;
const RECENT_THROW_FRAMES: usize = 8;

/// Keeps a bounded summary of a recent C++ throw for the next crash report.
pub fn note_cpp_throw(summary: &str) {
    if summary.is_empty() {
        return;
    }
    let mut throws = RECENT_THROWS.lock().unwrap_or_else(|e| e.into_inner());
    if throws.len() == RECENT_THROW_SLOTS {
        throws.pop_front();
    }
    throws.push_back(summary.to_owned());
}

/// The kept recent C++ throws, one per report line; nothing if another thread
/// holds the ring buffer (it may be the one that faulted).
fn recent_throws() -> String {
    let Ok(throws) = RECENT_THROWS.try_lock() else {
        return String::new();
    };
    throws
        .iter()
        .map(|t| format!("  recent C++ throw: {t}\n"))
        .collect()
}

/// Callback returning formatted active-PSO compilation breadcrumbs given the
/// failing OS thread ID (`GetCurrentThreadId()`).
pub type ActivePsoProvider = fn(u32) -> Vec<String>;

/// Registered provider of active per-thread PSO compilation breadcrumbs
/// (wired by `victory-hle` without introducing a crate cycle).
static ACTIVE_PSO_PROVIDER: AtomicUsize = AtomicUsize::new(0);

/// Registers a provider of active per-thread PSO compilation breadcrumbs
/// appended to crash reports (`log_crash`, unhandled exceptions, and panics).
pub fn set_active_pso_provider(provider: ActivePsoProvider) {
    ACTIVE_PSO_PROVIDER.store(provider as usize, Ordering::Release);
}

fn provider_context(slot: &AtomicUsize) -> String {
    let ptr = slot.load(Ordering::Acquire);
    if ptr == 0 {
        return String::new();
    }
    // SAFETY: `ptr` was stored from a valid provider function pointer.
    let provider: RuntimeStateProvider = unsafe { std::mem::transmute(ptr) };
    // SAFETY: plain Win32 thread-ID query.
    let tid = unsafe { GetCurrentThreadId() };
    provider(tid)
        .into_iter()
        .filter(|line| !line.is_empty())
        .map(|line| format!("  {line}\n"))
        .collect()
}

fn active_pso_context() -> String {
    provider_context(&ACTIVE_PSO_PROVIDER)
}

/// Callback returning formatted active host-GPU operation breadcrumbs given the
/// failing OS thread ID (`GetCurrentThreadId()`).
pub type ActiveGpuOpProvider = fn(u32) -> Vec<String>;

/// Registered provider of active per-thread host-GPU operation breadcrumbs
/// (wired by `victory-hle` without introducing a crate cycle).
static ACTIVE_GPU_OP_PROVIDER: AtomicUsize = AtomicUsize::new(0);

/// Registers a provider of active per-thread host-GPU operation breadcrumbs
/// appended to crash reports (`log_crash`, unhandled exceptions, and panics).
pub fn set_active_gpu_op_provider(provider: ActiveGpuOpProvider) {
    ACTIVE_GPU_OP_PROVIDER.store(provider as usize, Ordering::Release);
}

fn active_gpu_op_context() -> String {
    provider_context(&ACTIVE_GPU_OP_PROVIDER)
}

/// Callback returning lock-safe runtime wait/progress breadcrumbs given the
/// current OS thread ID (`GetCurrentThreadId()`).
pub type RuntimeStateProvider = fn(u32) -> Vec<String>;

static GPU_STATE_PROVIDER: AtomicUsize = AtomicUsize::new(0);
static HLE_STATE_PROVIDER: AtomicUsize = AtomicUsize::new(0);

/// Registers a lock-safe GPU wait/progress state provider for crash logs.
pub fn set_gpu_state_provider(provider: RuntimeStateProvider) {
    GPU_STATE_PROVIDER.store(provider as usize, Ordering::Release);
}

/// Registers a lock-safe HLE (e.g. DirectStorage) wait state provider for crash logs.
pub fn set_hle_state_provider(provider: RuntimeStateProvider) {
    HLE_STATE_PROVIDER.store(provider as usize, Ordering::Release);
}

fn runtime_state_context() -> String {
    format!(
        "{}{}",
        provider_context(&GPU_STATE_PROVIDER),
        provider_context(&HLE_STATE_PROVIDER)
    )
}

/// Ensures sibling-thread stacks are captured once per fatal crash path
/// (e.g. `report_unhandled` followed by Breakpad calling `NtTerminateProcess`).
static CRASH_STACKS_DUMPED: AtomicBool = AtomicBool::new(false);
const CRASH_STACK_LIMIT: usize = 64;

fn append_other_thread_stacks_once() {
    use std::io::Write;
    if CRASH_STACKS_DUMPED.swap(true, Ordering::AcqRel) {
        return;
    }
    let stacks = crate::stacks::format_stacks(CRASH_STACK_LIMIT);
    if stacks.is_empty() {
        return;
    }
    let mut stderr = std::io::stderr();
    let _ = stderr.write_all(stacks.as_bytes());
    let _ = stderr.flush();
    append_to_log(&stacks);
}

/// Windows CRT `SIGABRT` signal number (`<signal.h>`).
const SIGABRT: i32 = 22;
/// `_set_abort_behavior` flag: suppress the CRT abort message box / text.
const WRITE_ABORT_MSG: u32 = 0x1;
/// `_set_abort_behavior` flag: suppress Watson / crash-reporting dialog on abort.
const CALL_REPORTFAULT: u32 = 0x2;

/// Prevents recursive reentry if logging inside `on_sigabrt` triggers another abort.
static SIGABRT_RECORDED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Captures up to [`MAX_FRAMES`] stack frames above the caller as
/// `  #N  module+rva` lines using `RtlCaptureStackBackTrace`.
#[inline(never)]
pub fn capture_stack(skip: u32) -> String {
    let mut frames = [null_mut(); MAX_FRAMES];
    // SAFETY: fills at most `frames.len()` return addresses.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            skip.saturating_add(1),
            frames.len() as u32,
            frames.as_mut_ptr(),
            null_mut(),
        )
    };
    let mut out = String::new();
    for (i, &pc) in frames[..usize::from(n)].iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!("  #{i:<2} {}", locate(pc as usize)));
    }
    out
}

#[inline(never)]
extern "C" fn on_sigabrt(sig: i32) {
    if SIGABRT_RECORDED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    // SAFETY: plain Win32 thread-ID query.
    let tid = unsafe { GetCurrentThreadId() };
    let stack = capture_stack(0);
    let summary = if stack.is_empty() {
        format!("VIctory: process received SIGABRT (signal {sig}) on thread {tid}")
    } else {
        format!("VIctory: process received SIGABRT (signal {sig}) on thread {tid}\n{stack}")
    };
    log_fatal_crash(&summary);
}

/// Installs [`on_sigabrt`] and clears interactive abort prompts on one CRT module.
///
/// # Safety
/// `module` must be a valid loaded CRT module handle.
unsafe fn hook_crt_module(module: HMODULE) {
    type SignalFn = unsafe extern "C" fn(i32, extern "C" fn(i32)) -> usize;
    type SetAbortBehaviorFn = unsafe extern "C" fn(u32, u32) -> u32;
    // SAFETY: `module` is a live CRT DLL handle; the symbol names are NUL-terminated.
    unsafe {
        if let Some(f) = GetProcAddress(module, c"signal".as_ptr().cast()) {
            let signal_fn: SignalFn = std::mem::transmute(f);
            signal_fn(SIGABRT, on_sigabrt);
        }
        if let Some(f) = GetProcAddress(module, c"_set_abort_behavior".as_ptr().cast()) {
            let set_behavior: SetAbortBehaviorFn = std::mem::transmute(f);
            set_behavior(0, WRITE_ABORT_MSG | CALL_REPORTFAULT);
        }
    }
}

/// Registers our process-wide `SIGABRT` handler and non-interactive abort
/// behavior on both our statically linked CRT and host CRT DLLs (`ucrtbase.dll`,
/// `msvcrt.dll`, plus any already-loaded MSVC CRT DLLs).
fn install_crt_abort_handlers() {
    unsafe extern "C" {
        fn signal(sig: i32, func: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: registers our `extern "C"` handler on whichever CRT this binary links.
    unsafe {
        signal(SIGABRT, on_sigabrt);
    }
    // Ensure both host UCRT (`vcruntime140`, `msvcp140`, `d3d12core`, `dxil`,
    // `dxcompiler`) and `msvcrt.dll` (`x86_64-pc-windows-gnu` Rust std) are
    // loaded and hooked before any title or host DLL calls `abort()`.
    for dll in [c"ucrtbase.dll", c"msvcrt.dll"] {
        // SAFETY: NUL-terminated ASCII DLL name.
        let module = unsafe {
            let existing = GetModuleHandleA(dll.as_ptr().cast());
            if !existing.is_null() {
                existing
            } else {
                LoadLibraryA(dll.as_ptr().cast())
            }
        };
        if !module.is_null() {
            // SAFETY: `module` is a live CRT DLL.
            unsafe { hook_crt_module(module) };
        }
    }
    // Also hook any debug/legacy MSVC CRT DLLs if already loaded in the process.
    for dll in [c"ucrtbased.dll", c"msvcr120.dll", c"msvcr110.dll", c"msvcr100.dll"] {
        // SAFETY: NUL-terminated ASCII DLL name.
        let module = unsafe { GetModuleHandleA(dll.as_ptr().cast()) };
        if !module.is_null() {
            // SAFETY: `module` is a live CRT DLL.
            unsafe { hook_crt_module(module) };
        }
    }
}

/// Re-asserts VIctory's process-wide `SIGABRT` handler and non-interactive
/// abort behavior across host CRT DLLs (called by HLE `signal` if title code
/// attempts to replace `SIGABRT`).
pub fn reinstall_crt_abort_handlers() {
    install_crt_abort_handlers();
}

/// Length of the 12-byte x86-64 entry jump patch: `mov rax, imm64; jmp rax`.
const HOOK_PATCH_LEN: usize = 12;
/// Length of the 14-byte x86-64 absolute indirect jump in a trampoline:
/// `jmp qword ptr [rip + 0]` followed by the 64-bit target address.
const TRAMPOLINE_JUMP_LEN: usize = 14;

/// Prevents recursive or duplicate logging across `RtlExitUserProcess` and its
/// inner `NtTerminateProcess(NULL/self, code)` calls.
static NTDLL_EXIT_RECORDED: AtomicBool = AtomicBool::new(false);
/// Executable trampoline for original `ntdll.dll!RtlExitUserProcess`.
static ORIG_RTL_EXIT_USER_PROCESS: AtomicUsize = AtomicUsize::new(0);
/// Executable trampoline for original `ntdll.dll!NtTerminateProcess`.
static ORIG_NT_TERMINATE_PROCESS: AtomicUsize = AtomicUsize::new(0);

struct DecodedPrologue {
    /// Whole-instruction byte count overwritten at the target entry point.
    copied_len: usize,
    /// Relocated prologue bytes ready to place at the start of the trampoline.
    trampoline: Vec<u8>,
}

/// Parses one x86-64 ModRM (+ optional SIB + displacement) operand at `pos`.
/// Returns `(end_pos, lea_reloc)` where `lea_reloc` is `Some((reg, disp32))`
/// only for a relocatable 64-bit `lea r64, [rip + disp32]`. Any other
/// RIP-relative instruction returns `None` so patching aborts safely.
fn parse_modrm(
    code: &[u8],
    mut pos: usize,
    has_any_legacy: bool,
    rex: u8,
    is_lea: bool,
) -> Option<(usize, Option<(u8, i32)>)> {
    let modrm = *code.get(pos)?;
    pos += 1;
    let mod_bits = modrm >> 6;
    let rm = modrm & 7;
    if mod_bits == 0 && rm == 5 {
        let disp = i32::from_le_bytes(code.get(pos..pos + 4)?.try_into().ok()?);
        pos += 4;
        if is_lea && !has_any_legacy && (rex & 0xfb) == 0x48 {
            let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
            return Some((pos, Some((reg, disp))));
        }
        return None;
    }
    let mut sib_base = 0u8;
    if mod_bits != 3 && rm == 4 {
        let sib = *code.get(pos)?;
        sib_base = sib & 7;
        pos += 1;
    }
    let disp_len = match mod_bits {
        0 if rm == 4 && sib_base == 5 => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    pos = pos.checked_add(disp_len)?;
    (pos <= code.len()).then_some((pos, None))
}

/// Decodes one x86-64 prologue instruction at `code` (originally located at
/// `instr_addr`), appending either the verbatim bytes or a relocated
/// `movabs r64, imm64` for 64-bit `lea r64, [rip + disp32]` into `out`.
/// Returns `None` for any unrecognized, control-flow, or non-relocatable
/// RIP-relative instruction.
fn decode_x86_64_instr(code: &[u8], instr_addr: usize, out: &mut Vec<u8>) -> Option<usize> {
    let mut pos = 0usize;
    let mut has_66 = false;
    let mut has_any_legacy = false;
    while pos < code.len().min(4) {
        match code[pos] {
            0x66 => {
                has_66 = true;
                has_any_legacy = true;
                pos += 1;
            }
            0x67 => return None,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0xf0 | 0xf2 | 0xf3 => {
                has_any_legacy = true;
                pos += 1;
            }
            _ => break,
        }
    }
    let mut rex = 0u8;
    if let Some(&b) = code.get(pos)
        && (b & 0xf0) == 0x40
    {
        rex = b;
        pos += 1;
    }
    let rex_w = (rex & 0x08) != 0;
    let op = *code.get(pos)?;
    pos += 1;

    let mut lea_reloc = None;
    let end = match op {
        0x50..=0x5f | 0x90 => pos,
        0x00..=0x03
        | 0x08..=0x0b
        | 0x20..=0x23
        | 0x28..=0x2b
        | 0x30..=0x33
        | 0x38..=0x3b
        | 0x63
        | 0x84..=0x85
        | 0x88..=0x8b
        | 0x8d => {
            let (end, reloc) = parse_modrm(code, pos, has_any_legacy, rex, op == 0x8d)?;
            lea_reloc = reloc;
            end
        }
        0x80 | 0x83 | 0xc0 | 0xc1 | 0xc6 => {
            if op == 0xc6 && ((*code.get(pos)? >> 3) & 7) != 0 {
                return None;
            }
            let (end, _) = parse_modrm(code, pos, has_any_legacy, rex, false)?;
            end.checked_add(1)?
        }
        0x81 | 0xc7 => {
            if op == 0xc7 && ((*code.get(pos)? >> 3) & 7) != 0 {
                return None;
            }
            let (end, _) = parse_modrm(code, pos, has_any_legacy, rex, false)?;
            let imm_len = if has_66 && !rex_w { 2 } else { 4 };
            end.checked_add(imm_len)?
        }
        0xb0..=0xb7 | 0x6a | 0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c | 0xa8 => {
            pos.checked_add(1)?
        }
        0xb8..=0xbf => {
            let imm_len = if rex_w {
                8
            } else if has_66 {
                2
            } else {
                4
            };
            pos.checked_add(imm_len)?
        }
        0x68 | 0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0xa9 => {
            let imm_len = if has_66 && !rex_w { 2 } else { 4 };
            pos.checked_add(imm_len)?
        }
        0xf6 => {
            let modrm = *code.get(pos)?;
            let (end, _) = parse_modrm(code, pos, has_any_legacy, rex, false)?;
            let imm_len = if ((modrm >> 3) & 7) <= 1 { 1 } else { 0 };
            end.checked_add(imm_len)?
        }
        0xf7 => {
            let modrm = *code.get(pos)?;
            let (end, _) = parse_modrm(code, pos, has_any_legacy, rex, false)?;
            let imm_len = if ((modrm >> 3) & 7) <= 1 {
                if has_66 && !rex_w { 2 } else { 4 }
            } else {
                0
            };
            end.checked_add(imm_len)?
        }
        0x0f => {
            let op2 = *code.get(pos)?;
            pos += 1;
            match op2 {
                0x10 | 0x11 | 0x1e | 0x1f | 0x28 | 0x29 | 0xb6 | 0xb7 | 0xbe | 0xbf => {
                    let (end, _) = parse_modrm(code, pos, has_any_legacy, rex, false)?;
                    end
                }
                _ => return None,
            }
        }
        _ => return None,
    };

    if end == 0 || end > 15 || end > code.len() {
        return None;
    }
    if let Some((reg, disp)) = lea_reloc {
        let target = (instr_addr as u64)
            .wrapping_add(end as u64)
            .wrapping_add(disp as i64 as u64);
        out.push(0x48 | ((reg >> 3) & 1));
        out.push(0xb8 | (reg & 7));
        out.extend_from_slice(&target.to_le_bytes());
    } else {
        out.extend_from_slice(&code[..end]);
    }
    Some(end)
}

/// Decodes whole instructions covering at least `min_len` bytes at `orig_addr`.
fn build_trampoline_prologue(
    code: &[u8],
    orig_addr: usize,
    min_len: usize,
) -> Option<DecodedPrologue> {
    let mut copied_len = 0usize;
    let mut trampoline = Vec::with_capacity(min_len + 16);
    while copied_len < min_len {
        let len = decode_x86_64_instr(
            &code[copied_len..],
            orig_addr.wrapping_add(copied_len),
            &mut trampoline,
        )?;
        copied_len += len;
    }
    Some(DecodedPrologue {
        copied_len,
        trampoline,
    })
}

/// Installs an x86-64 inline trampoline hook on `target`, storing the
/// executable original-prologue trampoline in `orig_slot`.
///
/// # Safety
/// `target` must point to the entry point of a live x86-64 function in an
/// executable module.
unsafe fn install_inline_hook(target: *mut u8, hook: usize, orig_slot: &AtomicUsize) -> bool {
    let addr = target as usize;
    let room = (0x1000 - (addr & 0xfff)).min(32);
    if room < HOOK_PATCH_LEN {
        return false;
    }
    // SAFETY: `room` stays within `target`'s mapped code page.
    let bytes = unsafe { std::slice::from_raw_parts(target as *const u8, room) };
    let Some(prologue) = build_trampoline_prologue(bytes, addr, HOOK_PATCH_LEN) else {
        return false;
    };
    let tramp_len = prologue.trampoline.len() + TRAMPOLINE_JUMP_LEN;
    // SAFETY: allocates a private executable page for the trampoline.
    let tramp = unsafe { VirtualAlloc(null_mut(), tramp_len, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) }
        .cast::<u8>();
    if tramp.is_null() {
        return false;
    }
    let resume_addr = (addr + prologue.copied_len) as u64;
    // SAFETY: `tramp` is a freshly allocated writable+executable page of at least `tramp_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(prologue.trampoline.as_ptr(), tramp, prologue.trampoline.len());
        let jump_at = tramp.add(prologue.trampoline.len());
        let mut jump = [0u8; TRAMPOLINE_JUMP_LEN];
        jump[0..6].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
        jump[6..14].copy_from_slice(&resume_addr.to_le_bytes());
        std::ptr::copy_nonoverlapping(jump.as_ptr(), jump_at, jump.len());
        FlushInstructionCache(GetCurrentProcess(), tramp.cast(), tramp_len);
    }
    orig_slot.store(tramp as usize, Ordering::Release);

    let mut old_protect = 0u32;
    // SAFETY: makes the function's entry bytes writable while installing the jump.
    if unsafe {
        VirtualProtect(
            target.cast(),
            prologue.copied_len,
            PAGE_EXECUTE_READWRITE,
            &mut old_protect,
        )
    } == 0
    {
        orig_slot.store(0, Ordering::Release);
        // SAFETY: releases our unused trampoline allocation.
        unsafe { VirtualFree(tramp.cast(), 0, MEM_RELEASE) };
        return false;
    }

    let mut patch = [0x90u8; 32];
    patch[0] = 0x48;
    patch[1] = 0xb8;
    patch[2..10].copy_from_slice(&(hook as u64).to_le_bytes());
    patch[10] = 0xff;
    patch[11] = 0xe0;
    // SAFETY: `target..target+copied_len` is writable right now and covers whole instructions.
    unsafe {
        std::ptr::copy_nonoverlapping(patch.as_ptr(), target, prologue.copied_len);
        let mut unused = 0u32;
        VirtualProtect(target.cast(), prologue.copied_len, old_protect, &mut unused);
        FlushInstructionCache(GetCurrentProcess(), target.cast(), prologue.copied_len);
    }
    true
}

fn is_self_nt_process(process: *mut c_void) -> bool {
    if process.is_null() || process as isize == -1 {
        return true;
    }
    // SAFETY: plain Win32 PID queries; `GetProcessId` returns 0 on invalid handles.
    let (self_pid, target_pid) = unsafe { (GetCurrentProcessId(), GetProcessId(process)) };
    self_pid != 0 && target_pid == self_pid
}

#[inline(never)]
fn record_ntdll_exit(api: &str, handle: &str, code: i32) {
    if code == 0 && crate::is_exiting() {
        return;
    }
    if NTDLL_EXIT_RECORDED.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: plain Win32 thread-ID query.
    let tid = unsafe { GetCurrentThreadId() };
    let stack = capture_stack(0);
    let header = format!(
        "VIctory: ntdll process exit via {api}(handle={handle}, code={code} / {:#x}) on thread {tid}",
        code as u32
    );
    let summary = if stack.is_empty() {
        header
    } else {
        format!("{header}\n{stack}")
    };
    if code != 0 {
        log_fatal_crash(&summary);
    } else {
        log_crash(&summary);
    }
}

#[inline(never)]
unsafe extern "system" fn hook_rtl_exit_user_process(code: u32) {
    record_ntdll_exit("RtlExitUserProcess", "self", code as i32);
    let orig = ORIG_RTL_EXIT_USER_PROCESS.load(Ordering::Acquire);
    if orig != 0 {
        type OrigFn = unsafe extern "system" fn(u32);
        // SAFETY: `orig` is the executable trampoline built by `install_inline_hook`.
        let orig_fn: OrigFn = unsafe { std::mem::transmute(orig) };
        // SAFETY: forwards the original exit code to `ntdll.dll!RtlExitUserProcess`.
        unsafe { orig_fn(code) };
    }
}

#[inline(never)]
unsafe extern "system" fn hook_nt_terminate_process(process: *mut c_void, code: i32) -> i32 {
    if is_self_nt_process(process) {
        let handle = format!("{:#x}", process as usize);
        record_ntdll_exit("NtTerminateProcess", &handle, code);
    }
    let orig = ORIG_NT_TERMINATE_PROCESS.load(Ordering::Acquire);
    if orig != 0 {
        type OrigFn = unsafe extern "system" fn(*mut c_void, i32) -> i32;
        // SAFETY: `orig` is the executable trampoline built by `install_inline_hook`.
        let orig_fn: OrigFn = unsafe { std::mem::transmute(orig) };
        // SAFETY: forwards the original arguments to `ntdll.dll!NtTerminateProcess`.
        return unsafe { orig_fn(process, code) };
    }
    0
}

/// Hooks `ntdll.dll!RtlExitUserProcess` and `ntdll.dll!NtTerminateProcess`
/// once per process so even direct OS/CRT exits bypassing HLE IATs flush a
/// full stack trace into `crashes.log` and `stderr`.
fn install_ntdll_exit_hooks() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        // SAFETY: NUL-terminated ASCII module name for always-loaded `ntdll.dll`.
        let ntdll = unsafe { GetModuleHandleA(c"ntdll.dll".as_ptr().cast()) };
        if ntdll.is_null() {
            tracing::warn!("ntdll.dll handle unavailable; skipping ntdll exit hooks");
            return;
        }
        // SAFETY: `ntdll` is a live module handle and symbol names are NUL-terminated.
        unsafe {
            if let Some(f) = GetProcAddress(ntdll, c"RtlExitUserProcess".as_ptr().cast()) {
                if !install_inline_hook(
                    f as *mut u8,
                    hook_rtl_exit_user_process as *const () as usize,
                    &ORIG_RTL_EXIT_USER_PROCESS,
                ) {
                    tracing::warn!("skipped inline hook on ntdll.dll!RtlExitUserProcess");
                }
            }
            if let Some(f) = GetProcAddress(ntdll, c"NtTerminateProcess".as_ptr().cast()) {
                if !install_inline_hook(
                    f as *mut u8,
                    hook_nt_terminate_process as *const () as usize,
                    &ORIG_NT_TERMINATE_PROCESS,
                ) {
                    tracing::warn!("skipped inline hook on ntdll.dll!NtTerminateProcess");
                }
            }
        }
    });
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: registers handlers that only read the exception they are
    // given; the title's own filter, once it sets one, takes the place of
    // ours and calls `report_unhandled` first.
    unsafe {
        AddVectoredExceptionHandler(0, Some(handler));
        SetUnhandledExceptionFilter(Some(filter));
    }
    install_crt_abort_handlers();
    install_ntdll_exit_hooks();
}

/// `__fastfail` / `/GS` security cookie / fatal CRT abort status codes.
const STATUS_STACK_BUFFER_OVERRUN: i32 = 0xC000_0409_u32 as i32;
const STATUS_FATAL_APP_EXIT: i32 = 0x4000_0015_u32 as i32;

/// What the vectored handler reports as it happens.
const FATAL: [i32; 8] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
    STATUS_STACK_BUFFER_OVERRUN,
    STATUS_FATAL_APP_EXIT,
];

/// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs
/// lack. Does their job instead: `clzero` (`0f 01 fc`) zeroes the 64-byte
/// line at `rax`; `monitorx`/`mwaitx` (`0f 01 fa`/`fb`) are wait hints, so
/// a spin loop around them works with mwaitx as a yield.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes valid exception pointers; the faulting
    // instruction's bytes are readable, as the CPU just fetched them.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        let code = context.Rip as *const u8;
        match code.cast::<[u8; 3]>().read_unaligned() {
            [0x0f, 0x01, 0xfc] => ((context.Rax & !63) as *mut u8).write_bytes(0, 64),
            [0x0f, 0x01, 0xfa] => {}
            [0x0f, 0x01, 0xfb] => std::thread::yield_now(),
            _ => {
                // Only bytes inside the faulting instruction's page are read: the next page may
                // not be mapped.
                let room = 0x1000 - (context.Rip as usize & 0xfff);
                let mut bytes = [0u8; 32];
                let n = room.min(bytes.len());
                std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
                if let Some(pass) = clwb_loop(&bytes[..n]) {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    let base = gpr(context, pass.base);
                    *base = if *base <= limit {
                        base.wrapping_add(((limit - *base) / 64 + 1) * 64)
                    } else {
                        base.wrapping_add(64)
                    };
                    let flags = cmp_flags(*base, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    return true;
                }
                if n >= 15
                    && let Some(len) = clwb_len(bytes[..15].try_into().unwrap_or([0; 15]))
                {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    return true;
                }
                let Some(len) = sse4a(code, &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: [u8; 15]) -> Option<usize> {
    let at = if code[1] & 0xf0 == 0x40 { 2 } else { 1 };
    if code[0] != 0x66 || code[at] != 0x0f || code[at + 1] != 0xae {
        return None;
    }
    let modrm = code[at + 2];
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = code[len] & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The general register numbered `n` as instructions encode it.
pub(crate) fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length.
unsafe fn sse4a(code: *const u8, xmm: &mut [M128A; 16]) -> Option<usize> {
    // SAFETY: the caller's code bytes are readable up to the instruction's end.
    let b = |i: usize| unsafe { code.add(i).read() };
    let prefix = b(0);
    let (rex, at) = if b(1) & 0xf0 == 0x40 {
        (b(1), 2)
    } else {
        (0, 1)
    };
    if !matches!(prefix, 0x66 | 0xf2) || b(at) != 0x0f || !matches!(b(at + 1), 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2);
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = b(at + 1) == 0x78;
    let (fields, len) = if immediate {
        ((b(at + 3), b(at + 4)), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 { xmm[src].Low } else { xmm[src].High as u64 };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // an instruction of the console's CPU this one lacks: emulated, the title goes on
    // SAFETY: the system passes valid exception pointers.
    if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: the faulting thread's context, for the exception being dispatched.
        let r = unsafe { crate::console_insn::emulate(&mut *(*info).ContextRecord) };
        if r != 0 {
            return r;
        }
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: as above.
    let record = unsafe { &*(*info).ExceptionRecord };
    let code = record.ExceptionCode;
    if code == CPP_EXCEPTION
        && record.NumberParameters >= 4
        && record.ExceptionInformation[0] == CPP_MAGIC
    {
        // SAFETY: live MSVC C++ throw with valid exception/context pointers.
        let summary = unsafe { format_cpp_throw(record, &*(*info).ContextRecord) };
        note_cpp_throw(&summary);
    }
    if FATAL.contains(&code) {
        // SAFETY: as above.
        unsafe { report("first-chance exception", info, false) };
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true) };
}

/// The bytes at `at` as hex, as many as the longest x86 instruction (15),
/// but none past the end of `at`'s page: the next page may not be mapped.
/// For an instruction the CPU refused, they name it (`0f 01 fd` is
/// `rdpru`), which the address alone does not.
///
/// # Safety
/// `at`'s page is readable.
unsafe fn instruction_bytes(at: usize) -> String {
    let n = (0x1000 - (at & 0xfff)).min(15);
    // SAFETY: `n` bytes from `at` stay inside its page, which the caller
    // says is readable.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, n) };
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

/// MSVC's code for a C++ `throw`, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// Formats a compact one-line summary for a first-chance MSVC C++ throw.
///
/// # Safety
/// `record` and `context` come from a live `CPP_EXCEPTION` dispatch.
unsafe fn format_cpp_throw(record: &EXCEPTION_RECORD, context: &CONTEXT) -> String {
    // SAFETY: live MSVC throw parameters.
    let what = unsafe { thrown(&record.ExceptionInformation) };
    let at = locate(record.ExceptionAddress as usize);
    // SAFETY: plain Win32 thread-ID query.
    let tid = unsafe { GetCurrentThreadId() };
    let frames: Vec<String> = unwind(*context)
        .into_iter()
        .take(RECENT_THROW_FRAMES)
        .map(|pc| locate(pc as usize))
        .collect();
    if frames.is_empty() {
        format!("{what} at {at} on thread {tid}")
    } else {
        format!("{what} at {at} on thread {tid} [{}]", frames.join(" < "))
    }
}

/// What a C++ throw threw: the decorated name of its type, then its value
/// where that names the cause (an integer, e.g. an HRESULT; a standard
/// exception's message).
///
/// # Safety
/// `p` are the parameters of a live MSVC throw (`p[0]` the magic).
unsafe fn thrown(p: &[usize]) -> String {
    if p.len() < 4 || p[2] == 0 {
        return "<rethrow>".into();
    }
    if p[3] == 0 {
        return "<unknown>".into();
    }
    // SAFETY: the throw's ThrowInfo, its RVAs relative to `p[3]`: catchable
    // type array at +12 (count, then type RVAs), each type's descriptor at
    // +4, whose decorated name starts at +16; the object is at `p[1]`.
    unsafe {
        let rva = |at: usize| (at as *const u32).read_unaligned() as usize;
        let types_rva = rva(p[2] + 12);
        if types_rva == 0 {
            return "<unknown>".into();
        }
        let types = p[3] + types_rva;
        let count = rva(types).min(64);
        if count == 0 {
            return "<unknown>".into();
        }
        let name = |i: usize| -> Option<std::borrow::Cow<'_, str>> {
            let ct_rva = rva(types + 4 + 4 * i);
            if ct_rva == 0 {
                return None;
            }
            let td_rva = rva(p[3] + ct_rva + 4);
            if td_rva == 0 {
                return None;
            }
            let descriptor = p[3] + td_rva;
            Some(
                std::ffi::CStr::from_ptr((descriptor + 16) as *const std::ffi::c_char)
                    .to_string_lossy(),
            )
        };
        let Some(first) = name(0) else {
            return "<unknown>".into();
        };
        let value = match &*first {
            // int, unsigned, long (HRESULT), unsigned long
            ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
                format!(" = {:#010x}", (p[1] as *const u32).read_unaligned())
            }
            // std::exception keeps its message after the table pointer.
            _ if p[1] != 0
                && (0..count).any(|i| name(i).is_some_and(|n| n == ".?AVexception@std@@")) =>
            {
                let message = (p[1] as *const *const std::ffi::c_char).add(1).read();
                if message.is_null() {
                    String::new()
                } else {
                    format!(": {}", std::ffi::CStr::from_ptr(message).to_string_lossy())
                }
            }
            _ => String::new(),
        };
        format!("{first}{value}")
    }
}

/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    let p = record.ExceptionInformation;
    let detail = if code == EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        // SAFETY: a live MSVC throw.
        format!(" (C++ {} thrown)", unsafe { thrown(&p) })
    } else if code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION {
        // SAFETY: the CPU refused the instruction at `at`, so it fetched it.
        format!(" (code {})", unsafe { instruction_bytes(at) })
    } else {
        String::new()
    };
    // Printed line by line (a fault while unwinding must not lose the
    // lines before it), and kept for the file.
    let mut text = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        text.push_str(&l);
        text.push('\n');
    };
    line(format!(
        "VIctory: {what} {:#010x} at {}{detail}",
        code as u32,
        locate(at)
    ));
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.Rax,
        context.Rbx,
        context.Rcx,
        context.Rdx,
        context.Rsi,
        context.Rdi,
        context.Rsp,
        context.Rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.R8,
        context.R9,
        context.R10,
        context.R11,
        context.R12,
        context.R13,
        context.R14,
        context.R15
    ));
    for (i, pc) in unwind(*context).into_iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    if to_file {
        let psos = active_pso_context();
        eprint!("{psos}");
        text.push_str(&psos);
        let gpu_ops = active_gpu_op_context();
        eprint!("{gpu_ops}");
        text.push_str(&gpu_ops);
        let runtime = runtime_state_context();
        eprint!("{runtime}");
        text.push_str(&runtime);
        let throws = recent_throws();
        eprint!("{throws}");
        text.push_str(&throws);
        let said = title_output();
        eprint!("{said}");
        text.push_str(&said);
        let _ = std::io::Write::flush(&mut std::io::stderr());
        append_to_log(&text);
        append_other_thread_stacks_once();
    }
    #[cfg(feature = "diagnostics")]
    for (address, len, file) in SAVE.get().into_iter().flatten() {
        // SAFETY: the caller of `save_on_crash` named readable memory.
        let bytes = unsafe { std::slice::from_raw_parts(*address as *const u8, *len) };
        let saved = std::fs::write(file, bytes);
        eprintln!(
            "  saved {address:#x}+{len:#x} to {} ({saved:?})",
            file.display()
        );
    }
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// [`unwind`] for any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    while frames.len() < MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        if rsp < low || rsp + 8 > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp` is inside this thread's stack.
            context.Rip = unsafe { (rsp as *const u64).read() };
            context.Rsp += 8;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// `module+rva`, or the bare address.
pub fn locate(address: usize) -> String {
    module_of(address).unwrap_or_else(|| format!("{address:#x}"))
}

fn module_of(address: usize) -> Option<String> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    Some(format!("{name}+{:#x}", address - module as usize))
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> String {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_IMAGE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    }
    let protect = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => match info.Protect & 0xff {
            PAGE_NOACCESS => "no access".into(),
            PAGE_READONLY => "read-only".into(),
            PAGE_READWRITE => "read-write".into(),
            PAGE_WRITECOPY => "copy-on-write".into(),
            PAGE_EXECUTE => "execute-only".into(),
            PAGE_EXECUTE_READ => "read-execute".into(),
            PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
            PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
            _ => format!("protection {:#x}", info.Protect),
        },
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE => format!("{protect}, in {module}"),
        _ => protect,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        RaiseException, RemoveVectoredExceptionHandler, RtlCaptureContext,
    };

    #[test]
    #[inline(never)]
    fn unwinds_like_the_system_walk() {
        // SAFETY: zeroed CONTEXT is valid; both calls write our buffers.
        let (frames, walked) = unsafe {
            // `RtlCaptureContext` wants it 16-byte aligned too.
            let mut context = Aligned16(std::mem::zeroed());
            RtlCaptureContext(&mut context.0);
            let mut walked = [null_mut(); 8];
            let n = RtlCaptureStackBackTrace(0, 8, walked.as_mut_ptr(), null_mut());
            (unwind(context.0), walked[..usize::from(n)].to_vec())
        };
        // Frame 0 differs (two call sites in this function); callers agree.
        assert!(walked.len() >= 4, "{walked:?}");
        let ours: Vec<_> = frames[1..walked.len()]
            .iter()
            .map(|&f| f as usize)
            .collect();
        let system: Vec<_> = walked[1..].iter().map(|&f| f as usize).collect();
        assert_eq!(ours, system);
    }

    #[test]
    fn memory_at_names_what_an_access_hit() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
            PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: reserves four pages of ours and commits three of them;
        // nothing reads or writes them.
        let base = unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x4000, MEM_RESERVE, PAGE_NOACCESS);
            assert!(!base.is_null());
            let page = |i: usize, protect| {
                let at = base.cast::<u8>().add(i * 0x1000).cast();
                assert!(!VirtualAlloc(at, 0x1000, MEM_COMMIT, protect).is_null());
            };
            page(1, PAGE_READONLY);
            page(2, PAGE_READWRITE | PAGE_GUARD);
            page(3, PAGE_NOACCESS);
            base as usize
        };
        assert_eq!(memory_at(base + 8), "reserved, never committed");
        assert_eq!(memory_at(base + 0x1008), "read-only");
        assert_eq!(memory_at(base + 0x2008), "a guard page");
        assert_eq!(memory_at(base + 0x3008), "no access");
        // SAFETY: releases the reservation made above.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        assert_eq!(memory_at(base + 8), "nothing mapped there");
        assert_eq!(memory_at(0), "nothing mapped there");
        assert_eq!(memory_at(usize::MAX), "outside the address space");
        // This test's own code: an image page, named by its module.
        let code = memory_at(memory_at_names_what_an_access_hit as *const () as usize);
        let named = code.starts_with("read-execute, in victory_loader-");
        assert!(named, "{code}");
    }

    /// On an Intel CPU, the real instructions go through the vectored
    /// handler. On an AMD CPU they run natively, and the tests below test
    /// the emulation.
    #[test]
    fn clwb_loops() {
        // clwb [rcx]; add rcx, 0x40; cmp rcx, rax; jbe top
        let a = clwb_loop(&[
            0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3,
        ])
        .expect("rcx loop");
        assert_eq!((a.base, a.limit, a.len), (1, 0, 13));
        // clwb [r9]; add r9, 0x40; cmp r9, rax; jbe top
        let b = clwb_loop(&[
            0x66, 0x41, 0x0f, 0xae, 0x31, 0x49, 0x83, 0xc1, 0x40, 0x49, 0x39, 0xc1, 0x76, 0xf2,
        ])
        .expect("r9 loop");
        assert_eq!((b.base, b.limit, b.len), (9, 0, 14));
        // A different stride, a jump elsewhere, or a cut-off loop is not one.
        assert!(
            clwb_loop(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x20, 0x48, 0x39, 0xc1, 0x76, 0xf3
            ])
            .is_none()
        );
        assert!(
            clwb_loop(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf0
            ])
            .is_none()
        );
        assert!(clwb_loop(&[0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40]).is_none());
        // The flags the last cmp leaves: base just past limit.
        assert_eq!(cmp_flags(0x1040, 0x1000) & 0x41, 0); // CF and ZF clear: the loop ends
        assert_eq!(cmp_flags(0x1000, 0x1000) & 0x40, 0x40);
    }

    #[test]
    fn clwb_lengths() {
        let pad = |b: &[u8]| {
            let mut c = [0u8; 15];
            c[..b.len()].copy_from_slice(b);
            c
        };
        assert_eq!(clwb_len(pad(&[0x66, 0x41, 0x0f, 0xae, 0x31])), Some(5)); // clwb [r9]
        assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0x30])), Some(4)); // clwb [rax]
        assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0x70, 0x40])), Some(5)); // clwb [rax+0x40]
        assert_eq!(
            clwb_len(pad(&[0x66, 0x0f, 0xae, 0xb0, 0, 1, 0, 0])),
            Some(8)
        ); // [rax+disp32]
        assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0x34, 0x24])), Some(5)); // clwb [rsp]
        assert_eq!(
            clwb_len(pad(&[0x66, 0x0f, 0xae, 0x35, 0, 0, 0, 0])),
            Some(8)
        ); // [rip+disp32]
        assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0x38])), None); // clflushopt, /7
        assert_eq!(clwb_len(pad(&[0x0f, 0xae, 0x30])), None); // xsaveopt, no 66
        assert_eq!(clwb_len(pad(&[0x66, 0x0f, 0xae, 0xf0])), None); // register form
    }

    #[test]
    fn clzero_zeroes_its_line_on_any_cpu() {
        report_crashes();
        #[repr(align(64))]
        struct Line([u8; 128]);
        let mut line = Line([0xff; 128]);
        let at = line.0.as_mut_ptr().wrapping_add(5); // inside the first line
        // SAFETY: clzero writes only the 64-byte line holding `at`, ours.
        unsafe { std::arch::asm!(".byte 0x0f, 0x01, 0xfc", in("rax") at) };
        assert!(line.0[..64].iter().all(|&b| b == 0));
        assert!(line.0[64..].iter().all(|&b| b == 0xff));
        // insertq xmm0, xmm1, len 16, at 16; then extrq xmm0, len 8, at 20.
        let out: u64;
        // SAFETY: touches only the named registers.
        unsafe {
            std::arch::asm!(
                "movq xmm0, {a}", "movq xmm1, {b}",
                ".byte 0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10",
                "movq {a}, xmm0",
                ".byte 0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14",
                "movq {b}, xmm0",
                a = inout(reg) 0x1111_2222_3333_4444u64 => _, b = inout(reg) 0xabcdu64 => out,
                out("xmm0") _, out("xmm1") _)
        };
        assert_eq!(out, 0xbc); // 0x1111_2222_abcd_4444 >> 20, 8 bits
        // SAFETY: monitorx/mwaitx are wait hints that write no memory.
        unsafe {
            std::arch::asm!(".byte 0x0f, 0x01, 0xfa", ".byte 0x0f, 0x01, 0xfb",
                in("rax") at, in("ecx") 0, in("edx") 0)
        };
    }

    fn reg(low: u64, high: u64) -> M128A {
        M128A {
            Low: low,
            High: high as i64,
        }
    }

    /// Gives `code` to the emulation as if it faulted with `exception` at
    /// its first byte, with `rax` and `xmm` as the saved registers. The
    /// emulation does not execute `code`, so this works on any CPU. Returns
    /// the number of bytes that the emulation skipped, or `None` if it did
    /// not emulate the instruction. `xmm` gets the saved registers after.
    fn emulate_as(exception: i32, code: &[u8], rax: u64, xmm: &mut [M128A; 16]) -> Option<u64> {
        // `int3` after the instruction, so that a decoder that reads too
        // far sees no valid bytes.
        let mut bytes = [0xcc_u8; 16];
        bytes[..code.len()].copy_from_slice(code);
        let start = bytes.as_ptr() as u64;
        // SAFETY: a zeroed record and context are valid; the emulation
        // reads only `bytes` and writes only `context` (and memory at
        // `rax` for clzero, which the caller owns).
        unsafe {
            let mut record: EXCEPTION_RECORD = std::mem::zeroed();
            record.ExceptionCode = exception;
            let mut context: CONTEXT = std::mem::zeroed();
            context.Rip = start;
            context.Rax = rax;
            context.Anonymous.FltSave.XmmRegisters = *xmm;
            let mut pointers = EXCEPTION_POINTERS {
                ExceptionRecord: &mut record,
                ContextRecord: &mut context,
            };
            let emulated = emulate_amd_only(&mut pointers);
            *xmm = context.Anonymous.FltSave.XmmRegisters;
            emulated.then(|| context.Rip - start)
        }
    }

    fn emulate(code: &[u8], rax: u64, xmm: &mut [M128A; 16]) -> Option<u64> {
        emulate_as(EXCEPTION_ILLEGAL_INSTRUCTION, code, rax, xmm)
    }

    fn low(xmm: &[M128A; 16], i: usize) -> u64 {
        xmm[i].Low
    }

    #[test]
    fn emulated_clzero_zeroes_its_line() {
        #[repr(align(64))]
        struct Line([u8; 128]);
        let mut line = Line([0xff; 128]);
        let at = line.0.as_mut_ptr().wrapping_add(5) as u64; // inside the first line
        let mut xmm = [reg(0, 0); 16];
        assert_eq!(emulate(&[0x0f, 0x01, 0xfc], at, &mut xmm), Some(3));
        assert!(line.0[..64].iter().all(|&b| b == 0));
        assert!(line.0[64..].iter().all(|&b| b == 0xff));
    }

    #[test]
    fn emulated_monitorx_and_mwaitx_are_skipped() {
        let mut xmm = [reg(1, 2); 16];
        assert_eq!(emulate(&[0x0f, 0x01, 0xfa], 0, &mut xmm), Some(3));
        assert_eq!(emulate(&[0x0f, 0x01, 0xfb], 0, &mut xmm), Some(3));
        assert!(xmm.iter().all(|r| r.Low == 1 && r.High == 2));
    }

    #[test]
    fn emulated_insertq_and_extrq_with_immediates() {
        let mut xmm = [reg(0, 0); 16];
        xmm[0] = reg(0x1111_2222_3333_4444, 0x5555);
        xmm[1] = reg(0xabcd, 0x6666);
        // insertq xmm0, xmm1, length 16, index 16
        let insertq = [0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10];
        assert_eq!(emulate(&insertq, 0, &mut xmm), Some(6));
        assert_eq!(low(&xmm, 0), 0x1111_2222_abcd_4444);
        assert_eq!((low(&xmm, 1), xmm[1].High), (0xabcd, 0x6666));
        // extrq xmm0, length 8, index 20
        let extrq = [0x66, 0x0f, 0x78, 0xc0, 0x08, 0x14];
        assert_eq!(emulate(&extrq, 0, &mut xmm), Some(6));
        assert_eq!(low(&xmm, 0), 0xbc);
    }

    #[test]
    fn emulated_insertq_and_extrq_with_fields_in_a_register() {
        let mut xmm = [reg(0, 0); 16];
        // insertq xmm0, xmm1: length and index in xmm1's high half.
        xmm[0] = reg(0x1111_2222_3333_4444, 0);
        xmm[1] = reg(0xabcd, 0x10_10);
        assert_eq!(emulate(&[0xf2, 0x0f, 0x79, 0xc1], 0, &mut xmm), Some(4));
        assert_eq!(low(&xmm, 0), 0x1111_2222_abcd_4444);
        // extrq xmm0, xmm1: length and index in xmm1's low half.
        xmm[1] = reg(0x14_08, 0);
        assert_eq!(emulate(&[0x66, 0x0f, 0x79, 0xc1], 0, &mut xmm), Some(4));
        assert_eq!(low(&xmm, 0), 0xbc);
    }

    #[test]
    fn emulated_sse4a_reaches_xmm8_to_xmm15() {
        let mut xmm = [reg(0, 0); 16];
        xmm[8] = reg(0x1111_2222_3333_4444, 0);
        xmm[9] = reg(0xabcd, 0);
        // insertq xmm8, xmm9, length 16, index 16 (REX.R and REX.B)
        let insertq = [0xf2, 0x45, 0x0f, 0x78, 0xc1, 0x10, 0x10];
        assert_eq!(emulate(&insertq, 0, &mut xmm), Some(7));
        assert_eq!(low(&xmm, 8), 0x1111_2222_abcd_4444);
        assert_eq!((low(&xmm, 0), low(&xmm, 1)), (0, 0));
        // extrq xmm9, length 8, index 4 (REX.B)
        let extrq = [0x66, 0x41, 0x0f, 0x78, 0xc1, 0x08, 0x04];
        assert_eq!(emulate(&extrq, 0, &mut xmm), Some(7));
        assert_eq!(low(&xmm, 9), 0xbc);
        assert_eq!(low(&xmm, 1), 0);
    }

    #[test]
    fn emulated_sse4a_length_0_is_64_bits() {
        let mut xmm = [reg(0, 0); 16];
        xmm[0] = reg(0x1122_3344_5566_7788, 0);
        // extrq xmm0, length 0 (64), index 0. A non-zero index with
        // length 64 goes past bit 63, and AMD leaves that result undefined.
        assert_eq!(
            emulate(&[0x66, 0x0f, 0x78, 0xc0, 0x00, 0x00], 0, &mut xmm),
            Some(6)
        );
        assert_eq!(low(&xmm, 0), 0x1122_3344_5566_7788);
        // insertq xmm0, xmm1, length 0 (64), index 0
        xmm[1] = reg(0xdead_beef_cafe_f00d, 0);
        assert_eq!(
            emulate(&[0xf2, 0x0f, 0x78, 0xc1, 0x00, 0x00], 0, &mut xmm),
            Some(6)
        );
        assert_eq!(low(&xmm, 0), 0xdead_beef_cafe_f00d);
    }

    #[test]
    fn other_instructions_and_exceptions_are_not_emulated() {
        let mut xmm = [reg(0, 0); 16];
        assert_eq!(emulate(&[0x0f, 0x0b], 0, &mut xmm), None); // ud2
        // extrq with a memory operand, which does not exist
        assert_eq!(emulate(&[0x66, 0x0f, 0x79, 0x00], 0, &mut xmm), None);
        // extrq with immediates needs ModRM.reg 0
        let bad_extrq = [0x66, 0x0f, 0x78, 0xc8, 0x08, 0x14];
        assert_eq!(emulate(&bad_extrq, 0, &mut xmm), None);
        // a clzero that did not cause an illegal instruction
        let clzero = [0x0f, 0x01, 0xfc];
        assert_eq!(
            emulate_as(EXCEPTION_ACCESS_VIOLATION, &clzero, 0, &mut xmm),
            None
        );
    }

    #[test]
    fn instruction_bytes_stop_at_the_end_of_their_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        // rdpru, then the next instruction (mov rcx, rax) and padding.
        let mut code = [0x90_u8; 16];
        code[..6].copy_from_slice(&[0x0f, 0x01, 0xfd, 0x48, 0x89, 0xc1]);
        // SAFETY: two fresh pages of ours, the second made unreadable, so a
        // read past the end of the first faults.
        unsafe {
            let page = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!page.is_null());
            let mut old = 0;
            let guard = page.add(0x1000).cast();
            assert_ne!(VirtualProtect(guard, 0x1000, PAGE_NOACCESS, &mut old), 0);
            page.copy_from_nonoverlapping(code.as_ptr(), code.len());
            let whole = "0f 01 fd 48 89 c1 90 90 90 90 90 90 90 90 90";
            assert_eq!(instruction_bytes(page as usize), whole);
            // The page's last three bytes: rdpru, and nothing read after it.
            let end = page.add(0x1000 - 3);
            end.copy_from_nonoverlapping(code.as_ptr(), 3);
            assert_eq!(instruction_bytes(end as usize), "0f 01 fd");
            VirtualFree(page.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    #[inline(never)]
    fn direct_crt_abort_child() {
        let Some(case) = std::env::var("VICTORY_SIGABRT_TEST_CASE").ok() else {
            return;
        };
        let log = std::env::var_os("VICTORY_SIGABRT_TEST_LOG").expect("log path");
        log_crashes_to(log.into());
        report_crashes();
        note_title_output("sentinel debug output before host abort");
        match case.as_str() {
            "ucrtbase" => {
                // SAFETY: `report_crashes()` ensured `ucrtbase.dll` is loaded;
                // invoke host `ucrtbase.dll!abort()` directly via GetProcAddress,
                // completely bypassing HLE IAT resolution.
                unsafe {
                    let module = GetModuleHandleA(c"ucrtbase.dll".as_ptr().cast());
                    assert!(!module.is_null(), "ucrtbase.dll not loaded");
                    let proc = GetProcAddress(module, c"abort".as_ptr().cast())
                        .expect("ucrtbase.dll!abort");
                    let host_abort: unsafe extern "C" fn() -> ! = std::mem::transmute(proc);
                    host_abort();
                }
            }
            "msvcrt" => {
                // SAFETY: `report_crashes()` ensured `msvcrt.dll` is loaded;
                // invoke host `msvcrt.dll!abort()` directly via GetProcAddress.
                unsafe {
                    let module = GetModuleHandleA(c"msvcrt.dll".as_ptr().cast());
                    assert!(!module.is_null(), "msvcrt.dll not loaded");
                    let proc = GetProcAddress(module, c"abort".as_ptr().cast())
                        .expect("msvcrt.dll!abort");
                    let host_abort: unsafe extern "C" fn() -> ! = std::mem::transmute(proc);
                    host_abort();
                }
            }
            other => panic!("unknown SIGABRT test case: {other}"),
        }
    }

    #[test]
    fn direct_ucrtbase_abort_writes_sigabrt_and_stack_to_crash_log() {
        for (case, crt_frame) in [("ucrtbase", "ucrtbase.dll+0x"), ("msvcrt", "msvcrt.dll+0x")] {
            let dir = tempfile::tempdir().unwrap();
            let log = dir.path().join("crashes.log");
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "crash::tests::direct_crt_abort_child",
                    "--nocapture",
                ])
                .env("VICTORY_SIGABRT_TEST_CASE", case)
                .env("VICTORY_SIGABRT_TEST_LOG", &log)
                .output()
                .unwrap();
            let log_text = std::fs::read_to_string(&log).unwrap_or_default();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(
                out.status.code(),
                Some(3),
                "{case}: expected CRT abort exit code 3; stderr={stderr:?} log={log_text:?}"
            );
            let needle = "VIctory: process received SIGABRT (signal 22) on thread ";
            assert!(
                log_text.contains(needle),
                "{case}: missing SIGABRT header in crashes.log: {log_text:?} (stderr={stderr:?})"
            );
            assert!(
                log_text.contains(crt_frame),
                "{case}: missing {crt_frame} frame in crashes.log: {log_text:?}"
            );
            assert!(
                log_text.contains("victory_loader-"),
                "{case}: missing caller module frame in crashes.log: {log_text:?}"
            );
            assert!(
                log_text.contains("title said: sentinel debug output before host abort"),
                "{case}: missing recent title debug output in crashes.log: {log_text:?}"
            );
            assert!(
                stderr.contains(needle),
                "{case}: stderr was not flushed with SIGABRT record: {stderr:?}"
            );
            assert!(
                stderr.contains(crt_frame),
                "{case}: stderr missing {crt_frame} frame: {stderr:?}"
            );
            assert_eq!(
                log_text.matches(needle).count(),
                1,
                "{case}: expected single SIGABRT entry: {log_text:?}"
            );
        }
    }

    #[test]
    fn x86_prologue_decoder_handles_ntdll_prologues_and_rejects_unsafe_rip_relative() {
        // GE-Proton RtlExitUserProcess: 13 bytes before the RIP-relative lea.
        let ge_rtl_exit = [
            0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8d, 0x6c, 0x24, 0x20, 0x89, 0xcb, 0x48,
            0x8d, 0x0d, 0x9c, 0x6e, 0x05, 0x00,
        ];
        let ge = build_trampoline_prologue(&ge_rtl_exit, 0x1_7002_4570, HOOK_PATCH_LEN)
            .expect("GE-Proton RtlExitUserProcess prologue");
        assert_eq!(ge.copied_len, 13);
        assert_eq!(ge.trampoline, ge_rtl_exit[..13]);

        // System Wine RtlExitUserProcess: 7 bytes + RIP-relative `lea rcx, [rip + 0x5b772]`.
        let wine_rtl_exit = [
            0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xcb, 0x48, 0x8d, 0x0d, 0x72, 0xb7, 0x05, 0x00,
            0xe8, 0xdd, 0xf8, 0xff, 0xff,
        ];
        let base = 0x1_7002_7ce0usize;
        let wine = build_trampoline_prologue(&wine_rtl_exit, base, HOOK_PATCH_LEN)
            .expect("Wine RtlExitUserProcess prologue");
        assert_eq!(wine.copied_len, 14);
        let mut expected_tramp = wine_rtl_exit[..7].to_vec();
        expected_tramp.extend_from_slice(&[0x48, 0xb9]);
        expected_tramp.extend_from_slice(&((base as u64) + 14 + 0x5b772).to_le_bytes());
        assert_eq!(wine.trampoline, expected_tramp);

        // Wine / GE-Proton / Windows NtTerminateProcess syscall stub: 16 bytes, absolute SIB disp32.
        let nt_term = [
            0x4c, 0x8b, 0xd1, 0xb8, 0x2c, 0x00, 0x00, 0x00, 0xf6, 0x04, 0x25, 0x08, 0x03, 0xfe,
            0x7f, 0x01, 0x75, 0x03, 0x0f, 0x05, 0xc3,
        ];
        let term = build_trampoline_prologue(&nt_term, 0x1_7000_ef80, HOOK_PATCH_LEN)
            .expect("NtTerminateProcess prologue");
        assert_eq!(term.copied_len, 16);
        assert_eq!(term.trampoline, nt_term[..16]);

        // Non-LEA RIP-relative instruction (`mov rax, [rip + 0x1234]`) must be rejected.
        let rip_mov = [
            0x48, 0x8b, 0x05, 0x34, 0x12, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        assert!(build_trampoline_prologue(&rip_mov, 0x1_7000_0000, HOOK_PATCH_LEN).is_none());

        // Relative call / jmp inside the patched region must be rejected.
        let rel_call = [
            0x55, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        ];
        assert!(build_trampoline_prologue(&rel_call, 0x1_7000_0000, HOOK_PATCH_LEN).is_none());
        let rel_jmp = [0xeb, 0x05, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90];
        assert!(build_trampoline_prologue(&rel_jmp, 0x1_7000_0000, HOOK_PATCH_LEN).is_none());
    }

    #[test]
    fn recent_throws_ring_buffer_keeps_last_four_and_handles_rethrow() {
        // SAFETY: `p[2] == 0` is a C++ `throw;` rethrow; must never dereference null.
        assert_eq!(unsafe { thrown(&[CPP_MAGIC, 0, 0, 0]) }, "<rethrow>");
        {
            RECENT_THROWS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        }
        for i in 1..=5 {
            note_cpp_throw(&format!("throw-{i}"));
        }
        let formatted = recent_throws();
        assert!(!formatted.contains("throw-1"), "{formatted}");
        for i in 2..=5 {
            assert!(
                formatted.contains(&format!("  recent C++ throw: throw-{i}\n")),
                "{formatted}"
            );
        }
        RECENT_THROWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    #[inline(never)]
    fn raise_synthetic_cpp_exception() {
        #[repr(C)]
        struct FakeStdException {
            vtbl: usize,
            what: *const std::ffi::c_char,
        }
        unsafe extern "system" fn swallow_cpp_throw(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: valid exception pointer from Windows exception dispatch.
            if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == CPP_EXCEPTION {
                return -1; // EXCEPTION_CONTINUE_EXECUTION
            }
            EXCEPTION_CONTINUE_SEARCH
        }

        let mut buf = [0u8; 0x100];
        let write_u32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        // ThrowInfo at +0x00 -> CatchableTypeArray at +0x20.
        write_u32(&mut buf, 0x0c, 0x20);
        // CatchableTypeArray at +0x20: 2 entries (+0x40 and +0x60).
        write_u32(&mut buf, 0x20, 2);
        write_u32(&mut buf, 0x24, 0x40);
        write_u32(&mut buf, 0x28, 0x60);
        // CatchableType 0 (+0x40) -> TypeDescriptor 0 (+0x80).
        write_u32(&mut buf, 0x44, 0x80);
        // CatchableType 1 (+0x60) -> TypeDescriptor 1 (+0xc0).
        write_u32(&mut buf, 0x64, 0xc0);
        let rt_name = b".?AVruntime_error@std@@\0";
        buf[0x80 + 16..0x80 + 16 + rt_name.len()].copy_from_slice(rt_name);
        let std_name = b".?AVexception@std@@\0";
        buf[0xc0 + 16..0xc0 + 16 + std_name.len()].copy_from_slice(std_name);

        let obj = FakeStdException {
            vtbl: 0,
            what: c"synthetic C++ failure".as_ptr(),
        };
        let base = buf.as_ptr() as usize;
        let params = [
            CPP_MAGIC,
            (&raw const obj) as usize,
            base,
            base,
        ];
        // SAFETY: `swallow_cpp_throw` is appended after `crash::handler`, so our
        // VEH observes and records the continuable throw first before resuming.
        unsafe {
            let cookie = AddVectoredExceptionHandler(0, Some(swallow_cpp_throw));
            assert!(!cookie.is_null());
            RaiseException(CPP_EXCEPTION as u32, 0, params.len() as u32, params.as_ptr());
            RemoveVectoredExceptionHandler(cookie);
        }
    }

    #[test]
    #[inline(never)]
    fn ntdll_exit_hooks_and_cpp_throw_child() {
        let Some(case) = std::env::var("VICTORY_NTDLL_TEST_CASE").ok() else {
            return;
        };
        let log = std::env::var_os("VICTORY_NTDLL_TEST_LOG").expect("log path");
        log_crashes_to(log.into());
        report_crashes();
        note_title_output("sentinel debug output before ntdll exit");
        match case.as_str() {
            "rtl_exit" => {
                // SAFETY: direct call to `ntdll.dll!RtlExitUserProcess(3)` bypassing HLE IAT.
                unsafe {
                    let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                    assert!(!ntdll.is_null());
                    let proc = GetProcAddress(ntdll, c"RtlExitUserProcess".as_ptr().cast())
                        .expect("ntdll.dll!RtlExitUserProcess");
                    let rtl_exit: unsafe extern "system" fn(u32) -> ! = std::mem::transmute(proc);
                    rtl_exit(3);
                }
            }
            "terminate_process" => {
                // SAFETY: direct call to `kernel32.dll!TerminateProcess(-1, 3)` bypassing HLE IAT.
                unsafe {
                    let kernel32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
                    assert!(!kernel32.is_null());
                    let proc = GetProcAddress(kernel32, c"TerminateProcess".as_ptr().cast())
                        .expect("kernel32.dll!TerminateProcess");
                    let terminate: unsafe extern "system" fn(*mut c_void, u32) -> i32 =
                        std::mem::transmute(proc);
                    terminate((-1isize) as *mut c_void, 3);
                }
            }
            "cpp_throw_then_rtl_exit" => {
                raise_synthetic_cpp_exception();
                // SAFETY: direct call to `ntdll.dll!RtlExitUserProcess(3)` after synthetic throw.
                unsafe {
                    let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                    assert!(!ntdll.is_null());
                    let proc = GetProcAddress(ntdll, c"RtlExitUserProcess".as_ptr().cast())
                        .expect("ntdll.dll!RtlExitUserProcess");
                    let rtl_exit: unsafe extern "system" fn(u32) -> ! = std::mem::transmute(proc);
                    rtl_exit(3);
                }
            }
            other => panic!("unknown ntdll test case: {other}"),
        }
    }

    #[test]
    fn ntdll_exit_hooks_capture_direct_exit_terminate_and_cpp_throw() {
        for (case, expected_api, expect_cpp_throw) in [
            ("rtl_exit", "RtlExitUserProcess", false),
            ("terminate_process", "NtTerminateProcess", false),
            ("cpp_throw_then_rtl_exit", "RtlExitUserProcess", true),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let log = dir.path().join("crashes.log");
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "crash::tests::ntdll_exit_hooks_and_cpp_throw_child",
                    "--nocapture",
                ])
                .env("VICTORY_NTDLL_TEST_CASE", case)
                .env("VICTORY_NTDLL_TEST_LOG", &log)
                .output()
                .unwrap();
            let log_text = std::fs::read_to_string(&log).unwrap_or_default();
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(
                out.status.code(),
                Some(3),
                "{case}: expected exit code 3; stderr={stderr:?} log={log_text:?}"
            );
            let needle = format!("VIctory: ntdll process exit via {expected_api}(");
            assert!(
                log_text.contains(&needle),
                "{case}: missing {needle:?} in crashes.log: {log_text:?} (stderr={stderr:?})"
            );
            assert!(
                log_text.contains("victory_loader-") && log_text.contains("+0x"),
                "{case}: missing module+rva stack in crashes.log: {log_text:?}"
            );
            assert!(
                log_text.contains("title said: sentinel debug output before ntdll exit"),
                "{case}: missing recent title debug output in crashes.log: {log_text:?}"
            );
            assert!(
                stderr.contains(&needle),
                "{case}: stderr was not flushed with ntdll exit record: {stderr:?}"
            );
            assert_eq!(
                log_text.matches("VIctory: ntdll process exit via ").count(),
                1,
                "{case}: expected single ntdll exit entry: {log_text:?}"
            );
            if expect_cpp_throw {
                assert!(
                    log_text.contains(
                        "recent C++ throw: .?AVruntime_error@std@@: synthetic C++ failure"
                    ),
                    "{case}: missing captured C++ throw in crashes.log: {log_text:?}"
                );
                assert!(
                    stderr.contains(
                        "recent C++ throw: .?AVruntime_error@std@@: synthetic C++ failure"
                    ),
                    "{case}: missing captured C++ throw in stderr: {stderr:?}"
                );
            }
        }
    }

    #[test]
    fn active_pso_breadcrumbs_are_formatted_into_crash_reports() {
        fn fake_provider(tid: u32) -> Vec<String> {
            vec![format!(
                "active PSO (tid={tid} current): kind=graphics pipe=0x572d9db0 key=00112233445566778899aabbccddeeff vs=ed734c953c0eac78 ps=85ed05c1914e0874"
            )]
        }

        let prev =
            ACTIVE_PSO_PROVIDER.swap(fake_provider as *const () as usize, Ordering::AcqRel);
        let formatted = active_pso_context();
        // SAFETY: plain Win32 thread-ID query.
        let tid = unsafe { GetCurrentThreadId() };
        assert!(
            formatted.contains(&format!(
                "  active PSO (tid={tid} current): kind=graphics pipe=0x572d9db0"
            )),
            "unexpected active PSO formatting: {formatted:?}"
        );
        assert!(
            formatted.contains("vs=ed734c953c0eac78 ps=85ed05c1914e0874"),
            "missing stage hashes: {formatted:?}"
        );

        // Verify `report(..., true)` also writes active PSO lines cleanly when
        // LOG is configured via a child process.
        ACTIVE_PSO_PROVIDER.store(prev, Ordering::Release);
    }

    #[test]
    fn active_pso_breadcrumb_reaches_crashes_log_via_log_crash_and_report() {
        if let Some(log) = std::env::var_os("VICTORY_ACTIVE_PSO_CRASH_LOG") {
            fn fake_provider(tid: u32) -> Vec<String> {
                vec![
                    format!(
                        "active PSO (tid={tid} current): kind=graphics pipe=0x572d9db0 key=abcdef0123456789abcdef0123456789 vs=ed734c953c0eac78 ps=85ed05c1914e0874"
                    ),
                    "active PSO (tid=999): kind=compute pipe=0x1234 key=00000000000000000000000000000001 cs=1122334455667788".to_owned(),
                ]
            }
            log_crashes_to(log.into());
            set_active_pso_provider(fake_provider);
            log_crash("VIctory: synthetic active PSO crash test");
            // SAFETY: zeroed record + live context for `report(..., true)`.
            unsafe {
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
                record.ExceptionAddress =
                    active_pso_breadcrumb_reaches_crashes_log_via_log_crash_and_report as *const ()
                        as *mut c_void;
                let mut context = Aligned16(std::mem::zeroed());
                RtlCaptureContext(&mut context.0);
                let ptrs = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context.0,
                };
                report("synthetic unhandled exception", &ptrs, true);
            }
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("crashes.log");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "crash::tests::active_pso_breadcrumb_reaches_crashes_log_via_log_crash_and_report",
                "--nocapture",
            ])
            .env("VICTORY_ACTIVE_PSO_CRASH_LOG", &log)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out.status);
        let log_text = std::fs::read_to_string(&log).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            log_text
                .matches("vs=ed734c953c0eac78 ps=85ed05c1914e0874")
                .count(),
            2,
            "expected breadcrumb in both log_crash and report(..., true): {log_text:?}"
        );
        assert!(
            log_text.contains("active PSO (tid=999): kind=compute"),
            "missing sibling thread PSO breadcrumb: {log_text:?}"
        );
        assert_eq!(
            stderr
                .matches("vs=ed734c953c0eac78 ps=85ed05c1914e0874")
                .count(),
            2,
            "expected breadcrumb in stderr for both paths: {stderr:?}"
        );
    }

    #[test]
    fn active_gpu_op_breadcrumb_reaches_crashes_log_via_log_crash_and_report() {
        if let Some(log) = std::env::var_os("VICTORY_ACTIVE_GPU_OP_CRASH_LOG") {
            fn fake_pso(tid: u32) -> Vec<String> {
                vec![format!(
                    "active PSO (tid={tid} current): kind=compute pipe=0x1111 key=00000000000000000000000000000002 cs=abcdef0123456789"
                )]
            }
            fn fake_gpu_op(tid: u32) -> Vec<String> {
                vec![
                    format!(
                        "active GPU op (tid={tid} current): execute_wait(submitted=42, completed=41, lists=11, elapsed_ms=5001)"
                    ),
                    "active GPU op (tid=777): present(frame=3203)".to_owned(),
                ]
            }
            log_crashes_to(log.into());
            set_active_pso_provider(fake_pso);
            set_active_gpu_op_provider(fake_gpu_op);
            log_crash("VIctory: synthetic active GPU op crash test");
            // SAFETY: zeroed record + live context for `report(..., true)`.
            unsafe {
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
                record.ExceptionAddress =
                    active_gpu_op_breadcrumb_reaches_crashes_log_via_log_crash_and_report
                        as *const () as *mut c_void;
                let mut context = Aligned16(std::mem::zeroed());
                RtlCaptureContext(&mut context.0);
                let ptrs = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context.0,
                };
                report("synthetic unhandled exception", &ptrs, true);
            }
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("crashes.log");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "crash::tests::active_gpu_op_breadcrumb_reaches_crashes_log_via_log_crash_and_report",
                "--nocapture",
            ])
            .env("VICTORY_ACTIVE_GPU_OP_CRASH_LOG", &log)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out.status);
        let log_text = std::fs::read_to_string(&log).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            log_text
                .matches("execute_wait(submitted=42, completed=41, lists=11, elapsed_ms=5001)")
                .count(),
            2,
            "expected GPU op breadcrumb in both log_crash and report(..., true): {log_text:?}"
        );
        assert!(
            log_text.contains("active GPU op (tid=777): present(frame=3203)"),
            "missing sibling thread GPU op breadcrumb: {log_text:?}"
        );
        assert!(
            log_text.contains("cs=abcdef0123456789"),
            "missing active PSO breadcrumb alongside active GPU op: {log_text:?}"
        );
        assert_eq!(
            stderr
                .matches("execute_wait(submitted=42, completed=41, lists=11, elapsed_ms=5001)")
                .count(),
            2,
            "expected GPU op breadcrumb in stderr for both paths: {stderr:?}"
        );
    }

    #[test]
    fn fatal_crash_and_unhandled_report_dump_parked_threads_and_runtime_state_once() {
        if let Some(log) = std::env::var_os("VICTORY_FATAL_STACK_TEST_LOG") {
            fn fake_gpu_state(_tid: u32) -> Vec<String> {
                vec!["synthetic-gpu-state: waiters=1".to_owned()]
            }
            fn fake_hle_state(_tid: u32) -> Vec<String> {
                vec!["synthetic-hle-state: lanes=2".to_owned()]
            }
            let (id_tx, id_rx) = std::sync::mpsc::channel();
            let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
            let parked = std::thread::Builder::new()
                .name("crash-parked-worker".into())
                .spawn(move || {
                    // SAFETY: plain Win32 thread-ID query.
                    id_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                    let _ = stop_rx.recv();
                })
                .unwrap();
            let tid = id_rx.recv().unwrap();
            println!("PARKED_TID={tid}");
            std::thread::sleep(std::time::Duration::from_millis(10));
            log_crashes_to(log.into());
            set_gpu_state_provider(fake_gpu_state);
            set_hle_state_provider(fake_hle_state);
            // SAFETY: zeroed record + live context for `report(..., true)`.
            unsafe {
                let mut record: EXCEPTION_RECORD = std::mem::zeroed();
                record.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
                record.ExceptionAddress =
                    fatal_crash_and_unhandled_report_dump_parked_threads_and_runtime_state_once
                        as *const () as *mut c_void;
                let mut context = Aligned16(std::mem::zeroed());
                RtlCaptureContext(&mut context.0);
                let ptrs = EXCEPTION_POINTERS {
                    ExceptionRecord: &mut record,
                    ContextRecord: &mut context.0,
                };
                report("synthetic unhandled exception", &ptrs, true);
            }
            record_ntdll_exit("NtTerminateProcess", "0xffffffffffffffff", -1073741819);
            let _ = stop_tx.send(());
            parked.join().unwrap();
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("crashes.log");
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "crash::tests::fatal_crash_and_unhandled_report_dump_parked_threads_and_runtime_state_once",
                "--nocapture",
            ])
            .env("VICTORY_FATAL_STACK_TEST_LOG", &log)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let tid: u32 = stdout
            .lines()
            .find_map(|l| l.strip_prefix("PARKED_TID="))
            .expect("missing PARKED_TID in stdout")
            .trim()
            .parse()
            .unwrap();
        let log_text = std::fs::read_to_string(&log).unwrap_or_default();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            log_text.matches("VIctory: stacks of ").count(),
            1,
            "expected single sibling-thread stack dump across report + ntdll exit: {log_text:?}"
        );
        assert!(
            log_text.contains(&format!("  thread {tid} ")),
            "missing parked thread {tid} in crashes.log: {log_text:?}"
        );
        assert!(log_text.contains("    #0 "), "missing stack frame: {log_text:?}");
        assert_eq!(
            log_text.matches("synthetic-gpu-state: waiters=1").count(),
            2,
            "missing runtime GPU breadcrumb across both entries: {log_text:?}"
        );
        assert_eq!(
            log_text.matches("synthetic-hle-state: lanes=2").count(),
            2,
            "missing runtime HLE breadcrumb across both entries: {log_text:?}"
        );
        assert!(
            stderr.contains(&format!("  thread {tid} ")),
            "missing parked thread in stderr: {stderr:?}"
        );
    }
}
