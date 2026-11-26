//! Lock-free, heap-free stack dumper for live stalls (`VICTORY_STALL_DUMP_SECS`)
//! and scheduled snapshots (`VICTORY_STACKS`).
//!
//! Every thread is suspended only long enough to read its `CONTEXT` and copy its
//! committed, non-guard stack bytes into a pre-allocated `VirtualAlloc` buffer.
//! Thread enumeration (`NtQuerySystemInformation`), thread names
//! (`ThreadNameInformation`), module resolution (`VirtualQuery` +
//! `NtQueryVirtualMemory(MemoryMappedFilenameInformation)`), PE64 `.pdata`
//! unwinding (`ReadProcessMemory`), and stderr output (raw `WriteFile` on
//! `STD_ERROR_HANDLE`) bypass `GetProcessHeap()`, Rust's `StderrLock`, and
//! Wine's loader/unwind critical sections so a freeze on any of those locks can
//! still dump every thread's stack.

use std::ffi::c_void;
use std::fmt::Write as _;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::time::Duration;

use windows_sys::Wdk::Storage::FileSystem::NtQueryVirtualMemory;
use windows_sys::Wdk::System::SystemInformation::{
    NtQuerySystemInformation, SystemProcessInformation,
};
use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadNameInformation,
    ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, HANDLE, INVALID_HANDLE_VALUE, STATUS_INFO_LENGTH_MISMATCH, UNICODE_STRING,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_APPEND_DATA, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, FILE_SHARE_WRITE,
    FlushFileBuffers, OPEN_ALWAYS, WriteFile,
};
use windows_sys::Win32::System::Console::{GetStdHandle, STD_ERROR_HANDLE};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, PAGE_WRITECOPY, VirtualAlloc, VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};
use windows_sys::Win32::System::WindowsProgramming::{
    SYSTEM_PROCESS_INFORMATION, SYSTEM_THREAD_INFORMATION,
};

use crate::crash::MAX_FRAMES;

/// Initial size of the `NtQuerySystemInformation(SystemProcessInformation)` buffer (`1 MiB`).
const SYSINFO_BYTES: usize = 1024 * 1024;
/// Upper bound when retrying `SystemProcessInformation` on `STATUS_INFO_LENGTH_MISMATCH` (`16 MiB`).
const SYSINFO_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum stack snapshot captured per thread while suspended (`512 KiB`).
const SNAPSHOT_BYTES: usize = 512 * 1024;
/// Fallback stack capture cap when `Rsp` lies outside TEB bounds (`64 KiB`).
const FALLBACK_STACK_BYTES: usize = 64 * 1024;
/// In-memory copy of the dump written to `stall-dump.log` after stderr finishes (`512 KiB`).
const REPORT_BYTES: usize = 512 * 1024;
/// Maximum number of threads captured in one dump.
const MAX_THREADS: usize = 256;
/// Fixed per-line staging buffer flushed to raw stderr on each newline.
const LINE_BUF_BYTES: usize = 1024;
/// `MemoryMappedFilenameInformation` / `MemorySectionName` (`MEMORY_INFORMATION_CLASS`).
const MEMORY_MAPPED_FILENAME_INFORMATION: i32 = 2;

const PROC_SIZE: usize = size_of::<SYSTEM_PROCESS_INFORMATION>();
const THREAD_SIZE: usize = size_of::<SYSTEM_THREAD_INFORMATION>();
const _: () = assert!(PROC_SIZE == 0x100);
const _: () = assert!(THREAD_SIZE == 0x50);

/// Reads `VICTORY_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("VICTORY_STACKS") else {
        return;
    };
    let mut times: Vec<f64> = list
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    times.sort_by(f64::total_cmp);
    let Some(mut dumper) = StallDumper::new(None) else {
        return;
    };
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for t in times {
            let at = Duration::from_secs_f64(t.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dumper.dump_threads_only();
        }
    });
}

/// Prints every other thread's stack directly to raw stderr without taking
/// Rust's `StderrLock` or allocating from `GetProcessHeap()` during the dump.
pub fn dump_stacks() {
    if let Some(mut dumper) = StallDumper::new(None) {
        dumper.dump_threads_only();
    }
}

/// Page-backed scratch buffer allocated directly from the OS (`VirtualAlloc`),
/// bypassing `GetProcessHeap()`.
struct VirtualBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `VirtualBuf` uniquely owns its private `VirtualAlloc` region and is
// only accessed through `&mut self`.
unsafe impl Send for VirtualBuf {}

impl VirtualBuf {
    fn new(len: usize) -> Option<Self> {
        if len == 0 {
            return None;
        }
        // SAFETY: private committed RW allocation owned solely by this struct.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr: ptr.cast(),
                len,
            })
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` is committed and readable/writable for `self.len` bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for VirtualBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` came from `VirtualAlloc(..., MEM_RESERVE | MEM_COMMIT, ...)`.
            unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
        }
    }
}

/// Reusable stack dumper whose scratch buffers are allocated once at startup so
/// dumping during a stall touches neither `GetProcessHeap()` nor `StderrLock`.
pub struct StallDumper {
    sysinfo_buf: VirtualBuf,
    stack_buf: VirtualBuf,
    report_buf: VirtualBuf,
    log_path_wide: Option<Vec<u16>>,
}

impl StallDumper {
    /// Pre-allocates OS-backed scratch buffers and optionally pre-encodes the
    /// path of a log file (such as `stall-dump.log`) to append after writing
    /// to stderr.
    pub fn new(log_path: Option<&Path>) -> Option<Self> {
        let sysinfo_buf = VirtualBuf::new(SYSINFO_BYTES)?;
        let stack_buf = VirtualBuf::new(SNAPSHOT_BYTES)?;
        let report_buf = VirtualBuf::new(REPORT_BYTES)?;
        let log_path_wide = log_path.map(|p| {
            p.as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect()
        });
        Some(Self {
            sysinfo_buf,
            stack_buf,
            report_buf,
            log_path_wide,
        })
    }

    /// Dumps every other thread's stack framed with a stall header/footer.
    ///
    /// Streams each line immediately to raw `STD_ERROR_HANDLE` via `WriteFile`
    /// first, then appends the buffered copy to `log_path` if configured.
    pub fn dump(&mut self, uptime: Duration, stalled: Duration, frame: u64) {
        // SAFETY: reads `PEB->ProcessParameters->StandardError` without locks or heap.
        let stderr = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
        let mut w = DumpWriter::new(stderr, self.report_buf.as_mut_slice());
        let up_tenths = uptime.as_millis() / 100;
        let st_tenths = stalled.as_millis() / 100;
        let _ = writeln!(
            w,
            "\n=== STALL DUMP uptime={}.{}s stalled={}.{}s frame={frame} ===",
            up_tenths / 10,
            up_tenths % 10,
            st_tenths / 10,
            st_tenths % 10,
        );
        dump_all_threads_into(
            &mut w,
            self.sysinfo_buf.as_mut_slice(),
            self.stack_buf.as_mut_slice(),
        );
        let _ = writeln!(w, "=== END STALL DUMP ===");
        w.flush_line();

        if let Some(wide) = &self.log_path_wide {
            append_raw_file(wide, w.report_bytes());
        }
    }

    /// Dumps every other thread's stack directly to raw stderr without stall framing.
    pub fn dump_threads_only(&mut self) {
        // SAFETY: reads `PEB->ProcessParameters->StandardError` without locks or heap.
        let stderr = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
        let mut w = DumpWriter::new(stderr, self.report_buf.as_mut_slice());
        dump_all_threads_into(
            &mut w,
            self.sysinfo_buf.as_mut_slice(),
            self.stack_buf.as_mut_slice(),
        );
        w.flush_line();
    }
}

/// Zero-allocation line-buffered writer targeting raw `WriteFile` on stderr
/// plus an in-memory fixed copy for optional `stall-dump.log` persistence.
struct DumpWriter<'a> {
    stderr: HANDLE,
    line: [u8; LINE_BUF_BYTES],
    line_len: usize,
    report: &'a mut [u8],
    report_len: usize,
    truncated: bool,
}

impl<'a> DumpWriter<'a> {
    fn new(stderr: HANDLE, report: &'a mut [u8]) -> Self {
        Self {
            stderr,
            line: [0u8; LINE_BUF_BYTES],
            line_len: 0,
            report,
            report_len: 0,
            truncated: false,
        }
    }

    fn flush_line(&mut self) {
        if self.line_len > 0 {
            write_all_raw(self.stderr, &self.line[..self.line_len]);
            self.line_len = 0;
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        let room = self.report.len().saturating_sub(self.report_len);
        if room > 0 {
            let take = bytes.len().min(room);
            self.report[self.report_len..self.report_len + take].copy_from_slice(&bytes[..take]);
            self.report_len += take;
            if take < bytes.len() {
                self.truncated = true;
            }
        } else if !bytes.is_empty() {
            self.truncated = true;
        }

        for &b in bytes {
            if self.line_len == self.line.len() {
                self.flush_line();
            }
            self.line[self.line_len] = b;
            self.line_len += 1;
            if b == b'\n' {
                self.flush_line();
            }
        }
    }

    fn write_utf16_sanitized(&mut self, units: &[u16]) {
        let mut enc = [0u8; 4];
        for decoded in char::decode_utf16(units.iter().copied()) {
            let ch = match decoded {
                Ok(c) if !c.is_control() => c,
                Ok(_) => ' ',
                Err(_) => '\u{FFFD}',
            };
            let s = ch.encode_utf8(&mut enc);
            self.push_bytes(s.as_bytes());
        }
    }

    fn report_bytes(&self) -> &[u8] {
        &self.report[..self.report_len]
    }
}

impl core::fmt::Write for DumpWriter<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.push_bytes(s.as_bytes());
        Ok(())
    }
}

fn write_all_raw(handle: HANDLE, mut bytes: &[u8]) {
    if handle.is_null() || handle == INVALID_HANDLE_VALUE {
        return;
    }
    while !bytes.is_empty() {
        let chunk = bytes.len().min(u32::MAX as usize) as u32;
        let mut written = 0u32;
        // SAFETY: `handle` is open and `bytes` is valid for `chunk` bytes.
        let ok = unsafe {
            WriteFile(
                handle,
                bytes.as_ptr(),
                chunk,
                &mut written,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 || written == 0 {
            break;
        }
        bytes = &bytes[written as usize..];
    }
}

fn append_raw_file(path_wide_nul: &[u16], bytes: &[u8]) {
    if path_wide_nul.is_empty() || *path_wide_nul.last().unwrap_or(&1) != 0 {
        return;
    }
    // SAFETY: `path_wide_nul` is NUL-terminated UTF-16; opens or creates the
    // file in append-only mode without touching Rust's heap or `std::fs`.
    let handle = unsafe {
        CreateFileW(
            path_wide_nul.as_ptr(),
            FILE_APPEND_DATA,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return;
    }
    write_all_raw(handle, bytes);
    // SAFETY: `handle` was opened above.
    unsafe {
        FlushFileBuffers(handle);
        CloseHandle(handle);
    }
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

#[derive(Clone, Copy, Default)]
struct ThreadEntry {
    tid: u32,
    start_addr: usize,
    priority: i32,
    base_priority: i32,
    state: u32,
    wait_reason: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaptureState {
    Ok,
    SuspendFailed,
    ContextUnavailable,
}

struct CapturedFrames {
    frames: [u64; MAX_FRAMES],
    len: usize,
    priority: i32,
    base_priority: i32,
    state: CaptureState,
}

impl CapturedFrames {
    fn as_slice(&self) -> &[u64] {
        &self.frames[..self.len]
    }
}

/// Queries `SystemProcessInformation` into `primary`, falling back to a
/// temporary `VirtualAlloc` buffer if the process list exceeds `primary.len()`.
fn query_system_processes(primary: &mut [u8]) -> Option<(Option<VirtualBuf>, usize)> {
    let mut ret_len = 0u32;
    // SAFETY: `NtQuerySystemInformation` writes into `primary` up to `primary.len()`.
    let status = unsafe {
        NtQuerySystemInformation(
            SystemProcessInformation,
            primary.as_mut_ptr().cast(),
            primary.len().min(u32::MAX as usize) as u32,
            &mut ret_len,
        )
    };
    if status == 0 {
        let valid = if ret_len == 0 {
            primary.len()
        } else {
            (ret_len as usize).min(primary.len())
        };
        return Some((None, valid));
    }
    if status != STATUS_INFO_LENGTH_MISMATCH {
        return None;
    }

    let mut cap = (ret_len as usize)
        .max(primary.len().saturating_mul(2))
        .next_multiple_of(65536)
        .min(SYSINFO_MAX_BYTES);
    for _ in 0..3 {
        let mut grown = VirtualBuf::new(cap)?;
        let slice = grown.as_mut_slice();
        ret_len = 0;
        // SAFETY: `slice` is a valid committed buffer of `slice.len()` bytes.
        let retry = unsafe {
            NtQuerySystemInformation(
                SystemProcessInformation,
                slice.as_mut_ptr().cast(),
                slice.len().min(u32::MAX as usize) as u32,
                &mut ret_len,
            )
        };
        if retry == 0 {
            let valid = if ret_len == 0 {
                slice.len()
            } else {
                (ret_len as usize).min(slice.len())
            };
            return Some((Some(grown), valid));
        }
        if retry != STATUS_INFO_LENGTH_MISMATCH || cap >= SYSINFO_MAX_BYTES {
            return None;
        }
        cap = (ret_len as usize)
            .max(cap.saturating_mul(2))
            .next_multiple_of(65536)
            .min(SYSINFO_MAX_BYTES);
    }
    None
}

/// Extracts all threads belonging to `process_id` (excluding `me`) from a
/// `SystemProcessInformation` buffer into `out`, sorted by thread id.
fn parse_process_threads(
    buf: &[u8],
    process_id: u32,
    me: u32,
    out: &mut [ThreadEntry; MAX_THREADS],
) -> (usize, usize) {
    let mut offset = 0usize;
    let mut captured = 0usize;
    let mut total = 0usize;
    while offset
        .checked_add(PROC_SIZE)
        .is_some_and(|end| end <= buf.len())
    {
        // SAFETY: bounds checked above; `read_unaligned` avoids alignment UB.
        let proc: SYSTEM_PROCESS_INFORMATION = unsafe {
            buf.as_ptr()
                .add(offset)
                .cast::<SYSTEM_PROCESS_INFORMATION>()
                .read_unaligned()
        };
        if proc.UniqueProcessId as usize == process_id as usize {
            let n_threads = proc.NumberOfThreads as usize;
            let threads_base = offset + PROC_SIZE;
            for i in 0..n_threads {
                let Some(t_off) = threads_base.checked_add(i.saturating_mul(THREAD_SIZE)) else {
                    break;
                };
                if !t_off
                    .checked_add(THREAD_SIZE)
                    .is_some_and(|end| end <= buf.len())
                {
                    break;
                }
                // SAFETY: bounds checked above; `read_unaligned` avoids alignment UB.
                let t: SYSTEM_THREAD_INFORMATION = unsafe {
                    buf.as_ptr()
                        .add(t_off)
                        .cast::<SYSTEM_THREAD_INFORMATION>()
                        .read_unaligned()
                };
                let tid = t.ClientId.UniqueThread as usize as u32;
                if tid == 0 || tid == me {
                    continue;
                }
                total += 1;
                if captured < out.len() {
                    out[captured] = ThreadEntry {
                        tid,
                        start_addr: t.StartAddress as usize,
                        priority: t.Priority,
                        base_priority: t.BasePriority,
                        state: t.ThreadState,
                        wait_reason: t.WaitReason,
                    };
                    captured += 1;
                }
            }
            break;
        }
        let next = proc.NextEntryOffset as usize;
        if next == 0 {
            break;
        }
        match offset.checked_add(next) {
            Some(v) if v > offset => offset = v,
            _ => break,
        }
    }
    out[..captured].sort_unstable_by_key(|t| t.tid);
    (captured, total)
}

fn dump_all_threads_into(w: &mut DumpWriter<'_>, sysinfo_buf: &mut [u8], stack_buf: &mut [u8]) {
    // SAFETY: plain queries of current thread and process ids.
    let (me, process) = unsafe { (GetCurrentThreadId(), GetCurrentProcessId()) };
    let mut threads = [ThreadEntry::default(); MAX_THREADS];
    let Some((grown, valid_len)) = query_system_processes(sysinfo_buf) else {
        let _ = writeln!(w, "VIctory: failed to enumerate threads");
        return;
    };
    let (captured, total) = {
        let slice = match grown.as_ref() {
            Some(v) => {
                // SAFETY: `v.ptr` is valid for `v.len` bytes and `valid_len <= v.len`.
                unsafe { std::slice::from_raw_parts(v.ptr, valid_len) }
            }
            None => &sysinfo_buf[..valid_len],
        };
        parse_process_threads(slice, process, me, &mut threads)
    };
    drop(grown);

    if captured < total {
        let _ = writeln!(
            w,
            "VIctory: stacks of {total} threads (showing first {captured})"
        );
    } else {
        let _ = writeln!(w, "VIctory: stacks of {total} threads");
    }

    for entry in &threads[..captured] {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                entry.tid,
            )
        };
        if thread.is_null() {
            let _ = writeln!(w, "  thread {} <unavailable>", entry.tid);
            continue;
        }
        let win32_start = start_of(thread);
        let start = if win32_start != 0 {
            win32_start
        } else {
            entry.start_addr
        };
        // Emit the thread header line BEFORE suspending so even if Wine blocks
        // inside `GetThreadContext` on an uninterruptible ioctl, stderr already
        // identifies the thread that stalled the dump.
        let _ = write!(w, "  thread {} \"", entry.tid);
        write_thread_name(thread, w);
        let _ = write!(w, "\" start ");
        write_location(start, w);
        let _ = writeln!(
            w,
            " priority {} (base {}) state={} wait={}",
            entry.priority, entry.base_priority, entry.state, entry.wait_reason
        );

        let captured_frames = frames_of(thread, stack_buf);
        match captured_frames.state {
            CaptureState::SuspendFailed => {
                let _ = writeln!(w, "    <suspend failed>");
            }
            CaptureState::ContextUnavailable => {
                let _ = writeln!(w, "    <context unavailable>");
            }
            CaptureState::Ok if captured_frames.len == 0 => {
                let _ = writeln!(w, "    <no frames>");
            }
            CaptureState::Ok => {
                for (i, &pc) in captured_frames.as_slice().iter().enumerate() {
                    let _ = write!(w, "    #{i:<2} ");
                    write_location(pc as usize, w);
                    let _ = writeln!(w);
                }
            }
        }
        // SAFETY: we opened `thread` above.
        unsafe { CloseHandle(thread) };
    }

    if captured < total {
        let _ = writeln!(w, "  ... ({} more threads omitted)", total - captured);
    }
}

/// Resumes a suspended thread unconditionally on drop.
struct SuspendedThread(HANDLE);

impl Drop for SuspendedThread {
    fn drop(&mut self) {
        // SAFETY: `self.0` was successfully suspended via `SuspendThread`.
        unsafe {
            ResumeThread(self.0);
        }
    }
}

fn read_process_bytes(addr: usize, out: &mut [u8]) -> bool {
    let mut read = 0usize;
    // SAFETY: `ReadProcessMemory` safely copies from `GetCurrentProcess()`
    // without raising access violations on unreadable addresses.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const c_void,
            out.as_mut_ptr().cast(),
            out.len(),
            &mut read,
        )
    };
    ok != 0 && read == out.len()
}

fn is_readable_protection(protect: u32) -> bool {
    const READABLE_MASK: u32 = PAGE_READONLY
        | PAGE_READWRITE
        | PAGE_WRITECOPY
        | PAGE_EXECUTE_READ
        | PAGE_EXECUTE_READWRITE
        | PAGE_EXECUTE_WRITECOPY;
    (protect & (PAGE_GUARD | PAGE_NOACCESS)) == 0 && (protect & READABLE_MASK) != 0
}

/// Copies committed, non-guard, readable stack bytes in `[orig_rsp..high)` into
/// `snapshot_buf`, stopping cleanly at the first guard or uncommitted boundary.
fn copy_readable_stack(orig_rsp: usize, high: usize, snapshot_buf: &mut [u8]) -> usize {
    if orig_rsp >= high || snapshot_buf.is_empty() {
        return 0;
    }
    let wanted = (high - orig_rsp).min(snapshot_buf.len());
    let mut copied = 0usize;
    while copied < wanted {
        let cur = orig_rsp.saturating_add(copied);
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries virtual memory protection for a range in our process.
        let got = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &raw mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got < size_of::<MEMORY_BASIC_INFORMATION>()
            || mbi.State != MEM_COMMIT
            || !is_readable_protection(mbi.Protect)
        {
            break;
        }
        let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        let avail = region_end.saturating_sub(cur).min(wanted - copied);
        if avail == 0 {
            break;
        }
        let mut region_done = 0usize;
        while region_done < avail {
            let chunk_addr = cur + region_done;
            let step = (4096 - (chunk_addr & 0xFFF)).min(avail - region_done);
            let dst = &mut snapshot_buf[copied + region_done..copied + region_done + step];
            if !read_process_bytes(chunk_addr, dst) {
                return copied + region_done;
            }
            region_done += step;
        }
        copied += avail;
    }
    copied
}

/// Fallback stack copy when `orig_rsp` lies outside TEB bounds (e.g. a fiber
/// stack): copies only within the single committed readable region containing
/// `orig_rsp`, capped at `FALLBACK_STACK_BYTES`.
fn copy_fallback_stack(orig_rsp: usize, snapshot_buf: &mut [u8]) -> usize {
    if orig_rsp == 0 || snapshot_buf.is_empty() {
        return 0;
    }
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries virtual memory protection for `orig_rsp`.
    let got = unsafe {
        VirtualQuery(
            orig_rsp as *const c_void,
            &raw mut mbi,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got < size_of::<MEMORY_BASIC_INFORMATION>()
        || mbi.State != MEM_COMMIT
        || !is_readable_protection(mbi.Protect)
    {
        return 0;
    }
    let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
    let high = region_end.min(orig_rsp.saturating_add(FALLBACK_STACK_BYTES));
    copy_readable_stack(orig_rsp, high, snapshot_buf)
}

/// Captures readable stack bytes while suspended, resumes immediately, and
/// unwinds strictly within `snapshot_buf` and PE `.pdata` afterwards.
fn frames_of(thread: HANDLE, snapshot_buf: &mut [u8]) -> CapturedFrames {
    let mut out = CapturedFrames {
        frames: [0u64; MAX_FRAMES],
        len: 0,
        priority: 0,
        base_priority: 0,
        state: CaptureState::ContextUnavailable,
    };
    let mut info = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size match `THREAD_BASIC_INFORMATION`.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status == 0 {
        out.priority = info.priority;
        out.base_priority = info.base_priority;
    }

    // SAFETY: zeroed is a valid `CONTEXT` layout before setting `ContextFlags`.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    let mut got_ctx = false;
    let mut orig_rsp = 0usize;
    let mut copy_len = 0usize;

    // SAFETY: suspends `thread` only while reading its context, TEB stack bounds,
    // and committed readable stack bytes; `_suspended` resumes on scope exit.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        out.state = CaptureState::SuspendFailed;
        return out;
    }
    {
        let _suspended = SuspendedThread(thread);
        // SAFETY: `thread` is open with `THREAD_GET_CONTEXT`.
        if unsafe { GetThreadContext(thread, &mut context.0) } != 0 {
            got_ctx = true;
            orig_rsp = context.0.Rsp as usize;
            let mut copied_from_teb = false;
            if status == 0 && !info.teb.is_null() {
                // Read `NT_TIB::{StackBase (+8), StackLimit (+16)}` fault-safely.
                let mut tib_bounds = [0u8; 16];
                if read_process_bytes(
                    (info.teb as usize).saturating_add(size_of::<usize>()),
                    &mut tib_bounds,
                ) {
                    let high = usize::from_le_bytes([
                        tib_bounds[0],
                        tib_bounds[1],
                        tib_bounds[2],
                        tib_bounds[3],
                        tib_bounds[4],
                        tib_bounds[5],
                        tib_bounds[6],
                        tib_bounds[7],
                    ]);
                    let low = usize::from_le_bytes([
                        tib_bounds[8],
                        tib_bounds[9],
                        tib_bounds[10],
                        tib_bounds[11],
                        tib_bounds[12],
                        tib_bounds[13],
                        tib_bounds[14],
                        tib_bounds[15],
                    ]);
                    if orig_rsp >= low && orig_rsp < high {
                        copy_len = copy_readable_stack(orig_rsp, high, snapshot_buf);
                        copied_from_teb = true;
                    }
                }
            }
            if !copied_from_teb {
                copy_len = copy_fallback_stack(orig_rsp, snapshot_buf);
            }
        }
    }
    if got_ctx {
        out.state = CaptureState::Ok;
        out.len = unwind_snapshot(
            context.0,
            orig_rsp,
            &snapshot_buf[..copy_len],
            &mut out.frames,
        );
    }
    out
}

/// Returns the mapped PE image base (`AllocationBase`) containing `addr` via
/// `VirtualQuery` alone (no loader lock, no heap).
fn image_base_of(addr: u64) -> Option<usize> {
    let addr = usize::try_from(addr).ok()?;
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries virtual memory metadata for `addr`.
    let got = unsafe {
        VirtualQuery(
            addr as *const c_void,
            &raw mut mbi,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got < size_of::<MEMORY_BASIC_INFORMATION>()
        || mbi.State != MEM_COMMIT
        || mbi.Type != MEM_IMAGE
        || mbi.AllocationBase.is_null()
    {
        return None;
    }
    let base = mbi.AllocationBase as usize;
    (addr >= base).then_some(base)
}

/// Fault-safe reader over a loaded PE64 image using `ReadProcessMemory` and a
/// single cached 4 KiB page so uncommitted PE section holes or concurrent
/// unloads cannot fault.
struct ImageView {
    base: usize,
    size: usize,
    pdata_rva: usize,
    pdata_count: usize,
    page: Option<(usize, [u8; 4096])>,
}

impl ImageView {
    fn from_base(base: usize) -> Option<Self> {
        if base == 0 {
            return None;
        }
        let mut view = Self {
            base,
            size: 0x10_100,
            pdata_rva: 0,
            pdata_count: 0,
            page: None,
        };
        if view.read_u16_le(0)? != 0x5A4D {
            return None;
        }
        let lfanew = view.read_i32_le(0x3C)?;
        let nt_off = usize::try_from(lfanew).ok()?;
        if nt_off > 0x10_000 {
            return None;
        }
        let pe_sig = view.read_u32_le(nt_off)?;
        let opt = nt_off.checked_add(24)?;
        let opt_magic = view.read_u16_le(opt)?;
        if pe_sig != 0x0000_4550 || opt_magic != 0x020B {
            return None;
        }
        let size_of_image = usize::try_from(view.read_u32_le(opt + 56)?).ok()?;
        if size_of_image < opt + 64 || size_of_image < 0x1000 {
            return None;
        }
        view.size = size_of_image;

        // PE32+ Optional Header: NumberOfRvaAndSizes at +108, DataDirectory[3]
        // (IMAGE_DIRECTORY_ENTRY_EXCEPTION / `.pdata`) at +112 + 3*8 = +136.
        if let Some(num_dirs) = view.read_u32_le(opt + 108)
            && num_dirs > 3
            && let (Some(pdata_rva), Some(pdata_size)) =
                (view.read_u32_le(opt + 136), view.read_u32_le(opt + 140))
        {
            let pdata_rva = pdata_rva as usize;
            let pdata_size = pdata_size as usize;
            if pdata_rva > 0
                && pdata_size >= 12
                && pdata_rva
                    .checked_add(pdata_size)
                    .is_some_and(|end| end <= view.size)
            {
                view.pdata_rva = pdata_rva;
                view.pdata_count = pdata_size / 12;
            }
        }
        Some(view)
    }

    /// Binary-searches the PE64 `.pdata` Exception Directory for the
    /// `RUNTIME_FUNCTION` entry covering `rip_rva`, without calling
    /// `RtlLookupFunctionEntry` (which takes Wine's loader/unwind lock).
    fn lookup_pdata(&mut self, rip_rva: u32) -> Option<usize> {
        if self.pdata_count == 0 {
            return None;
        }
        let mut lo = 0usize;
        let mut hi = self.pdata_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let entry_rva = self.pdata_rva.checked_add(mid.checked_mul(12)?)?;
            let begin = self.read_u32_le(entry_rva)?;
            let end = self.read_u32_le(entry_rva + 4)?;
            if begin == 0 && end == 0 {
                // Trailing zero padding at the end of `.pdata`.
                hi = mid;
            } else if rip_rva < begin {
                hi = mid;
            } else if rip_rva >= end {
                lo = mid + 1;
            } else {
                return Some(entry_rva);
            }
        }
        None
    }

    fn read_bytes(&mut self, off: usize, out: &mut [u8]) -> Option<()> {
        let end = off.checked_add(out.len())?;
        if end > self.size {
            return None;
        }
        let mut done = 0usize;
        while done < out.len() {
            let cur = off + done;
            let page_off = cur & !0xFFF;
            let in_page = cur & 0xFFF;
            let chunk = (4096 - in_page).min(out.len() - done);
            if let Some(page_bytes) = self.cached_page(page_off) {
                out[done..done + chunk].copy_from_slice(&page_bytes[in_page..in_page + chunk]);
            } else {
                let addr = self.base.checked_add(cur)?;
                let mut read = 0usize;
                // SAFETY: `ReadProcessMemory` fails gracefully instead of faulting
                // on uncommitted holes or partial non-page-aligned regions.
                let ok = unsafe {
                    ReadProcessMemory(
                        GetCurrentProcess(),
                        addr as *const c_void,
                        out[done..done + chunk].as_mut_ptr().cast(),
                        chunk,
                        &mut read,
                    )
                };
                if ok == 0 || read != chunk {
                    return None;
                }
            }
            done += chunk;
        }
        Some(())
    }

    fn cached_page(&mut self, page_off: usize) -> Option<&[u8; 4096]> {
        let hit = self.page.as_ref().is_some_and(|(at, _)| *at == page_off);
        if !hit {
            let addr = self.base.checked_add(page_off)?;
            let mut buf = [0u8; 4096];
            let mut read = 0usize;
            // SAFETY: reads one 4 KiB page via kernel copy into `buf`.
            let ok = unsafe {
                ReadProcessMemory(
                    GetCurrentProcess(),
                    addr as *const c_void,
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    &mut read,
                )
            };
            if ok == 0 || read != buf.len() {
                return None;
            }
            self.page = Some((page_off, buf));
        }
        self.page.as_ref().map(|(_, buf)| buf)
    }

    fn check_range(&mut self, off: usize, len: usize) -> Option<()> {
        let end = off.checked_add(len)?;
        if end > self.size {
            return None;
        }
        let mut scratch = [0u8; 4096];
        let mut cur = off;
        while cur < end {
            let step = (4096 - (cur & 0xFFF)).min(end - cur);
            self.read_bytes(cur, &mut scratch[..step])?;
            cur += step;
        }
        Some(())
    }

    fn read_u8(&mut self, off: usize) -> Option<u8> {
        let mut buf = [0u8; 1];
        self.read_bytes(off, &mut buf)?;
        Some(buf[0])
    }

    fn read_u16_le(&mut self, off: usize) -> Option<u16> {
        let mut buf = [0u8; 2];
        self.read_bytes(off, &mut buf)?;
        Some(u16::from_le_bytes(buf))
    }

    fn read_u32_le(&mut self, off: usize) -> Option<u32> {
        let mut buf = [0u8; 4];
        self.read_bytes(off, &mut buf)?;
        Some(u32::from_le_bytes(buf))
    }

    fn read_i32_le(&mut self, off: usize) -> Option<i32> {
        let mut buf = [0u8; 4];
        self.read_bytes(off, &mut buf)?;
        Some(i32::from_le_bytes(buf))
    }
}

fn read_stack_u64(snapshot: &[u8], orig_rsp: usize, addr: u64) -> Option<u64> {
    let off = usize::try_from(addr).ok()?.checked_sub(orig_rsp)?;
    let bytes: [u8; 8] = snapshot.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn check_stack_range(snapshot: &[u8], orig_rsp: usize, addr: u64, len: usize) -> Option<()> {
    let off = usize::try_from(addr).ok()?.checked_sub(orig_rsp)?;
    snapshot.get(off..off.checked_add(len)?)?;
    Some(())
}

fn try_unwind_epilog(
    image: &mut ImageView,
    rip_rva: usize,
    f_reg: u8,
    rip: &mut u64,
    regs: &mut [u64; 16],
    orig_rsp: usize,
    snapshot: &[u8],
) -> Option<bool> {
    let mut pos = rip_rva;
    let mut tmp = *regs;
    if let (Some(b0), Some(b1), Some(b2)) = (
        image.read_u8(pos),
        image.read_u8(pos + 1),
        image.read_u8(pos + 2),
    ) {
        if b0 == 0x48 && b1 == 0x83 && b2 == 0xC4 {
            let imm8 = image.read_u8(pos + 3)? as i8;
            let sz = u64::try_from(i64::from(imm8)).ok()?;
            tmp[4] = tmp[4].checked_add(sz)?;
            pos += 4;
        } else if b0 == 0x48 && b1 == 0x81 && b2 == 0xC4 {
            let imm32 = image.read_i32_le(pos + 3)?;
            let sz = u64::try_from(i64::from(imm32)).ok()?;
            tmp[4] = tmp[4].checked_add(sz)?;
            pos += 7;
        } else if (b0 == 0x48 || b0 == 0x49) && b1 == 0x8D && ((b2 >> 3) & 7) == 4 && f_reg != 0 {
            let mod_bits = b2 >> 6;
            let rm = b2 & 7;
            let base = rm | ((b0 & 1) << 3);
            if mod_bits != 3 && base == f_reg && !(mod_bits == 0 && rm == 5) {
                let disp_off = if rm == 4 {
                    if image.read_u8(pos + 3)? != 0x24 {
                        return None;
                    }
                    pos + 4
                } else {
                    pos + 3
                };
                let (disp, end) = match mod_bits {
                    0 => (0i64, disp_off),
                    1 => (i64::from(image.read_u8(disp_off)? as i8), disp_off + 1),
                    2 => (i64::from(image.read_i32_le(disp_off)?), disp_off + 4),
                    _ => return None,
                };
                tmp[4] = tmp[usize::from(base)].checked_add_signed(disp)?;
                pos = end;
            }
        }
    }

    let mut pops = [(0usize, 0u64); 16];
    let mut npops = 0usize;
    for _ in 0..16 {
        let Some(b0) = image.read_u8(pos) else {
            return None;
        };
        if b0 == 0xC3 || (b0 == 0xF3 && image.read_u8(pos + 1) == Some(0xC3)) {
            let mut sp = tmp[4];
            for &(reg_idx, val) in &pops[..npops] {
                tmp[reg_idx] = val;
                sp = sp.checked_add(8)?;
            }
            let Some(next_rip) = read_stack_u64(snapshot, orig_rsp, sp) else {
                return Some(false);
            };
            let Some(next_sp) = sp.checked_add(8) else {
                return Some(false);
            };
            tmp[4] = next_sp;
            *regs = tmp;
            *rip = next_rip;
            return Some(true);
        }
        let (reg, step) = if (0x58..=0x5F).contains(&b0) {
            (usize::from(b0 - 0x58), 1usize)
        } else if (b0 == 0x41 || b0 == 0x49)
            && let Some(b1) = image.read_u8(pos + 1)
            && (0x58..=0x5F).contains(&b1)
        {
            (usize::from(b1 - 0x58) + 8, 2usize)
        } else {
            return None;
        };
        let pop_at = tmp[4].checked_add((npops as u64) * 8);
        let Some(addr) = pop_at else {
            return Some(false);
        };
        let Some(val) = read_stack_u64(snapshot, orig_rsp, addr) else {
            return Some(false);
        };
        pops[npops] = (reg, val);
        npops += 1;
        pos += step;
    }
    None
}

/// Unwinds one x64 frame strictly inside `image` and `snapshot` (using original
/// thread virtual stack addresses in `regs`), honoring `UNW_FLAG_CHAININFO`
/// (`(ver_flags >> 3) & 0x04`). Returns `Some(true)` if unwound through a
/// `UWOP_PUSH_MACHFRAME` (so the next `rip` is an interrupted IP rather than a
/// call return address), `Some(false)` for a normal return, or `None` on error.
fn unwind_frame_from_table(
    image: &mut ImageView,
    entry_rva: usize,
    lookup_rip_rva: usize,
    check_epilog: bool,
    rip: &mut u64,
    regs: &mut [u64; 16],
    orig_rsp: usize,
    snapshot: &[u8],
) -> Option<bool> {
    const UNW_FLAG_CHAININFO: u8 = 0x04;
    let mut cur_rva = entry_rva;
    let mut mach_rip: Option<u64> = None;

    for depth in 0..16 {
        let mut begin_rva = usize::try_from(image.read_u32_le(cur_rva)?).ok()?;
        let mut end_rva = usize::try_from(image.read_u32_le(cur_rva + 4)?).ok()?;
        let mut unwind_rva = image.read_u32_le(cur_rva + 8)?;
        if depth == 0 && (lookup_rip_rva < begin_rva || lookup_rip_rva >= end_rva) {
            return None;
        }
        let mut indir = 0u8;
        while unwind_rva & 1 != 0 {
            indir += 1;
            if indir > 8 {
                return None;
            }
            cur_rva = usize::try_from(unwind_rva & !1).ok()?;
            begin_rva = usize::try_from(image.read_u32_le(cur_rva)?).ok()?;
            end_rva = usize::try_from(image.read_u32_le(cur_rva + 4)?).ok()?;
            unwind_rva = image.read_u32_le(cur_rva + 8)?;
        }
        let info_rva = usize::try_from(unwind_rva).ok()?;
        let mut hdr = [0u8; 4];
        image.read_bytes(info_rva, &mut hdr)?;
        let [ver_flags, prolog, count_codes, frame_reg_off] = hdr;
        let ver = ver_flags & 0x07;
        let flags = ver_flags >> 3;
        if ver != 1 && ver != 2 {
            return None;
        }
        let f_reg_u8 = frame_reg_off & 0x0F;
        let f_reg = usize::from(f_reg_u8);
        let f_bias = u64::from(frame_reg_off >> 4) * 16;

        if depth == 0
            && check_epilog
            && lookup_rip_rva >= begin_rva
            && (lookup_rip_rva - begin_rva) >= usize::from(prolog)
        {
            if let Some(done) = try_unwind_epilog(
                image,
                lookup_rip_rva,
                f_reg_u8,
                rip,
                regs,
                orig_rsp,
                snapshot,
            ) {
                return done.then_some(false);
            }
        }

        let count = usize::from(count_codes);
        let codes_rva = info_rva.checked_add(4)?;
        let codes_bytes = count.checked_mul(2)?;
        image.check_range(codes_rva, codes_bytes)?;

        let rip_in_fn = if depth == 0 || (lookup_rip_rva >= begin_rva && lookup_rip_rva < end_rva) {
            lookup_rip_rva.saturating_sub(begin_rva)
        } else {
            usize::MAX
        };

        let mut has_set_fpreg = false;
        let mut executed_set_fpreg = false;
        let mut pre = 0usize;
        while pre < count {
            let w = image.read_u16_le(codes_rva + pre * 2)?;
            let code_off = usize::from(w & 0xFF);
            let op = ((w >> 8) & 0x0F) as u8;
            let info = ((w >> 12) & 0x0F) as u8;
            if op == 3 {
                has_set_fpreg = true;
                if code_off <= rip_in_fn {
                    executed_set_fpreg = true;
                }
            }
            let step = match op {
                0 | 2 | 3 | 10 => 1,
                6 if ver == 2 => 1,
                1 => {
                    if info == 0 {
                        2
                    } else if info == 1 {
                        3
                    } else {
                        return None;
                    }
                }
                4 | 8 => 2,
                5 | 9 => 3,
                _ => return None,
            };
            pre += step;
        }
        if pre > count {
            return None;
        }

        let mut using_fpreg = f_reg != 0 && (!has_set_fpreg || executed_set_fpreg);
        let mut idx = 0usize;
        while idx < count {
            let word = image.read_u16_le(codes_rva + idx * 2)?;
            let code_off = usize::from(word & 0xFF);
            let op = ((word >> 8) & 0x0F) as u8;
            let info = ((word >> 12) & 0x0F) as u8;
            let executed = code_off <= rip_in_fn;
            let frame_base = if using_fpreg {
                regs[f_reg].checked_sub(f_bias)?
            } else {
                regs[4]
            };
            match op {
                0 => {
                    // UWOP_PUSH_NONVOL
                    if executed {
                        regs[usize::from(info)] = read_stack_u64(snapshot, orig_rsp, regs[4])?;
                        regs[4] = regs[4].checked_add(8)?;
                    }
                    idx += 1;
                }
                1 => {
                    // UWOP_ALLOC_LARGE
                    let (step, sz) = if info == 0 {
                        let w1 = image.read_u16_le(codes_rva + (idx + 1) * 2)?;
                        (2usize, u64::from(w1) * 8)
                    } else {
                        let lo = u32::from(image.read_u16_le(codes_rva + (idx + 1) * 2)?);
                        let hi = u32::from(image.read_u16_le(codes_rva + (idx + 2) * 2)?);
                        (3usize, u64::from(lo | (hi << 16)))
                    };
                    if executed {
                        regs[4] = regs[4].checked_add(sz)?;
                    }
                    idx += step;
                }
                2 => {
                    // UWOP_ALLOC_SMALL
                    if executed {
                        regs[4] = regs[4].checked_add((u64::from(info) + 1) * 8)?;
                    }
                    idx += 1;
                }
                3 => {
                    // UWOP_SET_FPREG
                    if executed && f_reg != 0 {
                        regs[4] = regs[f_reg].checked_sub(f_bias)?;
                        using_fpreg = false;
                    }
                    idx += 1;
                }
                4 => {
                    // UWOP_SAVE_NONVOL
                    if executed {
                        let off = u64::from(image.read_u16_le(codes_rva + (idx + 1) * 2)?) * 8;
                        let addr = frame_base.checked_add(off)?;
                        regs[usize::from(info)] = read_stack_u64(snapshot, orig_rsp, addr)?;
                    }
                    idx += 2;
                }
                5 => {
                    // UWOP_SAVE_NONVOL_FAR
                    if executed {
                        let lo = u32::from(image.read_u16_le(codes_rva + (idx + 1) * 2)?);
                        let hi = u32::from(image.read_u16_le(codes_rva + (idx + 2) * 2)?);
                        let addr = frame_base.checked_add(u64::from(lo | (hi << 16)))?;
                        regs[usize::from(info)] = read_stack_u64(snapshot, orig_rsp, addr)?;
                    }
                    idx += 3;
                }
                6 if ver == 2 => idx += 1, // UWOP_EPILOG
                8 => {
                    // UWOP_SAVE_XMM128
                    if executed {
                        let off = u64::from(image.read_u16_le(codes_rva + (idx + 1) * 2)?) * 16;
                        let addr = frame_base.checked_add(off)?;
                        check_stack_range(snapshot, orig_rsp, addr, 16)?;
                    }
                    idx += 2;
                }
                9 => {
                    // UWOP_SAVE_XMM128_FAR
                    if executed {
                        let lo = u32::from(image.read_u16_le(codes_rva + (idx + 1) * 2)?);
                        let hi = u32::from(image.read_u16_le(codes_rva + (idx + 2) * 2)?);
                        let addr = frame_base.checked_add(u64::from(lo | (hi << 16)))?;
                        check_stack_range(snapshot, orig_rsp, addr, 16)?;
                    }
                    idx += 3;
                }
                10 => {
                    // UWOP_PUSH_MACHFRAME
                    if executed {
                        let pad = if info == 1 { 8u64 } else { 0u64 };
                        mach_rip =
                            Some(read_stack_u64(snapshot, orig_rsp, regs[4].checked_add(pad)?)?);
                        regs[4] =
                            read_stack_u64(snapshot, orig_rsp, regs[4].checked_add(pad + 24)?)?;
                    }
                    idx += 1;
                }
                _ => return None,
            }
        }

        if (flags & UNW_FLAG_CHAININFO) == 0 {
            if let Some(next_rip) = mach_rip {
                *rip = next_rip;
                return Some(true);
            }
            let next_rip = read_stack_u64(snapshot, orig_rsp, regs[4])?;
            regs[4] = regs[4].checked_add(8)?;
            *rip = next_rip;
            return Some(false);
        }
        cur_rva = info_rva.checked_add(4 + 2 * ((count + 1) & !1))?;
    }
    None
}

fn context_regs(c: &CONTEXT) -> [u64; 16] {
    [
        c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12,
        c.R13, c.R14, c.R15,
    ]
}

fn unwind_snapshot(
    context: CONTEXT,
    orig_rsp: usize,
    snapshot: &[u8],
    frames: &mut [u64; MAX_FRAMES],
) -> usize {
    let mut rip = context.Rip;
    let mut regs = context_regs(&context);
    frames[0] = rip;
    let mut count = 1usize;
    if snapshot.len() < 8 {
        return count;
    }
    let mut is_return_addr = false;
    let mut cached_image: Option<ImageView> = None;

    while count < MAX_FRAMES {
        let lookup_rip = if is_return_addr {
            rip.saturating_sub(1)
        } else {
            rip
        };
        let mut handled = false;
        let mut next_is_mach = false;
        if let Some(base) = image_base_of(lookup_rip) {
            let reuse = cached_image.as_ref().is_some_and(|img| img.base == base);
            if !reuse {
                cached_image = ImageView::from_base(base);
            }
            if let Some(image) = cached_image.as_mut()
                && let Some(rip_rva_u64) = lookup_rip.checked_sub(base as u64)
                && let Ok(rip_rva_u32) = u32::try_from(rip_rva_u64)
                && let Some(entry_rva) = image.lookup_pdata(rip_rva_u32)
            {
                handled = true;
                match unwind_frame_from_table(
                    image,
                    entry_rva,
                    rip_rva_u32 as usize,
                    !is_return_addr,
                    &mut rip,
                    &mut regs,
                    orig_rsp,
                    snapshot,
                ) {
                    Some(is_mach) => next_is_mach = is_mach,
                    None => break,
                }
            }
        }
        if !handled {
            let Some(next_rip) = read_stack_u64(snapshot, orig_rsp, regs[4]) else {
                break;
            };
            let Some(next_rsp) = regs[4].checked_add(8) else {
                break;
            };
            rip = next_rip;
            regs[4] = next_rsp;
        }
        if rip == 0 {
            break;
        }
        frames[count] = rip;
        count += 1;
        is_return_addr = !next_is_mach;
    }
    count
}

fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

fn unicode_string_slice_within<'a>(us: &UNICODE_STRING, backing: &'a [u8]) -> Option<&'a [u16]> {
    let byte_len = usize::from(us.Length);
    if byte_len == 0 || !byte_len.is_multiple_of(2) || us.Buffer.is_null() {
        return None;
    }
    let base = backing.as_ptr() as usize;
    let ptr = us.Buffer as usize;
    let off = ptr.checked_sub(base)?;
    let end = off.checked_add(byte_len)?;
    if end > backing.len() || !ptr.is_multiple_of(2) {
        return None;
    }
    // SAFETY: `ptr` is 2-byte aligned and `[ptr .. ptr + byte_len]` lies inside `backing`.
    Some(unsafe { std::slice::from_raw_parts(us.Buffer, byte_len / 2) })
}

fn write_thread_name(thread: HANDLE, w: &mut DumpWriter<'_>) {
    #[repr(C, align(8))]
    struct NameBuf([u8; 512]);
    let mut buf = NameBuf([0u8; 512]);
    let mut ret_len = 0u32;
    // SAFETY: queries `ThreadNameInformation` directly into our stack buffer;
    // unlike `GetThreadDescription`, it does not allocate from `GetProcessHeap()`.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadNameInformation,
            buf.0.as_mut_ptr().cast(),
            buf.0.len() as u32,
            &mut ret_len,
        )
    };
    if status != 0 {
        return;
    }
    // SAFETY: `buf.0` is 8-byte aligned and 512 bytes >= `size_of::<UNICODE_STRING>()`.
    let us: UNICODE_STRING = unsafe { buf.0.as_ptr().cast::<UNICODE_STRING>().read() };
    if let Some(units) = unicode_string_slice_within(&us, &buf.0) {
        w.write_utf16_sanitized(units);
    }
}

/// Formats `address` as `module+rva` (or bare hex) using only `VirtualQuery`
/// and `NtQueryVirtualMemory(MemoryMappedFilenameInformation)`, touching
/// neither `GetProcessHeap()` nor Wine's loader lock.
fn write_location(address: usize, w: &mut DumpWriter<'_>) {
    let mut mbi = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries virtual memory metadata for `address`.
    let queried = unsafe {
        VirtualQuery(
            address as *const c_void,
            &raw mut mbi,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if queried >= size_of::<MEMORY_BASIC_INFORMATION>()
        && mbi.State == MEM_COMMIT
        && mbi.Type == MEM_IMAGE
        && !mbi.AllocationBase.is_null()
        && address >= mbi.AllocationBase as usize
    {
        let base = mbi.AllocationBase as usize;
        let rva = address - base;
        #[repr(C, align(8))]
        struct PathBuf([u8; 1024]);
        let mut buf = PathBuf([0u8; 1024]);
        let mut ret_len = 0usize;
        // SAFETY: queries the mapped image section name into our stack buffer.
        let status = unsafe {
            NtQueryVirtualMemory(
                GetCurrentProcess(),
                address as *const c_void,
                MEMORY_MAPPED_FILENAME_INFORMATION,
                buf.0.as_mut_ptr().cast(),
                buf.0.len(),
                &mut ret_len,
            )
        };
        if status == 0 {
            // SAFETY: `buf.0` is 8-byte aligned and 1024 bytes >= `size_of::<UNICODE_STRING>()`.
            let us: UNICODE_STRING = unsafe { buf.0.as_ptr().cast::<UNICODE_STRING>().read() };
            if let Some(units) = unicode_string_slice_within(&us, &buf.0) {
                let start = units
                    .iter()
                    .rposition(|&c| c == u16::from(b'\\') || c == u16::from(b'/'))
                    .map_or(0, |i| i + 1);
                let name = &units[start..];
                if !name.is_empty() {
                    w.write_utf16_sanitized(name);
                    let _ = write!(w, "+{rva:#x}");
                    return;
                }
            }
        }
        let _ = write!(w, "image@{base:#x}+{rva:#x}");
        return;
    }
    let _ = write!(w, "{address:#x}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_process_threads_filters_self_sorts_and_handles_bounds() {
        let mut buf = vec![0u8; PROC_SIZE * 2 + THREAD_SIZE * 4];
        // Process 1: pid 100 (should be skipped).
        let mut p1 = SYSTEM_PROCESS_INFORMATION::default();
        p1.NextEntryOffset = (PROC_SIZE + THREAD_SIZE) as u32;
        p1.NumberOfThreads = 1;
        p1.UniqueProcessId = 100usize as HANDLE;
        // SAFETY: `buf` is large enough for `p1`.
        unsafe {
            buf.as_mut_ptr()
                .cast::<SYSTEM_PROCESS_INFORMATION>()
                .write_unaligned(p1);
        }

        // Process 2: pid 42 with 3 threads: tid 30, tid 10 (self), tid 20.
        let p2_off = PROC_SIZE + THREAD_SIZE;
        let mut p2 = SYSTEM_PROCESS_INFORMATION::default();
        p2.NextEntryOffset = 0;
        p2.NumberOfThreads = 3;
        p2.UniqueProcessId = 42usize as HANDLE;
        // SAFETY: `p2_off + PROC_SIZE <= buf.len()`.
        unsafe {
            buf.as_mut_ptr()
                .add(p2_off)
                .cast::<SYSTEM_PROCESS_INFORMATION>()
                .write_unaligned(p2);
        }
        let tids = [(30usize, 0x3000usize, 8, 5, 15), (10, 0x1000, 8, 2, 0), (20, 0x2000, 9, 5, 6)];
        for (i, &(tid, start, prio, state, wait)) in tids.iter().enumerate() {
            let mut t = SYSTEM_THREAD_INFORMATION::default();
            t.ClientId.UniqueProcess = 42usize as HANDLE;
            t.ClientId.UniqueThread = tid as HANDLE;
            t.StartAddress = start as *mut c_void;
            t.Priority = prio;
            t.BasePriority = prio;
            t.ThreadState = state;
            t.WaitReason = wait;
            let off = p2_off + PROC_SIZE + i * THREAD_SIZE;
            // SAFETY: `off + THREAD_SIZE <= buf.len()`.
            unsafe {
                buf.as_mut_ptr()
                    .add(off)
                    .cast::<SYSTEM_THREAD_INFORMATION>()
                    .write_unaligned(t);
            }
        }

        let mut out = [ThreadEntry::default(); MAX_THREADS];
        let (captured, total) = parse_process_threads(&buf, 42, 10, &mut out);
        assert_eq!((captured, total), (2, 2));
        assert_eq!(out[0].tid, 20);
        assert_eq!(out[0].start_addr, 0x2000);
        assert_eq!((out[0].state, out[0].wait_reason), (5, 6));
        assert_eq!(out[1].tid, 30);
        assert_eq!(out[1].start_addr, 0x3000);
        assert_eq!((out[1].state, out[1].wait_reason), (5, 15));
    }

    #[test]
    fn unicode_string_slice_within_validates_bounds_and_alignment() {
        let mut backing = [0u8; 64];
        let chars: [u16; 3] = [b'a' as u16, b'b' as u16, b'c' as u16];
        let start = (backing.as_ptr() as usize + 16) & !1;
        let off = start - backing.as_ptr() as usize;
        for (i, ch) in chars.iter().enumerate() {
            backing[off + i * 2..off + i * 2 + 2].copy_from_slice(&ch.to_le_bytes());
        }
        let valid = UNICODE_STRING {
            Length: 6,
            MaximumLength: 6,
            Buffer: start as *mut u16,
        };
        assert_eq!(unicode_string_slice_within(&valid, &backing), Some(&chars[..]));

        let odd = UNICODE_STRING { Length: 5, ..valid };
        assert_eq!(unicode_string_slice_within(&odd, &backing), None);

        let oob = UNICODE_STRING {
            Length: 100,
            ..valid
        };
        assert_eq!(unicode_string_slice_within(&oob, &backing), None);

        let unaligned = UNICODE_STRING {
            Buffer: (start + 1) as *mut u16,
            ..valid
        };
        assert_eq!(unicode_string_slice_within(&unaligned, &backing), None);
    }

    #[test]
    fn dump_writer_buffers_sanitizes_and_marks_truncation() {
        let mut report = [0u8; 16];
        let mut w = DumpWriter::new(std::ptr::null_mut(), &mut report);
        w.write_utf16_sanitized(&[b'h' as u16, b'\n' as u16, b'i' as u16]);
        let _ = writeln!(w, ": 0123456789abcdef");
        w.flush_line();
        assert!(w.truncated);
        assert_eq!(w.report_bytes(), b"h i: 0123456789a");
    }

    #[test]
    fn lookup_pdata_binary_search_handles_entries_gaps_and_zero_padding() {
        let mut image = vec![0u8; 0x4000];
        let put_u16 = |buf: &mut [u8], off: usize, val: u16| {
            buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
        };
        let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        put_u16(&mut image, 0, 0x5A4D);
        put_u32(&mut image, 0x3C, 0x80);
        put_u32(&mut image, 0x80, 0x0000_4550);
        let opt = 0x80 + 24;
        put_u16(&mut image, opt, 0x020B);
        put_u32(&mut image, opt + 56, 0x4000);
        put_u32(&mut image, opt + 108, 16); // NumberOfRvaAndSizes
        put_u32(&mut image, opt + 136, 0x1000); // .pdata RVA
        put_u32(&mut image, opt + 140, 4 * 12); // 3 real entries + 1 zero-padded entry

        // Entry 0: [0x2000, 0x2080)
        put_u32(&mut image, 0x1000, 0x2000);
        put_u32(&mut image, 0x1004, 0x2080);
        put_u32(&mut image, 0x1008, 0x3000);
        // Entry 1: [0x2100, 0x2200)
        put_u32(&mut image, 0x100C, 0x2100);
        put_u32(&mut image, 0x1010, 0x2200);
        put_u32(&mut image, 0x1014, 0x3020);
        // Entry 2: [0x2200, 0x2300)
        put_u32(&mut image, 0x1018, 0x2200);
        put_u32(&mut image, 0x101C, 0x2300);
        put_u32(&mut image, 0x1020, 0x3040);
        // Entry 3: all zeros (trailing alignment pad)

        let mut pe = ImageView::from_base(image.as_ptr() as usize).expect("valid PE64 image");
        assert_eq!((pe.pdata_rva, pe.pdata_count), (0x1000, 4));
        assert_eq!(pe.lookup_pdata(0x1FFF), None);
        assert_eq!(pe.lookup_pdata(0x2000), Some(0x1000));
        assert_eq!(pe.lookup_pdata(0x207F), Some(0x1000));
        assert_eq!(pe.lookup_pdata(0x2080), None); // gap
        assert_eq!(pe.lookup_pdata(0x2100), Some(0x100C));
        assert_eq!(pe.lookup_pdata(0x2200), Some(0x1018));
        assert_eq!(pe.lookup_pdata(0x22FF), Some(0x1018));
        assert_eq!(pe.lookup_pdata(0x2300), None);
    }

    #[test]
    fn another_threads_stack_unwinds_to_its_start() {
        let (tx, rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = rx.recv().unwrap();
        // SAFETY: a thread of this process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        assert!(!thread.is_null());
        let mut snapshot = vec![0u8; SNAPSHOT_BYTES];
        let captured = frames_of(thread, &mut snapshot);
        // Waiting in the kernel, several frames down from the thread start.
        assert!(captured.len >= 3, "{:?}", captured.as_slice());
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        dump_stacks();
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    #[test]
    fn chained_unwind_and_guard_page_boundary_never_read_past_snapshot() {
        let page_size = 4096usize;
        // SAFETY: reserves two contiguous pages; only page 0 is committed so any read at
        // `page0_end` faults immediately.
        let guard_region =
            unsafe { VirtualAlloc(std::ptr::null(), page_size * 2, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!guard_region.is_null());
        // SAFETY: commits only page 0 inside `guard_region`.
        let committed =
            unsafe { VirtualAlloc(guard_region, page_size, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, guard_region);

        let page0 = guard_region as usize;
        let page0_end = page0 + page_size;

        let mut image = vec![0u8; 0x4000];
        let put_u16 = |buf: &mut [u8], off: usize, val: u16| {
            buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
        };
        let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        let uwop = |code_off: u8, op: u8, info: u8| -> u16 {
            u16::from(code_off) | (u16::from(op) << 8) | (u16::from(info) << 12)
        };

        // Synthetic valid PE64 header so `ImageView::from_base` validates `SizeOfImage`.
        put_u16(&mut image, 0, 0x5A4D);
        put_u32(&mut image, 0x3C, 0x80);
        put_u32(&mut image, 0x80, 0x0000_4550);
        put_u16(&mut image, 0x80 + 24, 0x020B);
        put_u32(&mut image, 0x80 + 24 + 56, 0x4000);
        // Epilog bytes at 0x1050 (`add rsp, 0x10; pop rbx; ret`): [48 83 C4 10 5B C3].
        image[0x1050..0x1056].copy_from_slice(&[0x48, 0x83, 0xC4, 0x10, 0x5B, 0xC3]);

        // Chained child entry at 0x200 (`ver=1, flags=UNW_FLAG_CHAININFO -> ver_flags=0x21`).
        put_u32(&mut image, 0x200, 0x1000);
        put_u32(&mut image, 0x204, 0x1080);
        put_u32(&mut image, 0x208, 0x300);

        // Child UNWIND_INFO at 0x300: SET_FPREG(rbp, bias=16), SAVE_NONVOL(rbx, +8).
        image[0x300] = 0x01 | (0x04 << 3);
        image[0x301] = 0x10;
        image[0x302] = 3;
        image[0x303] = 0x15;
        put_u16(&mut image, 0x304, uwop(0x08, 3, 0));
        put_u16(&mut image, 0x306, uwop(0x04, 4, 3));
        put_u16(&mut image, 0x308, 1);
        put_u16(&mut image, 0x30A, 0);
        // Chained RUNTIME_FUNCTION at 0x30C.
        put_u32(&mut image, 0x30C, 0x1000);
        put_u32(&mut image, 0x310, 0x1080);
        put_u32(&mut image, 0x314, 0x340);

        // Parent UNWIND_INFO at 0x340: ALLOC_SMALL 16 (info=1), PUSH_NONVOL(rsi).
        image[0x340] = 0x01;
        image[0x341] = 0x10;
        image[0x342] = 2;
        image[0x343] = 0;
        put_u16(&mut image, 0x344, uwop(0x08, 2, 1));
        put_u16(&mut image, 0x346, uwop(0x04, 0, 6));

        let full_rsp = page0_end - 48;
        let full_words = [
            0u64,
            0u64,
            0u64,
            0xCAFE_BABE_0000_0001,
            0xDEAD_BEEF_0000_0002,
            0x7FF7_1234_5678_0000,
        ];
        // SAFETY: `full_rsp .. page0_end` is 48 committed RW bytes in page 0.
        unsafe {
            std::ptr::copy_nonoverlapping(
                full_words.as_ptr().cast::<u8>(),
                full_rsp as *mut u8,
                48,
            );
        }
        let snap_full = unsafe { std::slice::from_raw_parts(full_rsp as *const u8, 48) };
        let mut regs = [0u64; 16];
        regs[4] = full_rsp as u64;
        regs[5] = (full_rsp + 32) as u64;
        let mut rip = image.as_ptr() as u64 + 0x1020;
        let mut pe = ImageView::from_base(image.as_ptr() as usize).expect("valid PE64 image");
        assert_eq!(
            unwind_frame_from_table(
                &mut pe,
                0x200,
                0x1020,
                true,
                &mut rip,
                &mut regs,
                full_rsp,
                snap_full,
            ),
            Some(false)
        );
        assert_eq!(rip, 0x7FF7_1234_5678_0000);
        assert_eq!(regs[3], 0xCAFE_BABE_0000_0001);
        assert_eq!(regs[6], 0xDEAD_BEEF_0000_0002);
        assert_eq!(regs[4], (full_rsp + 48) as u64);

        let ep_rsp = page0_end - 32;
        let ep_words = [
            0u64,
            0u64,
            0xBBBB_1111_2222_3333u64,
            0x7FF7_ABCD_0000_0000u64,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(ep_words.as_ptr().cast::<u8>(), ep_rsp as *mut u8, 32);
        }
        let snap_ep = unsafe { std::slice::from_raw_parts(ep_rsp as *const u8, 32) };
        let mut ep_regs = [0u64; 16];
        ep_regs[4] = ep_rsp as u64;
        let mut ep_rip = image.as_ptr() as u64 + 0x1050;
        assert_eq!(
            unwind_frame_from_table(
                &mut pe,
                0x200,
                0x1050,
                true,
                &mut ep_rip,
                &mut ep_regs,
                ep_rsp,
                snap_ep,
            ),
            Some(false)
        );
        assert_eq!(ep_rip, 0x7FF7_ABCD_0000_0000);
        assert_eq!(ep_regs[3], 0xBBBB_1111_2222_3333);
        assert_eq!(ep_regs[4], (ep_rsp + 32) as u64);

        // SAFETY: frees the reserved guard allocation.
        unsafe { VirtualFree(guard_region, 0, MEM_RELEASE) };
    }

    #[test]
    fn stack_capture_stops_at_guard_and_noaccess_pages_without_fault_or_guard_loss() {
        use windows_sys::Win32::System::Memory::VirtualProtect;
        let page_size = 4096usize;
        // SAFETY: private 3-page region owned solely by this test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                page_size * 3,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let p0 = base as usize;
        // SAFETY: `p0 .. p0 + page_size` is committed RW.
        unsafe { std::ptr::write_bytes((p0 + page_size - 128) as *mut u8, 0xA5, 128) };
        let mut old = 0u32;
        // SAFETY: valid committed pages within `base`.
        assert_ne!(
            unsafe {
                VirtualProtect(
                    (p0 + page_size) as *const c_void,
                    page_size,
                    PAGE_READWRITE | PAGE_GUARD,
                    &mut old,
                )
            },
            0
        );
        // SAFETY: valid committed page within `base`.
        assert_ne!(
            unsafe {
                VirtualProtect(
                    (p0 + page_size * 2) as *const c_void,
                    page_size,
                    PAGE_NOACCESS,
                    &mut old,
                )
            },
            0
        );

        let mut snap = vec![0u8; page_size * 3];
        let copied = copy_readable_stack(p0 + page_size - 128, p0 + page_size * 3, &mut snap);
        assert_eq!(copied, 128);
        assert!(snap[..128].iter().all(|&b| b == 0xA5));

        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: valid query inside allocation.
        let queried = unsafe {
            VirtualQuery(
                (p0 + page_size) as *const c_void,
                &raw mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert!(queried >= size_of::<MEMORY_BASIC_INFORMATION>());
        assert_ne!(mbi.Protect & PAGE_GUARD, 0);

        assert_eq!(
            copy_readable_stack(p0 + page_size * 2, p0 + page_size * 3, &mut snap),
            0
        );

        // SAFETY: frees 3-page allocation.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}
