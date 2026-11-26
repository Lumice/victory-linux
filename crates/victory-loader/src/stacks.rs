//! Where every thread is: `VICTORY_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;
use std::fmt::Write as _;

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, RtlLookupFunctionEntry, RtlVirtualUnwind,
    UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, gpr, locate};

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
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for t in times {
            let at = std::time::Duration::from_secs_f64(t.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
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

/// Maximum stack snapshot captured per thread while suspended (`512 KiB`).
const SNAPSHOT_BYTES: usize = 512 * 1024;

/// Formats every other thread's stack for stderr or `crashes.log`. Each thread
/// is suspended only while its context and stack bytes are copied into a buffer
/// allocated beforehand; symbol lookup and unwinding run after `ResumeThread` so
/// Wine's unwind critical section can never deadlock behind a suspended owner.
pub fn format_stacks(max_threads: usize) -> String {
    // SAFETY: plain queries and a snapshot of this process's threads.
    let (me, process, snapshot) = unsafe {
        (
            GetCurrentThreadId(),
            GetCurrentProcessId(),
            CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
        )
    };
    if snapshot == INVALID_HANDLE_VALUE {
        return String::new();
    }
    let mut ids = Vec::new();
    // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
    let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
    entry.dwSize = size_of::<THREADENTRY32>() as u32;
    // SAFETY: `snapshot` is open; `entry` is sized.
    let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
    while more {
        if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
            ids.push(entry.th32ThreadID);
        }
        // SAFETY: as above.
        more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
    }
    // SAFETY: we opened it.
    unsafe { CloseHandle(snapshot) };
    ids.sort_unstable();
    let total = ids.len();
    let shown = total.min(max_threads);
    let mut out = String::new();
    let mut snapshot_buf = vec![0u8; SNAPSHOT_BYTES];
    if shown < total {
        let _ = writeln!(out, "VIctory: stacks of {total} threads (showing first {shown})");
    } else {
        let _ = writeln!(out, "VIctory: stacks of {total} threads");
    }
    for id in ids.into_iter().take(shown) {
        // SAFETY: opens a thread of our own process.
        let thread = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                id,
            )
        };
        if thread.is_null() {
            let _ = writeln!(out, "  thread {id} <unavailable>");
            continue;
        }
        let (frames, (priority, base)) = frames_of(thread, &mut snapshot_buf);
        let _ = writeln!(
            out,
            "  thread {id} \"{}\" start {} priority {priority} (base {base})",
            name_of(thread),
            locate(start_of(thread))
        );
        if frames.is_empty() {
            let _ = writeln!(out, "    <no frames>");
        } else {
            for (i, pc) in frames.into_iter().enumerate() {
                let _ = writeln!(out, "    #{i:<2} {}", locate(pc as usize));
            }
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
    }
    if shown < total {
        let _ = writeln!(out, "  ... ({} more threads omitted)", total - shown);
    }
    out
}

/// Prints every other thread's stack to flushed stderr.
pub fn dump_stacks() {
    use std::io::Write;
    let text = format_stacks(usize::MAX);
    if text.is_empty() {
        return;
    }
    let mut stderr = std::io::stderr();
    let _ = stderr.write_all(text.as_bytes());
    let _ = stderr.flush();
}

/// Captures stack bytes `[Rsp..high)` while suspended, resumes immediately, and
/// unwinds strictly within the snapshot afterwards.
fn frames_of(thread: HANDLE, snapshot_buf: &mut [u8]) -> (Vec<u64>, (i32, i32)) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.teb.is_null() {
        return (frames, (0, 0));
    }
    // SAFETY: the TEB of a live thread of this process: its NT_TIB holds
    // the stack base at +8 and the stack limit at +0x10.
    let (high, low) = unsafe { (info.teb.add(1).read(), info.teb.add(2).read()) };
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    let mut got_ctx = false;
    let mut orig_rsp = 0usize;
    let mut copy_len = 0usize;
    // SAFETY: only reads `CONTEXT` and copies committed stack bytes `[Rsp..high)`
    // into preallocated `snapshot_buf` between `SuspendThread` and `ResumeThread`.
    unsafe {
        if SuspendThread(thread) == u32::MAX {
            return (frames, (info.priority, info.base_priority));
        }
        if GetThreadContext(thread, &mut context.0) != 0 {
            got_ctx = true;
            orig_rsp = context.0.Rsp as usize;
            if orig_rsp >= low && orig_rsp < high {
                copy_len = (high - orig_rsp).min(snapshot_buf.len());
                std::ptr::copy_nonoverlapping(
                    orig_rsp as *const u8,
                    snapshot_buf.as_mut_ptr(),
                    copy_len,
                );
            }
        }
        ResumeThread(thread);
    }
    if got_ctx {
        unwind_snapshot(context.0, orig_rsp, &snapshot_buf[..copy_len], &mut frames);
    }
    (frames, (info.priority, info.base_priority))
}

/// Validates that `entry`'s x64 unwind metadata will only access stack bytes
/// within `buf_base .. buf_base + buf_len` and relocates any active frame
/// pointer register from `orig_rsp..orig_rsp+buf_len` into the snapshot.
unsafe fn prepare_snapshot_unwind(
    image: u64,
    entry: *const c_void,
    ctx: &mut CONTEXT,
    orig_rsp: usize,
    buf_base: usize,
    buf_len: usize,
) -> Option<()> {
    const UNW_FLAG_CHAININFO: u8 = 0x04;
    let buf_end = buf_base + buf_len;
    let cur_rsp = ctx.Rsp as usize;
    let cur_rsp_off = cur_rsp.checked_sub(buf_base)?;
    let mut cur = entry.cast::<[u32; 3]>();
    let mut extra_frame_bytes = 0usize;
    let mut max_rel_read = 8usize;
    let mut relocated_reg: Option<u8> = None;
    let mut active_frame_off: Option<usize> = None;

    for depth in 0..8 {
        // SAFETY: `cur` comes from `RtlLookupFunctionEntry` or validated chain info inside `image`.
        let [begin_rva, _end_rva, mut unwind_rva] = unsafe { cur.read_unaligned() };
        let mut indir = 0u8;
        while unwind_rva & 1 != 0 {
            indir += 1;
            if indir > 8 {
                return None;
            }
            cur = (image as usize).checked_add((unwind_rva & !1) as usize)? as *const [u32; 3];
            // SAFETY: chained `RUNTIME_FUNCTION` within the image.
            let rf = unsafe { cur.read_unaligned() };
            unwind_rva = rf[2];
        }
        let info_ptr = (image as usize).checked_add(unwind_rva as usize)? as *const u8;
        // SAFETY: valid `UNWIND_INFO` header inside `image`.
        let [ver_flags, _prolog, count_codes, frame_reg_off] =
            unsafe { info_ptr.cast::<[u8; 4]>().read_unaligned() };
        if (ver_flags & 0x07) > 2 {
            return None;
        }
        let codes_ptr = unsafe { info_ptr.add(4).cast::<u16>() };
        let rip_in_fn = ctx.Rip.saturating_sub(image + u64::from(begin_rva));
        let mut frame_bytes = 0usize;
        let mut local_max_save = 0usize;
        let mut has_fpreg = false;
        let mut fpreg_active = false;
        let mut idx = 0usize;
        let count = usize::from(count_codes);
        while idx < count {
            // SAFETY: `idx < count_codes`.
            let word = unsafe { codes_ptr.add(idx).read_unaligned() };
            let code_off = u64::from(word & 0xFF);
            let op = ((word >> 8) & 0x0F) as u8;
            let info = ((word >> 12) & 0x0F) as u8;
            let executed = depth > 0 || code_off <= rip_in_fn;
            match op {
                0 => {
                    // UWOP_PUSH_NONVOL
                    if executed {
                        frame_bytes = frame_bytes.checked_add(8)?;
                    }
                    idx += 1;
                }
                1 => {
                    // UWOP_ALLOC_LARGE
                    let (step, sz) = if info == 0 {
                        if idx + 1 >= count {
                            return None;
                        }
                        let w1 = unsafe { codes_ptr.add(idx + 1).read_unaligned() };
                        (2usize, usize::from(w1) * 8)
                    } else {
                        if idx + 2 >= count {
                            return None;
                        }
                        let lo = unsafe { codes_ptr.add(idx + 1).read_unaligned() };
                        let hi = unsafe { codes_ptr.add(idx + 2).read_unaligned() };
                        (3usize, usize::try_from(u32::from(lo) | (u32::from(hi) << 16)).ok()?)
                    };
                    if executed {
                        frame_bytes = frame_bytes.checked_add(sz)?;
                    }
                    idx += step;
                }
                2 => {
                    // UWOP_ALLOC_SMALL
                    if executed {
                        frame_bytes = frame_bytes.checked_add((usize::from(info) + 1) * 8)?;
                    }
                    idx += 1;
                }
                3 => {
                    // UWOP_SET_FPREG
                    has_fpreg = true;
                    if executed {
                        fpreg_active = true;
                    }
                    idx += 1;
                }
                4 | 8 => {
                    // UWOP_SAVE_NONVOL | UWOP_SAVE_XMM128
                    if idx + 1 >= count {
                        return None;
                    }
                    let w1 = unsafe { codes_ptr.add(idx + 1).read_unaligned() };
                    let bytes = if op == 4 { usize::from(w1) * 8 + 8 } else { usize::from(w1) * 16 + 16 };
                    if executed {
                        local_max_save = local_max_save.max(bytes);
                    }
                    idx += 2;
                }
                5 | 9 => {
                    // UWOP_SAVE_NONVOL_FAR | UWOP_SAVE_XMM128_FAR
                    if idx + 2 >= count {
                        return None;
                    }
                    let lo = unsafe { codes_ptr.add(idx + 1).read_unaligned() };
                    let hi = unsafe { codes_ptr.add(idx + 2).read_unaligned() };
                    let off = usize::try_from(u32::from(lo) | (u32::from(hi) << 16)).ok()?;
                    let bytes = off.checked_add(if op == 5 { 8 } else { 16 })?;
                    if executed {
                        local_max_save = local_max_save.max(bytes);
                    }
                    idx += 3;
                }
                6 => idx += 1, // UWOP_EPILOG
                10 => {
                    // UWOP_PUSH_MACHFRAME
                    if executed {
                        frame_bytes = frame_bytes.checked_add(if info == 1 { 48 } else { 40 })?;
                    }
                    idx += 1;
                }
                _ => return None,
            }
        }

        let f_reg = frame_reg_off & 0x0F;
        let f_bias = usize::from(frame_reg_off >> 4) * 16;
        if (has_fpreg && fpreg_active) && f_reg != 0 && f_reg != 4 && active_frame_off.is_none() {
            let val = *gpr(ctx, f_reg) as usize;
            let rel_val = if val >= orig_rsp && val <= orig_rsp + buf_len {
                let moved = buf_base + (val - orig_rsp);
                *gpr(ctx, f_reg) = moved as u64;
                relocated_reg = Some(f_reg);
                moved
            } else if val >= buf_base && val <= buf_end {
                val
            } else {
                return None;
            };
            let base_ptr = rel_val.checked_sub(f_bias)?;
            active_frame_off = Some(base_ptr.checked_sub(buf_base)?);
        }

        let base_off = if depth == 0 {
            active_frame_off.unwrap_or(cur_rsp_off)
        } else {
            cur_rsp_off.checked_add(extra_frame_bytes)?
        };
        max_rel_read = max_rel_read.max(base_off.checked_sub(cur_rsp_off)? + local_max_save);
        extra_frame_bytes = (base_off - cur_rsp_off).checked_add(frame_bytes)?;

        if (ver_flags & UNW_FLAG_CHAININFO) == 0 {
            let needed_read = cur_rsp_off.checked_add(max_rel_read)?;
            let needed_ret = cur_rsp_off.checked_add(extra_frame_bytes)?.checked_add(8)?;
            if needed_read <= buf_len && needed_ret <= buf_len {
                return Some(());
            }
            if let Some(reg) = relocated_reg {
                let v = *gpr(ctx, reg) as usize;
                if let Some(off) = v.checked_sub(buf_base) {
                    *gpr(ctx, reg) = (orig_rsp + off) as u64;
                }
            }
            return None;
        }
        let chain_ptr = unsafe { info_ptr.add(4 + 2 * ((count + 1) & !1)).cast::<[u32; 3]>() };
        cur = chain_ptr;
    }
    None
}

fn unwind_snapshot(context: CONTEXT, orig_rsp: usize, snapshot: &[u8], frames: &mut Vec<u64>) {
    let mut aligned = crate::crash::Aligned16(context);
    let context = &mut aligned.0;
    frames.push(context.Rip);
    if snapshot.len() < 8 {
        return;
    }
    let buf_base = snapshot.as_ptr() as usize;
    let buf_len = snapshot.len();
    context.Rsp = buf_base as u64;
    while frames.len() < MAX_FRAMES {
        let rsp = context.Rsp as usize;
        let Some(rsp_off) = rsp.checked_sub(buf_base) else {
            break;
        };
        if rsp_off + 8 > buf_len {
            break;
        }
        let mut image = 0u64;
        // SAFETY: looks up unwind data in already-resume state for `context.Rip`.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, std::ptr::null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp .. rsp + 8` was verified inside `snapshot`.
            context.Rip = unsafe { (rsp as *const u64).read_unaligned() };
            context.Rsp += 8;
        } else {
            // SAFETY: bounds-checks `UNWIND_INFO` before calling `RtlVirtualUnwind`.
            let ok = unsafe {
                prepare_snapshot_unwind(image, entry.cast(), context, orig_rsp, buf_base, buf_len)
                    .is_some()
            };
            if !ok {
                break;
            }
            let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
            // SAFETY: `entry` belongs to `image`, `context` is aligned copy, and all
            // stack reads/pops are verified to lie within `snapshot`.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    std::ptr::null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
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

fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let (frames, _) = frames_of(thread, &mut snapshot);
        // Waiting in the kernel, several frames down from the thread start.
        assert!(frames.len() >= 3, "{frames:?}");
        assert!(start_of(thread) != 0);
        // SAFETY: opened above.
        unsafe { CloseHandle(thread) };
        dump_stacks();
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    #[test]
    fn format_stacks_captures_parked_threads_and_caps_count() {
        let mut threads = Vec::new();
        let mut stop_txs = Vec::new();
        let mut ids = Vec::new();
        for i in 0..2 {
            let (id_tx, id_rx) = std::sync::mpsc::channel();
            let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
            let t = std::thread::Builder::new()
                .name(format!("stack-test-{i}"))
                .spawn(move || {
                    // SAFETY: plain Win32 thread-ID query.
                    id_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
                    let _ = stop_rx.recv();
                })
                .unwrap();
            ids.push(id_rx.recv().unwrap());
            stop_txs.push(stop_tx);
            threads.push(t);
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        let full = format_stacks(64);
        assert!(full.contains("VIctory: stacks of "), "{full:?}");
        for id in &ids {
            assert!(
                full.contains(&format!("  thread {id} ")),
                "missing parked thread {id}: {full:?}"
            );
        }
        assert!(full.contains("    #0 "), "{full:?}");
        let capped = format_stacks(1);
        assert!(capped.contains("(showing first 1)"), "{capped:?}");
        assert!(capped.contains("more threads omitted)"), "{capped:?}");
        for tx in stop_txs {
            let _ = tx.send(());
        }
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn snapshot_unwind_handles_deep_frame_and_concurrent_lookups() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        let done = Arc::new(AtomicBool::new(false));
        let done_deep = done.clone();
        let deep = std::thread::Builder::new()
            .name("deep-stack-test".into())
            .spawn(move || {
                let _big = std::hint::black_box([0x5Au8; 600 * 1024]);
                while !done_deep.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            })
            .unwrap();
        let done_lookup = done.clone();
        let lookup = std::thread::Builder::new()
            .name("unwind-lookup-test".into())
            .spawn(move || {
                let addr = format_stacks as *const () as u64;
                while !done_lookup.load(Ordering::Relaxed) {
                    let mut base = 0u64;
                    // SAFETY: querying our own module address.
                    let _ = unsafe { RtlLookupFunctionEntry(addr, &mut base, std::ptr::null_mut()) };
                }
            })
            .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        for _ in 0..20 {
            let text = format_stacks(64);
            assert!(text.contains("VIctory: stacks of "));
            assert!(text.contains("    #0 "));
        }
        done.store(true, Ordering::Relaxed);
        deep.join().unwrap();
        lookup.join().unwrap();
    }
}
