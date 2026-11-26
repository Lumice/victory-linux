//! Where every thread is: `VICTORY_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;
use std::fmt::Write as _;

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{
    CloseHandle, FreeLibrary, HANDLE, HMODULE, INVALID_HANDLE_VALUE, LocalFree,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory, RtlLookupFunctionEntry,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GetModuleHandleExW,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
    PAGE_WRITECOPY, VirtualQuery,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread,
    ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, locate};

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
    // SAFETY: `ReadProcessMemory` safely copies from `GetCurrentProcess()` without
    // raising access violations on unreadable addresses.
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

/// Captures readable stack bytes `[Rsp..high)` while suspended, resumes
/// immediately, and unwinds strictly within the snapshot afterwards.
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
    // SAFETY: zeroed is a valid `CONTEXT` layout before setting `ContextFlags`.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    let mut got_ctx = false;
    let mut orig_rsp = 0usize;
    let mut copy_len = 0usize;
    // SAFETY: suspends `thread` only while reading its context, TEB stack bounds,
    // and committed readable stack bytes; `_suspended` resumes on scope exit.
    if unsafe { SuspendThread(thread) } == u32::MAX {
        return (frames, (info.priority, info.base_priority));
    }
    {
        let _suspended = SuspendedThread(thread);
        // SAFETY: `thread` is open with `THREAD_GET_CONTEXT`.
        if unsafe { GetThreadContext(thread, &mut context.0) } != 0 {
            got_ctx = true;
            orig_rsp = context.0.Rsp as usize;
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
                }
            }
        }
    }
    if got_ctx {
        unwind_snapshot(context.0, orig_rsp, &snapshot_buf[..copy_len], &mut frames);
    }
    (frames, (info.priority, info.base_priority))
}

/// Loader reference pin keeping a PE module mapped while its unwind metadata
/// is inspected.
struct PinnedModule(HMODULE);

impl Drop for PinnedModule {
    fn drop(&mut self) {
        // SAFETY: `self.0` was obtained with `GetModuleHandleExW` without
        // `GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT`.
        unsafe {
            FreeLibrary(self.0);
        }
    }
}

fn pin_module_at(addr: u64) -> Option<PinnedModule> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: increments the module loader refcount for the image containing `addr`.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            addr as usize as *const u16,
            &mut module,
        )
    };
    (ok != 0 && !module.is_null()).then_some(PinnedModule(module))
}

/// Fault-safe reader over a loaded PE64 image using `ReadProcessMemory` and a
/// single cached 4 KiB page so uncommitted PE section holes cannot fault.
struct ImageView {
    base: usize,
    size: usize,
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
        let opt_magic = view.read_u16_le(nt_off + 24)?;
        if pe_sig != 0x0000_4550 || opt_magic != 0x020B {
            return None;
        }
        let size_of_image = usize::try_from(view.read_u32_le(nt_off + 24 + 56)?).ok()?;
        if size_of_image < nt_off + 24 + 64 || size_of_image < 0x1000 {
            return None;
        }
        view.size = size_of_image;
        Some(view)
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

    let mut pops: Vec<(usize, u64)> = Vec::new();
    for _ in 0..16 {
        let Some(b0) = image.read_u8(pos) else {
            return None;
        };
        if b0 == 0xC3 || (b0 == 0xF3 && image.read_u8(pos + 1) == Some(0xC3)) {
            let mut sp = tmp[4];
            for (reg_idx, val) in pops {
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
        let pop_at = tmp[4].checked_add((pops.len() as u64) * 8);
        let Some(addr) = pop_at else {
            return Some(false);
        };
        let Some(val) = read_stack_u64(snapshot, orig_rsp, addr) else {
            return Some(false);
        };
        pops.push((reg, val));
        pos += step;
    }
    None
}

/// Unwinds one x64 frame strictly inside `image` and `snapshot` (using original
/// thread virtual stack addresses in `regs`), honoring `UNW_FLAG_CHAININFO`
/// (`(ver_flags >> 3) & 0x04`).
fn unwind_frame_from_table(
    image: &mut ImageView,
    entry_rva: usize,
    rip: &mut u64,
    regs: &mut [u64; 16],
    orig_rsp: usize,
    snapshot: &[u8],
) -> Option<()> {
    const UNW_FLAG_CHAININFO: u8 = 0x04;
    let rip_rva = usize::try_from(rip.checked_sub(image.base as u64)?).ok()?;
    let mut cur_rva = entry_rva;
    let mut mach_rip: Option<u64> = None;

    for depth in 0..16 {
        let mut begin_rva = usize::try_from(image.read_u32_le(cur_rva)?).ok()?;
        let mut end_rva = usize::try_from(image.read_u32_le(cur_rva + 4)?).ok()?;
        let mut unwind_rva = image.read_u32_le(cur_rva + 8)?;
        if depth == 0 && (rip_rva < begin_rva || rip_rva >= end_rva) {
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

        if depth == 0 && rip_rva >= begin_rva && (rip_rva - begin_rva) >= usize::from(prolog) {
            if let Some(done) =
                try_unwind_epilog(image, rip_rva, f_reg_u8, rip, regs, orig_rsp, snapshot)
            {
                return done.then_some(());
            }
        }

        let count = usize::from(count_codes);
        let codes_rva = info_rva.checked_add(4)?;
        let codes_bytes = count.checked_mul(2)?;
        image.check_range(codes_rva, codes_bytes)?;

        let rip_in_fn = if depth == 0 || (rip_rva >= begin_rva && rip_rva < end_rva) {
            rip_rva.saturating_sub(begin_rva)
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
                        mach_rip = Some(read_stack_u64(snapshot, orig_rsp, regs[4].checked_add(pad)?)?);
                        regs[4] = read_stack_u64(snapshot, orig_rsp, regs[4].checked_add(pad + 24)?)?;
                    }
                    idx += 1;
                }
                _ => return None,
            }
        }

        if (flags & UNW_FLAG_CHAININFO) == 0 {
            if let Some(next_rip) = mach_rip {
                *rip = next_rip;
            } else {
                let next_rip = read_stack_u64(snapshot, orig_rsp, regs[4])?;
                regs[4] = regs[4].checked_add(8)?;
                *rip = next_rip;
            }
            return Some(());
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

fn unwind_snapshot(context: CONTEXT, orig_rsp: usize, snapshot: &[u8], frames: &mut Vec<u64>) {
    let mut rip = context.Rip;
    let mut regs = context_regs(&context);
    frames.push(rip);
    if snapshot.len() < 8 {
        return;
    }
    while frames.len() < MAX_FRAMES {
        let mut handled = false;
        if let Some(_pinned) = pin_module_at(rip) {
            let mut image_base = 0u64;
            // SAFETY: `_pinned` holds a loader reference on the module owning `rip`.
            let entry =
                unsafe { RtlLookupFunctionEntry(rip, &mut image_base, std::ptr::null_mut()) };
            if !entry.is_null() {
                handled = true;
                if image_base as usize != _pinned.0 as usize {
                    break;
                }
                let Some(mut image) = ImageView::from_base(_pinned.0 as usize) else {
                    break;
                };
                let Some(entry_rva) = (entry as usize).checked_sub(image.base) else {
                    break;
                };
                if unwind_frame_from_table(
                    &mut image,
                    entry_rva,
                    &mut rip,
                    &mut regs,
                    orig_rsp,
                    snapshot,
                )
                .is_none()
                {
                    break;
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
        frames.push(rip);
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

    #[test]
    fn chained_unwind_and_guard_page_boundary_never_read_past_snapshot() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page_size = 4096usize;
        // SAFETY: reserves two contiguous pages; only page 0 is committed so any read at
        // `page0_end` faults immediately.
        let guard_region =
            unsafe { VirtualAlloc(std::ptr::null(), page_size * 2, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!guard_region.is_null());
        // SAFETY: commits only page 0 inside `guard_region`.
        let committed = unsafe {
            VirtualAlloc(guard_region, page_size, MEM_COMMIT, PAGE_READWRITE)
        };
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
        put_u16(&mut image, 0, 0x5A4D); // MZ
        put_u32(&mut image, 0x3C, 0x80);
        put_u32(&mut image, 0x80, 0x0000_4550); // PE\0\0
        put_u16(&mut image, 0x80 + 24, 0x020B); // PE32+
        put_u32(&mut image, 0x80 + 24 + 56, 0x4000);
        // Epilog bytes at 0x1050 (`add rsp, 0x10; pop rbx; ret`): [48 83 C4 10 5B C3].
        image[0x1050..0x1056].copy_from_slice(&[0x48, 0x83, 0xC4, 0x10, 0x5B, 0xC3]);

        // Chained child entry at 0x200 (`ver=1, flags=UNW_FLAG_CHAININFO -> ver_flags=0x21`).
        put_u32(&mut image, 0x200, 0x1000);
        put_u32(&mut image, 0x204, 0x1080);
        put_u32(&mut image, 0x208, 0x300);

        // Child UNWIND_INFO at 0x300: SET_FPREG(rbp, bias=16), SAVE_NONVOL(rbx, +8).
        image[0x300] = 0x01 | (0x04 << 3); // version 1 | (UNW_FLAG_CHAININFO << 3)
        image[0x301] = 0x10; // prolog
        image[0x302] = 3; // 3 code slots -> padded to 4 slots (8 bytes)
        image[0x303] = 0x15; // f_reg=5 (rbp), f_bias=1*16=16
        put_u16(&mut image, 0x304, uwop(0x08, 3, 0));
        put_u16(&mut image, 0x306, uwop(0x04, 4, 3));
        put_u16(&mut image, 0x308, 1); // offset = 1 * 8 = 8
        put_u16(&mut image, 0x30A, 0); // alignment pad
        // Chained RUNTIME_FUNCTION at 0x30C.
        put_u32(&mut image, 0x30C, 0x1000);
        put_u32(&mut image, 0x310, 0x1080);
        put_u32(&mut image, 0x314, 0x340);

        // Parent UNWIND_INFO at 0x340: ALLOC_SMALL 16 (info=1), PUSH_NONVOL(rsi).
        image[0x340] = 0x01; // version 1, flags=0
        image[0x341] = 0x10;
        image[0x342] = 2;
        image[0x343] = 0;
        put_u16(&mut image, 0x344, uwop(0x08, 2, 1)); // +16 bytes
        put_u16(&mut image, 0x346, uwop(0x04, 0, 6)); // pop rsi

        // 1. Full 48-byte snapshot flush against guard page succeeds across chain.
        let full_rsp = page0_end - 48;
        let full_words = [
            0u64,                 // +0
            0u64,                 // +8
            0u64,                 // +16 (frame_base = orig_rsp + 16)
            0xCAFE_BABE_0000_0001, // +24 (frame_base + 8 -> rbx)
            0xDEAD_BEEF_0000_0002, // +32 (pushed rsi)
            0x7FF7_1234_5678_0000, // +40 (return RIP)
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
        regs[5] = (full_rsp + 32) as u64; // rbp -> rbp - 16 == full_rsp + 16
        let mut rip = image.as_ptr() as u64 + 0x1020; // body before any epilog
        let mut pe = ImageView::from_base(image.as_ptr() as usize).expect("valid PE64 image");
        assert_eq!(pe.size, 0x4000);
        assert!(
            unwind_frame_from_table(&mut pe, 0x200, &mut rip, &mut regs, full_rsp, snap_full)
                .is_some()
        );
        assert_eq!(rip, 0x7FF7_1234_5678_0000);
        assert_eq!(regs[3], 0xCAFE_BABE_0000_0001);
        assert_eq!(regs[6], 0xDEAD_BEEF_0000_0002);
        assert_eq!(regs[4], (full_rsp + 48) as u64);

        // 2. Truncated 40-byte snapshot flush against uncommitted page 1: parent's return
        // address sits at `page0_end`, so chained validation must stop cleanly without reading it.
        let trunc_rsp = page0_end - 40;
        let trunc_words = [
            0u64,
            0u64,
            0u64,
            0xCAFE_BABE_0000_0001,
            0xDEAD_BEEF_0000_0002,
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                trunc_words.as_ptr().cast::<u8>(),
                trunc_rsp as *mut u8,
                40,
            );
        }
        let snap_trunc = unsafe { std::slice::from_raw_parts(trunc_rsp as *const u8, 40) };
        let mut trunc_regs = [0u64; 16];
        trunc_regs[4] = trunc_rsp as u64;
        trunc_regs[5] = (trunc_rsp + 32) as u64;
        let mut trunc_rip = image.as_ptr() as u64 + 0x1020;
        assert!(
            unwind_frame_from_table(
                &mut pe,
                0x200,
                &mut trunc_rip,
                &mut trunc_regs,
                trunc_rsp,
                snap_trunc,
            )
            .is_none()
        );

        // 3. MACHFRAME (with error code) and epilog (`add rsp, 0x10; pop rbx; ret`).
        put_u32(&mut image, 0x210, 0x1100);
        put_u32(&mut image, 0x214, 0x1140);
        put_u32(&mut image, 0x218, 0x380);
        image[0x380] = 0x01;
        image[0x381] = 0x04;
        image[0x382] = 1;
        image[0x383] = 0;
        put_u16(&mut image, 0x384, uwop(0x02, 10, 1)); // UWOP_PUSH_MACHFRAME errcode

        // Refresh view after writing 0x210/0x380 entries in page 0.
        let mut pe = ImageView::from_base(image.as_ptr() as usize).expect("valid PE64 image");
        let mach_rsp = page0_end - 48;
        let mach_frame = [
            0xEEu64,               // +0 errcode
            0x7FF7_9999_0001_0000, // +8 OldRIP
            0x33u64,               // +16 CS
            0x202u64,              // +24 RFLAGS
            0x0000_0000_8888_7777, // +32 OldRSP
            0x2Bu64,               // +40 SS
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                mach_frame.as_ptr().cast::<u8>(),
                mach_rsp as *mut u8,
                48,
            );
        }
        let snap_mach = unsafe { std::slice::from_raw_parts(mach_rsp as *const u8, 48) };
        let mut mach_regs = [0u64; 16];
        mach_regs[4] = mach_rsp as u64;
        let mut mach_rip = image.as_ptr() as u64 + 0x1110;
        assert!(
            unwind_frame_from_table(
                &mut pe,
                0x210,
                &mut mach_rip,
                &mut mach_regs,
                mach_rsp,
                snap_mach,
            )
            .is_some()
        );
        assert_eq!(mach_rip, 0x7FF7_9999_0001_0000);
        assert_eq!(mach_regs[4], 0x0000_0000_8888_7777);

        let ep_rsp = page0_end - 32;
        let ep_words = [0u64, 0u64, 0xBBBB_1111_2222_3333u64, 0x7FF7_ABCD_0000_0000u64];
        unsafe {
            std::ptr::copy_nonoverlapping(ep_words.as_ptr().cast::<u8>(), ep_rsp as *mut u8, 32);
        }
        let snap_ep = unsafe { std::slice::from_raw_parts(ep_rsp as *const u8, 32) };
        let mut ep_regs = [0u64; 16];
        ep_regs[4] = ep_rsp as u64;
        let mut ep_rip = image.as_ptr() as u64 + 0x1050;
        assert!(
            unwind_frame_from_table(&mut pe, 0x200, &mut ep_rip, &mut ep_regs, ep_rsp, snap_ep)
                .is_some()
        );
        assert_eq!(ep_rip, 0x7FF7_ABCD_0000_0000);
        assert_eq!(ep_regs[3], 0xBBBB_1111_2222_3333);
        assert_eq!(ep_regs[4], (ep_rsp + 32) as u64);

        // Truncated epilog (only 24 bytes -> return addr past page0_end) stops cleanly without mutating.
        let trunc_ep_rsp = page0_end - 24;
        unsafe {
            std::ptr::copy_nonoverlapping(
                ep_words.as_ptr().cast::<u8>(),
                trunc_ep_rsp as *mut u8,
                24,
            );
        }
        let snap_trunc_ep = unsafe { std::slice::from_raw_parts(trunc_ep_rsp as *const u8, 24) };
        let mut trunc_ep_regs = [0u64; 16];
        trunc_ep_regs[4] = trunc_ep_rsp as u64;
        trunc_ep_regs[3] = 0x1234;
        let mut trunc_ep_rip = image.as_ptr() as u64 + 0x1050;
        assert!(
            unwind_frame_from_table(
                &mut pe,
                0x200,
                &mut trunc_ep_rip,
                &mut trunc_ep_regs,
                trunc_ep_rsp,
                snap_trunc_ep,
            )
            .is_none()
        );
        assert_eq!(trunc_ep_regs[3], 0x1234);

        // SAFETY: frees the reserved guard allocation.
        unsafe { VirtualFree(guard_region, 0, MEM_RELEASE) };
    }

    #[test]
    fn uncommitted_section_hole_inside_size_of_image_fails_without_fault() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let page_size = 4096usize;
        // Reserve two contiguous pages (SizeOfImage = 0x2000), commit only page 0 so page 1
        // acts as an uncommitted PE section hole.
        // SAFETY: private 2-page VirtualAlloc with page 1 intentionally uncommitted.
        let region =
            unsafe { VirtualAlloc(std::ptr::null(), page_size * 2, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!region.is_null());
        // SAFETY: commits only page 0.
        assert_eq!(
            unsafe { VirtualAlloc(region, page_size, MEM_COMMIT, PAGE_READWRITE) },
            region
        );
        // SAFETY: page 0 is 4096 committed RW bytes.
        let p0 = unsafe { std::slice::from_raw_parts_mut(region.cast::<u8>(), page_size) };
        let put_u16 = |buf: &mut [u8], off: usize, val: u16| {
            buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
        };
        let put_u32 = |buf: &mut [u8], off: usize, val: u32| {
            buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
        };
        put_u16(p0, 0, 0x5A4D);
        put_u32(p0, 0x3C, 0x80);
        put_u32(p0, 0x80, 0x0000_4550);
        put_u16(p0, 0x80 + 24, 0x020B);
        put_u32(p0, 0x80 + 24 + 56, 0x2000);
        // RUNTIME_FUNCTION at 0x200 covering RIP RVA 0x0FF0..0x1040, pointing unwind metadata
        // into uncommitted page 1 at RVA 0x1020.
        put_u32(p0, 0x200, 0x0FF0);
        put_u32(p0, 0x204, 0x1040);
        put_u32(p0, 0x208, 0x1020);

        let mut pe = ImageView::from_base(region as usize).expect("header in page 0 validates");
        assert_eq!(pe.size, 0x2000);
        let snap = [0u8; 64];
        let mut regs = [0u64; 16];
        regs[4] = snap.as_ptr() as u64;
        let mut rip = region as u64 + 0x0FF0;
        assert!(
            unwind_frame_from_table(&mut pe, 0x200, &mut rip, &mut regs, snap.as_ptr() as usize, &snap)
                .is_none(),
            "reading unwind info from uncommitted page 1 must fail cleanly without faulting"
        );
        // SAFETY: releases the 2-page reservation.
        unsafe { VirtualFree(region, 0, MEM_RELEASE) };
    }

    #[test]
    fn stack_capture_stops_at_guard_and_noaccess_pages_without_fault_or_guard_loss() {
        use std::sync::{Arc, Condvar, Mutex};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        };
        let page_size = 4096usize;
        // Allocate 3 contiguous committed pages: page 0 RW, page 1 PAGE_GUARD, page 2 PAGE_NOACCESS.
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

        // Verify PAGE_GUARD was preserved on page 1 rather than consumed by a probe.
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

        // Starting directly inside PAGE_NOACCESS yields 0 bytes without faulting.
        assert_eq!(
            copy_readable_stack(p0 + page_size * 2, p0 + page_size * 3, &mut snap),
            0
        );

        // Live sleeping thread test: `frames_of` captures, unwinds, and resumes cleanly.
        let gate = Arc::new((Mutex::new((false, 0u32)), Condvar::new()));
        let gate_bg = gate.clone();
        let worker = std::thread::spawn(move || {
            let (lock, cv) = &*gate_bg;
            // SAFETY: queries current Win32 thread id.
            let tid = unsafe { GetCurrentThreadId() };
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.1 = tid;
            cv.notify_all();
            while !st.0 {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        });
        let tid = {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.1 == 0 {
                st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.1
        };
        // SAFETY: opens live worker thread of this process.
        let h = unsafe {
            OpenThread(
                THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                0,
                tid,
            )
        };
        assert!(!h.is_null());
        let mut thread_snap = vec![0u8; SNAPSHOT_BYTES];
        let (thread_frames, _) = frames_of(h, &mut thread_snap);
        assert!(!thread_frames.is_empty());
        // SAFETY: closes handle opened above.
        unsafe { CloseHandle(h) };
        {
            let (lock, cv) = &*gate;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.0 = true;
            cv.notify_all();
        }
        worker.join().unwrap();
        // SAFETY: frees 3-page allocation.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
    }
}
