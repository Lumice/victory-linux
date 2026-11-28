//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first suspends it (its suspend
//! routines run, and it has a second to save) and then ends the process.
//! Closing the title's window does the same here; a new launch then starts
//! `victory` again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

type Routine = extern "system" fn(quiesced: u8, context: *mut c_void);

/// Registration id, routine and context of each suspend routine.
static ROUTINES: Mutex<Vec<(usize, Routine, usize)>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<(usize, Routine, usize)>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

const ERROR_INVALID_PARAMETER: u32 = 87;

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    routines().push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("victory.wndproc");

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    hwnd
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches).
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let fitted = fit_into(&area, width, height);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        return (x, y, width, height);
    }
    tracing::info!(width, height, to = ?fitted, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// The window's client size: `VICTORY_WINDOW_SIZE` or `VICTORY_RESOLUTION`.
fn requested_frame() -> Option<(i32, i32)> {
    static SIZE: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        let text = std::env::var("VICTORY_WINDOW_SIZE")
            .or_else(|_| std::env::var("VICTORY_RESOLUTION"))
            .ok()?;
        let (w, h) = text.split_once('x')?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    })
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
        // [patch] Borderless, reachable, and smaller than the screen when
        // explicitly requested (`VICTORY_BORDERLESS=1` or `VICTORY_WINDOW_PERCENT`):
        // avoids independent-flip black screens on drivers that need DWM composition,
        // while keeping the normal title-bar window by default.
        let borderless = std::env::var_os("VICTORY_BORDERLESS").is_some_and(|v| v == "1")
            || std::env::var_os("VICTORY_WINDOW_PERCENT").is_some();
        if borderless && let Some((frame_w, frame_h)) = requested_frame() {
            let percent = std::env::var("VICTORY_WINDOW_PERCENT")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .filter(|v| *v > 0 && *v <= 100)
                .unwrap_or(100);
            let w = frame_w * percent as i32 / 100;
            let h = frame_h * percent as i32 / 100;
            let x = (frame_w - w) / 2;
            let y = (frame_h - h) / 2;
            let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let popup = (style & !(wm::WS_CAPTION | wm::WS_THICKFRAME | wm::WS_SYSMENU))
                | wm::WS_POPUP
                | wm::WS_VISIBLE;
            let _ = wm::SetWindowLongW(hwnd, wm::GWL_STYLE, popup as i32);
            let ex = wm::GetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE) as u32;
            let _ = wm::SetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE, (ex | wm::WS_EX_APPWINDOW) as isize);
            let _ = wm::SetWindowPos(hwnd, std::ptr::null_mut(), x, y, w, h, wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER);
        }
        if fullscreen_wanted() && wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_CHILD == 0 {
            enter_fullscreen(hwnd);
        }
    }
}

/// Opt-in borderless fullscreen (`VICTORY_FULLSCREEN=1`, off by default):
/// the title's top-level window loses its frame and covers its monitor.
/// The swap chain keeps the title's frame size and is stretched to the
/// window when shown, as for any other window size. Alt+Enter switches
/// between fullscreen and the window it had before.
fn fullscreen_wanted() -> bool {
    static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| std::env::var("VICTORY_FULLSCREEN").is_ok_and(|v| v.trim() == "1"))
}

/// The fullscreen window (0 for none), held over its monitor.
static FULLSCREEN: AtomicUsize = AtomicUsize::new(0);

/// The fullscreen window's style, extended style and window rectangle
/// from before it was made fullscreen, for Alt+Enter to go back to.
static WINDOWED: Mutex<Option<(u32, u32, RECT)>> = Mutex::new(None);

/// `style` without a caption or frame: a popup, shown.
fn popup_style(style: u32) -> u32 {
    let frame = wm::WS_CAPTION
        | wm::WS_THICKFRAME
        | wm::WS_SYSMENU
        | wm::WS_MINIMIZEBOX
        | wm::WS_MAXIMIZEBOX
        | wm::WS_MAXIMIZE
        | wm::WS_MINIMIZE;
    (style & !frame) | wm::WS_POPUP | wm::WS_VISIBLE
}

/// The whole of the monitor `hwnd` is on (most of it, or the nearest).
fn monitor_rect(hwnd: HWND) -> Option<RECT> {
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    // SAFETY: plain queries; the size is set as the call wants it.
    unsafe {
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..std::mem::zeroed()
        };
        (!monitor.is_null() && GetMonitorInfoW(monitor, &mut info) != 0)
            .then_some(info.rcMonitor)
            .filter(|r| r.right > r.left && r.bottom > r.top)
    }
}

/// Makes `hwnd` a borderless window over its monitor, noting how it was.
fn enter_fullscreen(hwnd: HWND) {
    let Some(screen) = monitor_rect(hwnd) else {
        tracing::warn!("VICTORY_FULLSCREEN=1: no monitor found; the window stays as it is");
        return;
    };
    // SAFETY: plain calls on a window of this process.
    unsafe {
        let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
        let ex = wm::GetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE) as u32;
        let mut was = RECT::default();
        let _ = wm::GetWindowRect(hwnd, &mut was);
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some((style, ex, was));
        FULLSCREEN.store(hwnd as usize, Ordering::SeqCst);
        let _ = wm::SetWindowLongW(hwnd, wm::GWL_STYLE, popup_style(style) as i32);
        let ex = (ex | wm::WS_EX_APPWINDOW) & !(wm::WS_EX_WINDOWEDGE | wm::WS_EX_CLIENTEDGE);
        let _ = wm::SetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE, ex as isize);
        let _ = wm::SetWindowPos(
            hwnd,
            wm::HWND_TOP,
            screen.left,
            screen.top,
            screen.right - screen.left,
            screen.bottom - screen.top,
            wm::SWP_FRAMECHANGED | wm::SWP_SHOWWINDOW | wm::SWP_NOOWNERZORDER,
        );
        let mut client = RECT::default();
        let _ = wm::GetClientRect(hwnd, &mut client);
        tracing::info!(
            left = screen.left,
            top = screen.top,
            width = screen.right - screen.left,
            height = screen.bottom - screen.top,
            client_width = client.right - client.left,
            client_height = client.bottom - client.top,
            "fullscreen: borderless window over the monitor (VICTORY_FULLSCREEN=1; Alt+Enter toggles)"
        );
    }
}

/// Gives `hwnd` back the frame and place it had before fullscreen.
fn leave_fullscreen(hwnd: HWND) {
    FULLSCREEN.store(0, Ordering::SeqCst);
    let Some((style, ex, was)) = *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) else {
        return;
    };
    // SAFETY: plain calls on a window of this process.
    unsafe {
        let _ = wm::SetWindowLongW(hwnd, wm::GWL_STYLE, (style | wm::WS_VISIBLE) as i32);
        let _ = wm::SetWindowLongPtrW(hwnd, wm::GWL_EXSTYLE, ex as isize);
        let _ = wm::SetWindowPos(
            hwnd,
            std::ptr::null_mut(),
            was.left,
            was.top,
            was.right - was.left,
            was.bottom - was.top,
            wm::SWP_FRAMECHANGED | wm::SWP_SHOWWINDOW | wm::SWP_NOZORDER | wm::SWP_NOOWNERZORDER,
        );
    }
    tracing::info!(
        width = was.right - was.left,
        height = was.bottom - was.top,
        "fullscreen: left (Alt+Enter); back to the window"
    );
}

/// Alt+Enter, first press (not a repeat): `WM_SYSKEYDOWN` for Enter with
/// the context bit (Alt held) set and the previous-state bit clear.
fn is_alt_enter(message: u32, wparam: WPARAM, lparam: LPARAM) -> bool {
    const VK_RETURN: usize = 0x0D;
    message == wm::WM_SYSKEYDOWN
        && wparam == VK_RETURN
        && lparam & (1 << 29) != 0
        && lparam & (1 << 30) == 0
}

/// The place the system is about to give a fullscreen window, kept over
/// its monitor: the title cannot move or size it off.
fn hold_over(pos: &mut wm::WINDOWPOS, screen: &RECT) {
    if pos.flags & wm::SWP_NOMOVE == 0 {
        (pos.x, pos.y) = (screen.left, screen.top);
    }
    if pos.flags & wm::SWP_NOSIZE == 0 {
        (pos.cx, pos.cy) = (screen.right - screen.left, screen.bottom - screen.top);
    }
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // [patch] Black background instead of the class's white brush.
    if message == wm::WM_ERASEBKGND {
        unsafe {
            use windows_sys::Win32::Graphics::Gdi::{CreateSolidBrush, DeleteObject, FillRect};
            let brush = CreateSolidBrush(0x0000_0000);
            if !brush.is_null() {
                let mut rc = RECT::default();
                let _ = wm::GetClientRect(hwnd, &mut rc);
                FillRect(wparam as *mut c_void, &rc, brush);
                let _ = DeleteObject(brush);
            }
        }
        return 1;
    }
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // Fullscreen (opt-in): Alt+Enter switches it, and the title cannot
    // move or size the window off its monitor meanwhile.
    if fullscreen_wanted() && is_alt_enter(message, wparam, lparam) {
        if FULLSCREEN.load(Ordering::SeqCst) == hwnd as usize {
            leave_fullscreen(hwnd);
        } else {
            enter_fullscreen(hwnd);
        }
        return 0;
    }
    if message == wm::WM_WINDOWPOSCHANGING
        && lparam != 0
        && FULLSCREEN.load(Ordering::SeqCst) == hwnd as usize
    {
        // SAFETY: the title's procedure first, called the way the system
        // would; then the place it leaves, which the system passes.
        unsafe {
            let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(wm::GetPropW(hwnd, TITLE_PROC));
            let result = wm::CallWindowProcW(title, hwnd, message, wparam, lparam);
            if let Some(screen) = monitor_rect(hwnd) {
                hold_over(&mut *(lparam as *mut wm::WINDOWPOS), &screen);
            }
            return result;
        }
    }
    // A held mouse is let go when the window stops being the active one
    // (Alt+Tab, another window clicked), not only at the next input poll.
    if (message == wm::WM_KILLFOCUS
        || (message == wm::WM_ACTIVATE && wparam & 0xFFFF == wm::WA_INACTIVE as usize))
        && super::gameinput::mouse_held()
    {
        super::gameinput::let_go();
    }
    // While the mouse turns the camera its pointer is held in the window's
    // middle; hidden there.
    if message == wm::WM_SETCURSOR
        && (lparam & 0xFFFF) as u32 == wm::HTCLIENT
        && super::gameinput::mouse_held()
    {
        // SAFETY: plain call.
        unsafe { wm::SetCursor(std::ptr::null_mut()) };
        return 1;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let suspend = routines().clone();
    tracing::info!(routines = suspend.len(), "{why}: suspending the title");
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        for (_, routine, context) in suspend {
            routine(1, context as *mut c_void);
        }
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(SUSPEND_DEADLINE);
        late("title did not finish suspending in time");
    });
}

/// Set in the environment of a relaunched `victory`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "VICTORY_RELAUNCHED_FROM";

/// Starts `victory` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `victory`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // Compiled host pipelines kept for the next run.
    #[cfg(windows)]
    victory_gpu::pipeline::save_pipeline_cache();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn fullscreen_style_drops_the_frame() {
        let style = popup_style(wm::WS_OVERLAPPEDWINDOW | wm::WS_VISIBLE | wm::WS_CLIPCHILDREN);
        assert_eq!(style & (wm::WS_CAPTION | wm::WS_THICKFRAME | wm::WS_SYSMENU), 0);
        assert_eq!(style & (wm::WS_MINIMIZEBOX | wm::WS_MAXIMIZEBOX), 0);
        assert_ne!(style & wm::WS_POPUP, 0);
        assert_ne!(style & wm::WS_VISIBLE, 0);
        assert_ne!(style & wm::WS_CLIPCHILDREN, 0, "other bits are kept");
        // A maximised or minimised window comes out neither.
        let style = popup_style(wm::WS_OVERLAPPEDWINDOW | wm::WS_MAXIMIZE | wm::WS_MINIMIZE);
        assert_eq!(style & (wm::WS_MAXIMIZE | wm::WS_MINIMIZE), 0);
    }

    #[test]
    fn only_a_first_alt_enter_switches_fullscreen() {
        let alt = 1 << 29;
        assert!(is_alt_enter(wm::WM_SYSKEYDOWN, 0x0D, alt | 1));
        assert!(!is_alt_enter(wm::WM_SYSKEYDOWN, 0x0D, alt | 1 << 30), "a repeat");
        assert!(!is_alt_enter(wm::WM_SYSKEYDOWN, 0x0D, 1), "no Alt");
        assert!(!is_alt_enter(wm::WM_KEYDOWN, 0x0D, alt), "not a system key");
        assert!(!is_alt_enter(wm::WM_SYSKEYDOWN, 0x41, alt), "Alt+A");
    }

    #[test]
    fn a_fullscreen_window_is_held_over_its_monitor() {
        let screen = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        let mut pos = wm::WINDOWPOS {
            x: 100,
            y: 50,
            cx: 1280,
            cy: 720,
            ..unsafe { std::mem::zeroed() }
        };
        hold_over(&mut pos, &screen);
        assert_eq!((pos.x, pos.y, pos.cx, pos.cy), (0, 0, 2560, 1440));
        // A change that leaves the size (or place) alone keeps doing so.
        let mut pos = wm::WINDOWPOS {
            x: 7,
            y: 9,
            cx: 3,
            cy: 4,
            flags: wm::SWP_NOSIZE | wm::SWP_NOMOVE,
            ..unsafe { std::mem::zeroed() }
        };
        hold_over(&mut pos, &screen);
        assert_eq!((pos.x, pos.y, pos.cx, pos.cy), (7, 9, 3, 4));
    }

    #[test]
    #[ignore = "the held-mouse flag is process-wide, and other window tests running in parallel let it go (fails on the Windows CI runner); run alone with --ignored --test-threads=1"]
    fn deactivating_the_window_lets_a_held_mouse_go() {
        use crate::modules::gameinput::{hold_for_test, mouse_held};
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("held"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window; messages sent the way the system sends them.
        unsafe {
            hold_for_test(true);
            wm::SendMessageW(hwnd, wm::WM_ACTIVATE, wm::WA_ACTIVE as usize, 0);
            assert!(mouse_held(), "becoming active keeps it");
            wm::SendMessageW(hwnd, wm::WM_ACTIVATE, wm::WA_INACTIVE as usize, 0);
            assert!(!mouse_held(), "Alt+Tab or another window lets it go");
            hold_for_test(true);
            wm::SendMessageW(hwnd, wm::WM_KILLFOCUS, 0, 0);
            assert!(!mouse_held(), "so does losing the keyboard focus");
            wm::DestroyWindow(hwnd);
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }
}
