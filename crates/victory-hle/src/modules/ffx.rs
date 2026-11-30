//! `amd_fidelityfx_loader_xbox.dll`: the upscale dispatch.
//!
//! The title's Series S mode renders below its output size and calls the
//! console's FidelityFX upscaler to make the output. The loader and the
//! upscaler are the title's own DLLs and run as they are, but the
//! upscaler's passes are compute pipelines in a container we do not
//! translate: its output stayed black. `ffxDispatch` alone is taken here:
//! an upscale dispatch becomes a plain stretch of the colour input
//! (`victory_gpu::list::upscale_stretch`); anything else, and an upscale we
//! could not stretch, goes to the title's DLL.
//!
//! With DLSS or DLSS Frame Generation on (`victory_gpu::streamline`,
//! `VICTORY_DLSS=1`, `VICTORY_FRAMEGEN=1`, the app then patches the title's
//! FidelityFX path in), an upscale dispatch goes to Streamline first: DLSS
//! records the upscaling at that place of the title's list, from the same
//! textures into the same output, and frame generation notes its depth and
//! motion vectors for the present; where DLSS does not take it, the stretch
//! runs as before. `ffxCreateContext` and `ffxDestroyContext` are taken too
//! then, for the context's flags (HDR, inverted depth, automatic exposure)
//! and to let DLSS free what it made. Without those switches nothing of this
//! runs and only `ffxDispatch` is taken, as before.
//!
//! The structures are the public FidelityFX API's (`ffx_api.h`,
//! `ffx_upscale.h`): a header of a type and a next pointer, and resources of
//! a pointer, a 32-byte description and a state. The full dispatch layout
//! and the context hooks are ported from victory-nvidia
//! (trustno1-coder/victory-nvidia @ 829188e9,
//! `crates/victory-hle/src/modules/fidelityfx.rs`, GPL-3.0-or-later, from
//! DexNom/VIctory).

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// The DLL whose `ffxDispatch` is taken.
pub const LOADER: &str = "amd_fidelityfx_loader_xbox.dll";

static REAL: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE: AtomicUsize = AtomicUsize::new(0);
static REAL_DESTROY: AtomicUsize = AtomicUsize::new(0);

/// The title's own `ffxDispatch`, for what is not stretched here.
pub fn set_real_dispatch(address: usize) {
    REAL.store(address, Ordering::Relaxed);
}

/// The title's own `ffxCreateContext` and `ffxDestroyContext` (taken only
/// with [`takes_contexts`]).
pub fn set_real_contexts(create: usize, destroy: usize) {
    REAL_CREATE.store(create, Ordering::Relaxed);
    REAL_DESTROY.store(destroy, Ordering::Relaxed);
}

/// Whether the title's `ffxCreateContext` and `ffxDestroyContext` are bound
/// to ours ([`create_address`], [`destroy_address`]): DLSS or frame
/// generation is on.
pub fn takes_contexts() -> bool {
    #[cfg(windows)]
    let serving = victory_gpu::streamline::serving();
    #[cfg(not(windows))]
    let serving = false;
    serving
}

#[repr(C)]
struct Header {
    kind: u64,
    next: *const Header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *const c_void,
    description: [u32; 8],
    state: u32,
}

/// One upscaling: the command list, then colour, depth, motion vectors,
/// exposure, reactive mask, transparency mask and output; jitter,
/// motion-vector scale, sizes, sharpening, frame time (ms), pre-exposure,
/// reset, camera and flags. (The C `bool`s are read as bytes.)
#[repr(C)]
struct Upscale {
    header: Header,
    list: *const c_void,
    colour: Resource,
    depth: Resource,
    motion: Resource,
    exposure: Resource,
    reactive: Resource,
    composition: Resource,
    output: Resource,
    jitter: [f32; 2],
    motion_scale: [f32; 2],
    render: [u32; 2],
    upscale: [u32; 2],
    enable_sharpening: u8,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: u8,
    camera_near: f32,
    camera_far: f32,
    camera_fov_angle_vertical: f32,
    view_space_to_meters_factor: f32,
    flags: u32,
}

/// An upscaler context: flags, largest render and output sizes, a message
/// callback.
#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    message: usize,
}

const _: () = assert!(size_of::<Resource>() == 48);
const _: () = assert!(std::mem::offset_of!(Upscale, output) == 0x138);
const _: () = assert!(size_of::<Upscale>() == 0x1b0);
const _: () = assert!(size_of::<CreateUpscale>() == 0x30);

/// `FFX_API_RETURN_ERROR`: what a dispatch nothing could answer returns.
const ERROR: u32 = 1;
/// `FFX_API_RETURN_ERROR_PARAMETER`.
const PARAMETER: u32 = 6;

/// `FFX_API_DISPATCH_DESC_TYPE_UPSCALE`.
const UPSCALE: u64 = 0x0001_0001;
/// `FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE`.
const CREATE_UPSCALE: u64 = 0x0001_0000;

type Dispatch = extern "system" fn(*mut *mut c_void, *const Header) -> u32;
type Create = extern "system" fn(*mut *mut c_void, *const Header, *const c_void) -> u32;
type Destroy = extern "system" fn(*mut *mut c_void, *const c_void) -> u32;

/// The upscaler context's creation flags and largest output (the title
/// makes one at a time; the last made is the one named).
static CONTEXT_FLAGS: AtomicU32 = AtomicU32::new(0);
static CONTEXT_OUTPUT: AtomicUsize = AtomicUsize::new(0);

/// The description of type `kind` in the chain from `desc` (the API lets
/// the main one be anywhere in it; titles put it first), at most 16 deep.
fn find(desc: *const Header, kind: u64) -> Option<*const Header> {
    let mut at = desc;
    for _ in 0..16 {
        // SAFETY: the title passes a chain of descriptions, each starting
        // with its type and the next one's address.
        let header = unsafe { at.as_ref() }?;
        if header.kind == kind {
            return Some(at);
        }
        at = header.next;
    }
    None
}

extern "system" fn create_context(context: *mut *mut c_void, desc: *const Header, memory: *const c_void) -> u32 {
    let real = REAL_CREATE.load(Ordering::Relaxed);
    if real == 0 {
        return PARAMETER;
    }
    if let Some(create) = find(desc, CREATE_UPSCALE) {
        // SAFETY: an upscaler description, by its type.
        let asked = unsafe { &*create.cast::<CreateUpscale>() };
        CONTEXT_FLAGS.store(asked.flags, Ordering::Relaxed);
        CONTEXT_OUTPUT.store((asked.max_output[0] as usize) << 32 | asked.max_output[1] as usize, Ordering::Relaxed);
        tracing::info!(
            flags = format_args!("{:#x}", asked.flags),
            max_render = ?asked.max_render,
            max_output = ?asked.max_output,
            "FidelityFX: the title makes its upscaler"
        );
    }
    // SAFETY: the title's own `ffxCreateContext`, with its own arguments.
    unsafe { std::mem::transmute::<usize, Create>(real)(context, desc, memory) }
}

extern "system" fn destroy_context(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    let real = REAL_DESTROY.load(Ordering::Relaxed);
    if real == 0 {
        return PARAMETER;
    }
    #[cfg(windows)]
    victory_gpu::streamline::upscaler_destroyed();
    // SAFETY: the title's own `ffxDestroyContext`, with its own arguments.
    unsafe { std::mem::transmute::<usize, Destroy>(real)(context, memory) }
}

/// Each reason Streamline did not take an upscaling, once.
#[cfg(windows)]
fn refused(why: &'static str) {
    static SEEN: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&why) {
        seen.push(why);
        tracing::warn!("FidelityFX: DLSS does not take the upscaling, the stretch runs: {why}");
    }
}

/// An upscaling in `victory_gpu::streamline`'s terms. The output size is the
/// context's largest when the dispatch names none (as FidelityFX reads it).
#[cfg(windows)]
fn streamline_upscale(d: &Upscale, context: *mut *mut c_void) -> victory_gpu::streamline::Upscale {
    let packed = CONTEXT_OUTPUT.load(Ordering::Relaxed);
    let context_output = [(packed >> 32) as u32, packed as u32];
    let output = if d.upscale == [0, 0] { context_output } else { d.upscale };
    let r = |r: &Resource| (r.resource, r.state);
    victory_gpu::streamline::Upscale {
        context: context as usize,
        list: d.list,
        resources: [
            r(&d.colour),
            r(&d.depth),
            r(&d.motion),
            r(&d.exposure),
            r(&d.reactive),
            r(&d.composition),
            r(&d.output),
        ],
        camera: victory_gpu::streamline::plan::Camera {
            jitter: d.jitter,
            motion_scale: d.motion_scale,
            render: d.render,
            output,
            near: d.camera_near,
            far: d.camera_far,
            fov_y: d.camera_fov_angle_vertical,
            reset: d.reset != 0,
            flags: CONTEXT_FLAGS.load(Ordering::Relaxed),
        },
        pre_exposure: d.pre_exposure,
        frame_ms: d.frame_time_delta,
    }
}

extern "system" fn dispatch(context: *mut *mut c_void, desc: *const Header) -> u32 {
    // SAFETY: the title passes a dispatch description, whose header says
    // what follows it.
    if let Some(header) = unsafe { desc.as_ref() } {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        let first = SEEN.fetch_add(1, Ordering::Relaxed) < 4;
        if header.kind == UPSCALE {
            // SAFETY: an upscale description, by its type.
            let d = unsafe { &*desc.cast::<Upscale>() };
            if first {
                tracing::info!(
                    list = ?d.list,
                    colour = ?d.colour.resource,
                    colour_size = ?(d.colour.description[2], d.colour.description[3]),
                    output = ?d.output.resource,
                    output_size = ?(d.output.description[2], d.output.description[3]),
                    render = ?d.render,
                    upscale = ?d.upscale,
                    flags = format_args!("{:#x}", CONTEXT_FLAGS.load(Ordering::Relaxed)),
                    near = d.camera_near,
                    far = d.camera_far,
                    fov = d.camera_fov_angle_vertical,
                    "upscale dispatch"
                );
            }
            #[cfg(windows)]
            if victory_gpu::streamline::serving() {
                use victory_gpu::streamline::{Taken, upscale};
                match upscale(&streamline_upscale(d, context)) {
                    Taken::Dlss => return 0,
                    Taken::Noted => {}
                    Taken::No(why) => {
                        victory_gpu::streamline::forwarded();
                        refused(why);
                    }
                }
            }
            #[cfg(windows)]
            if victory_gpu::list::upscale_stretch(
                d.list,
                d.colour.resource,
                d.output.resource,
                d.render,
            ) {
                return 0;
            }
            if first {
                tracing::warn!("upscale dispatch not stretched: left to the title's upscaler");
            }
        } else if first {
            tracing::info!(
                kind = format_args!("{:#x}", header.kind),
                "another FidelityFX dispatch"
            );
        }
    }
    match REAL.load(Ordering::Relaxed) {
        // Neither stretched nor passed on: the output was not written, and
        // the title is told so instead of presenting it as it is.
        0 => {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| {
                tracing::error!(
                    "a FidelityFX dispatch was not answered: no stretch was recorded and the title's own ffxDispatch was not found"
                );
            });
            ERROR
        }
        // SAFETY: the title's own `ffxDispatch`, with its own arguments.
        real => unsafe { std::mem::transmute::<usize, Dispatch>(real)(context, desc) },
    }
}

/// What the title's import of `ffxDispatch` is bound to. The DLL is not an
/// HLE module: the title's own must load, for its other entry points and
/// for the dispatches passed on.
pub fn dispatch_address() -> usize {
    dispatch as *const () as usize
}

/// What the title's import of `ffxCreateContext` is bound to with
/// [`takes_contexts`].
pub fn create_address() -> usize {
    create_context as *const () as usize
}

/// What the title's import of `ffxDestroyContext` is bound to with
/// [`takes_contexts`].
pub fn destroy_address() -> usize {
    destroy_context as *const () as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;

    /// The upscale description as the public API lays it out: what the
    /// stretch reads sits where the title wrote it.
    #[test]
    fn the_upscale_description_is_laid_out_as_the_public_api() {
        assert_eq!(size_of::<Header>(), 16);
        assert_eq!(offset_of!(Upscale, list), 0x10);
        assert_eq!(offset_of!(Upscale, colour), 0x18);
        assert_eq!(offset_of!(Upscale, depth), 0x48);
        assert_eq!(offset_of!(Upscale, motion), 0x78);
        assert_eq!(offset_of!(Upscale, output), 0x138);
        assert_eq!(offset_of!(Upscale, jitter), 0x168);
        assert_eq!(offset_of!(Upscale, motion_scale), 0x170);
        assert_eq!(offset_of!(Upscale, render), 0x178);
        assert_eq!(offset_of!(Upscale, upscale), 0x180);
        assert_eq!(offset_of!(Upscale, enable_sharpening), 0x188);
        assert_eq!(offset_of!(Upscale, frame_time_delta), 0x190);
        assert_eq!(offset_of!(Upscale, reset), 0x198);
        assert_eq!(offset_of!(Upscale, camera_near), 0x19c);
        assert_eq!(offset_of!(Upscale, flags), 0x1ac);
        assert_eq!(offset_of!(Resource, description), 8);
        assert_eq!(offset_of!(Resource, state), 40);
        assert_eq!(offset_of!(CreateUpscale, flags), 0x10);
        assert_eq!(offset_of!(CreateUpscale, max_output), 0x1c);
    }

    /// A dispatch that is not an upscale, with no DLL of the title's to
    /// pass it to, is an error and not a silent success.
    #[test]
    fn a_dispatch_nothing_answers_is_an_error() {
        let before = REAL.swap(0, Ordering::Relaxed);
        let other = Header {
            kind: 0x0002_0001,
            next: std::ptr::null(),
        };
        assert_eq!(dispatch(std::ptr::null_mut(), &other), ERROR);
        assert_eq!(dispatch(std::ptr::null_mut(), std::ptr::null()), ERROR);
        REAL.store(before, Ordering::Relaxed);
    }

    /// The upscaler description is found anywhere in a chain, and not past
    /// its end.
    #[test]
    fn a_description_is_found_in_its_chain() {
        let last = Header { kind: CREATE_UPSCALE, next: std::ptr::null() };
        let first = Header { kind: 0x0002_0000, next: &last };
        assert_eq!(find(&first, CREATE_UPSCALE), Some(std::ptr::from_ref(&last)));
        assert_eq!(find(&first, UPSCALE), None);
        assert_eq!(find(std::ptr::null(), UPSCALE), None);
    }

    /// Without the switches nothing but the dispatch is taken.
    #[test]
    fn contexts_are_the_titles_without_the_switches() {
        assert!(!takes_contexts());
    }
}
