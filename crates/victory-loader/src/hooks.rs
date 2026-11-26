//! Opt-in compatibility hooks for known title builds.
//!
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// BLAKE3 of the Xbox Series 1.0.2.1 executable (`game_scarlett_master.exe`),
/// matching `victory-game`'s `KNOWN_BUILDS`.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Environment variable that turns the watchdog hook on.
pub(crate) const NO_WATCHDOG_ENV: &str = "VICTORY_NO_WATCHDOG";

/// Environment variable that pins the title's internal 3D render scale
/// (`0.2..=1.0` of the output resolution). Off when unset or empty.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";

/// Bounds enforced by the title's own temporal upscaler (`+0x7e9440`).
const RENDER_SCALE_MIN: f32 = 0.2;
const RENDER_SCALE_MAX: f32 = 1.0;

/// Returns `true` only when `VICTORY_NO_WATCHDOG` is set to a non-empty value
/// other than `"0"` (matching the workspace convention where `=0` or empty
/// disables switches).
pub(crate) fn no_watchdog_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| match v.to_str() {
        Some(s) => {
            let trimmed = s.trim();
            !trimmed.is_empty() && trimmed != "0"
        }
        None => !v.is_empty(),
    })
}

/// Parsed state of [`RENDER_SCALE_ENV`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RenderScaleEnv {
    Unset,
    Valid(f32),
    Invalid(String),
}

/// Parses [`RENDER_SCALE_ENV`]: unset or empty disables the hook; otherwise
/// requires a finite float in `0.2..=1.0`.
pub(crate) fn parse_render_scale(value: Option<&std::ffi::OsStr>) -> RenderScaleEnv {
    let Some(raw) = value else {
        return RenderScaleEnv::Unset;
    };
    let Some(text) = raw.to_str() else {
        return RenderScaleEnv::Invalid(raw.to_string_lossy().into_owned());
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return RenderScaleEnv::Unset;
    }
    match trimmed.parse::<f32>() {
        Ok(v) if (RENDER_SCALE_MIN..=RENDER_SCALE_MAX).contains(&v) => RenderScaleEnv::Valid(v),
        _ => RenderScaleEnv::Invalid(trimmed.to_owned()),
    }
}

/// One code patch: `rva` must hold exactly `expect` before `new` is written.
struct Patch<'a> {
    what: &'static str,
    rva: usize,
    expect: &'a [u8],
    new: &'a [u8],
}

/// The title's watchdog thread ends the process on purpose when its main
/// thread has not advanced for about 30 one-second ticks. Two places do it:
/// the handler it calls (`mov dword ptr [0], imm32`) and, when the handler
/// returns or is unset, a fallback right after the call (`mov dword ptr [0],
/// 0; int3`). Jumping over the whole block returns the loop to its normal
/// path; the first patch makes the handler harmless if something else calls it.
const WATCHDOG: &[Patch<'static>] = &[
    Patch {
        what: "watchdog: skip the call and the fallback fault",
        rva: 0x2215c27,
        // mov rax, [rip + disp32] (the handler pointer)
        expect: &[0x48, 0x8B, 0x05, 0x1A, 0x07, 0xFA, 0x04],
        // jmp +0x18 (to the loop's normal continuation), then NOPs
        new: &[0xEB, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90],
    },
    Patch {
        what: "watchdog: handler's deliberate fault",
        rva: 0x23cf683,
        expect: &[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D],
        // an eleven-byte NOP
        new: &[0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0],
    },
    // REVERTED 2026-11-24: a third patch here made the thread whose start
    // routine is `0x2215ea0` return at its first instruction (`ret` over the
    // prologue's `push rsi; sub rsp, 0x20`). It applied (`applied=3`) and it
    // did stop the kills - no exception, no exit, for a full 25-minute run -
    // but the run never rendered: the log stopped at vkd3d's pipeline-cache
    // setup, 0 shaders translated, 0 frames, `exit=124` (the timeout). So that
    // thread also does work the title needs before it draws anything. Do NOT
    // re-apply this as written; patch the kill path inside the thread, or find
    // the heartbeat the thread waits for, instead of stopping the thread.
];

/// RVA of `mov dword ptr [rcx+0x90], 0x3f2aaaab` inside the own temporal
/// upscaler's bounds setup (`+0x28f1e70`). The 4-byte float immediate (2/3)
/// starts at `+0x28f1e7e`.
const OWN_UPSCALER_MIN_INSN_RVA: usize = 0x28f1e78;
/// Opcode/displacement prefix (`mov dword ptr [rcx+0x90], imm32`) checked
/// alongside the immediate so an unrelated float cannot match.
const OWN_UPSCALER_MIN_PREFIX: [u8; 6] = [0xC7, 0x81, 0x90, 0x00, 0x00, 0x00];
/// Default minimum scale immediate (`2.0f32 / 3.0f32`, `0x3f2aaaab`) at
/// `+0x28f1e7e`.
const OWN_UPSCALER_MIN_DEFAULT: [u8; 4] = [0xAB, 0xAA, 0x2A, 0x3F];

/// RVA of `vmaxss xmm0, xmm0, dword ptr [rsi+0x90]` inside `+0x28f1e70`,
/// right before `vmovss [rsi+0x94], xmm0` stores `max_scale`.
const OWN_UPSCALER_MAX_RVA: usize = 0x28f1e87;
/// `vmaxss xmm0, xmm0, dword ptr [rsi+0x90]` (takes max of profile default and
/// `min_scale`).
const OWN_UPSCALER_MAX_EXPECT: [u8; 8] = [0xC5, 0xFA, 0x5F, 0x86, 0x90, 0x00, 0x00, 0x00];
/// `vmovss xmm0, dword ptr [rsi+0x90]` (pins `max_scale = min_scale` on both
/// Series X and Series S so internal 3D targets and DRS stay at `scale`).
const OWN_UPSCALER_MAX_NEW: [u8; 8] = [0xC5, 0xFA, 0x10, 0x86, 0x90, 0x00, 0x00, 0x00];

/// Applies the watchdog patches whose bytes match. Returns how many applied.
///
/// # Safety
/// `base` is the mapped image whose original BLAKE3 is `hash`, and no title
/// code is running yet.
pub(crate) unsafe fn disarm_watchdog(base: usize, hash: &blake3::Hash) -> usize {
    if hash.to_hex().as_str() != BUILD_1_0_2_1 {
        return 0;
    }
    WATCHDOG
        .iter()
        // SAFETY: forwarded from this function's contract.
        .filter(|p| unsafe { apply(base, p) })
        .count()
}

/// Applies `VICTORY_RENDER_SCALE` from the process environment to the title's
/// own temporal upscaler bounds (`min` at `+0x28f1e7e` inside `+0x28f1e78`,
/// `max = min` via `vmaxss -> vmovss` at `+0x28f1e87`).
///
/// # Safety
/// `base` is the mapped main image of `image_size` bytes whose original BLAKE3
/// is `hash`, and no title code is running yet.
pub(crate) unsafe fn apply_render_scale(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe {
        apply_render_scale_value(
            base,
            image_size,
            hash,
            std::env::var_os(RENDER_SCALE_ENV).as_deref(),
        )
    }
}

/// Applies a parsed `VICTORY_RENDER_SCALE` value all-or-nothing after verifying
/// build hash, image bounds, and exact instruction bytes; logs one line when
/// configured.
///
/// # Safety
/// See [`apply_render_scale`].
unsafe fn apply_render_scale_value(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
    value: Option<&std::ffi::OsStr>,
) -> usize {
    let scale = match parse_render_scale(value) {
        RenderScaleEnv::Unset => return 0,
        RenderScaleEnv::Invalid(value) => {
            tracing::warn!(
                value,
                "{RENDER_SCALE_ENV} ignored: expected a number in {RENDER_SCALE_MIN}..={RENDER_SCALE_MAX}"
            );
            return 0;
        }
        RenderScaleEnv::Valid(scale) => scale,
    };
    if hash.to_hex().as_str() != BUILD_1_0_2_1 {
        tracing::warn!(
            scale,
            "{RENDER_SCALE_ENV} skipped: unknown title build; nothing patched"
        );
        return 0;
    }
    let (min_expect, min_new) = render_scale_min_bytes(scale);
    let patches = [
        Patch {
            what: "render scale: own upscaler minimum (+0x28f1e7e)",
            rva: OWN_UPSCALER_MIN_INSN_RVA,
            expect: &min_expect,
            new: &min_new,
        },
        Patch {
            what: "render scale: own upscaler maximum = minimum (+0x28f1e87)",
            rva: OWN_UPSCALER_MAX_RVA,
            expect: &OWN_UPSCALER_MAX_EXPECT,
            new: &OWN_UPSCALER_MAX_NEW,
        },
    ];
    // SAFETY: forwarded from this function's contract.
    match unsafe { apply_all_checked(base, image_size, &patches) } {
        Ok(applied) => {
            tracing::info!(
                scale,
                applied,
                patched = "own upscaler min (+0x28f1e7e), max=min (+0x28f1e87 vmaxss->vmovss)",
                "title render scale ({RENDER_SCALE_ENV})"
            );
            applied
        }
        Err(what) => {
            tracing::warn!(
                scale,
                what,
                "{RENDER_SCALE_ENV} skipped: expected bytes not found or out of bounds; nothing patched"
            );
            0
        }
    }
}

/// Builds `(expect, new)` 10-byte slices for the `mov dword ptr [rcx+0x90], imm32`
/// instruction at `+0x28f1e78` (whose 4-byte float immediate is at `+0x28f1e7e`).
fn render_scale_min_bytes(scale: f32) -> ([u8; 10], [u8; 10]) {
    let mut expect = [0u8; 10];
    expect[..6].copy_from_slice(&OWN_UPSCALER_MIN_PREFIX);
    expect[6..].copy_from_slice(&OWN_UPSCALER_MIN_DEFAULT);
    let mut new = expect;
    new[6..].copy_from_slice(&scale.to_le_bytes());
    (expect, new)
}

/// Verifies every patch's bounds and expected bytes before writing any of them.
/// Returns `Ok(patches.len())` when all patches apply, or `Err(what)` on the
/// first mismatch/failure (restoring any earlier patch if `VirtualProtect` fails).
///
/// # Safety
/// `base` points to `image_size` mapped bytes and no title code is running yet.
unsafe fn apply_all_checked(
    base: usize,
    image_size: usize,
    patches: &[Patch<'_>],
) -> Result<usize, &'static str> {
    for p in patches {
        if p.expect.is_empty() || p.new.len() != p.expect.len() {
            return Err(p.what);
        }
        let Some(end) = p.rva.checked_add(p.expect.len()) else {
            return Err(p.what);
        };
        if end > image_size {
            return Err(p.what);
        }
        let at = (base + p.rva) as *const u8;
        // SAFETY: `[base + rva, base + end)` is inside the mapped image.
        let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
        if now != p.expect {
            return Err(p.what);
        }
    }
    for (i, p) in patches.iter().enumerate() {
        // SAFETY: verified in-bounds above; caller guarantees image is idle.
        if !unsafe { write_patch(base, p.rva, p.new) } {
            for prev in &patches[..i] {
                // SAFETY: rolling back a patch we just wrote on the idle image.
                let _ = unsafe { write_patch(base, prev.rva, prev.expect) };
            }
            return Err(p.what);
        }
    }
    Ok(patches.len())
}

/// # Safety
/// `base + rva..base + rva + bytes.len()` lies inside the mapped image and no
/// title code is running yet.
unsafe fn write_patch(base: usize, rva: usize, bytes: &[u8]) -> bool {
    let at = (base + rva) as *mut u8;
    let mut old = 0;
    // SAFETY: changing the protection of those bytes only, restored below.
    if unsafe { VirtualProtect(at as _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        return false;
    }
    // SAFETY: writable now; caller verified bounds and ownership.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at, bytes.len());
        VirtualProtect(at as _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
    }
    true
}

/// # Safety
/// See `disarm_watchdog`.
unsafe fn apply(base: usize, p: &Patch<'_>) -> bool {
    let at = (base + p.rva) as *mut u8;
    // SAFETY: the offset is inside the mapped .text of this exact build.
    let now = unsafe { std::slice::from_raw_parts(at, p.expect.len()) };
    if now != p.expect || p.new.len() != p.expect.len() {
        tracing::warn!(what = p.what, "hook skipped: the bytes are not the expected ones");
        return false;
    }
    // SAFETY: checked above; forwarded from caller's contract.
    if !unsafe { write_patch(base, p.rva, p.new) } {
        return false;
    }
    tracing::info!(what = p.what, "hook applied");
    true
}

#[cfg(test)]
mod tests {
    use super::{
        OWN_UPSCALER_MAX_EXPECT, OWN_UPSCALER_MAX_NEW, OWN_UPSCALER_MAX_RVA,
        OWN_UPSCALER_MIN_INSN_RVA, Patch, RenderScaleEnv, apply, apply_all_checked,
        apply_render_scale_value, disarm_watchdog, parse_render_scale, render_scale_min_bytes,
    };

    const PATCH: Patch<'static> = Patch {
        what: "test: local buffer",
        rva: 8,
        expect: &[0x48, 0x8B, 0x05, 0x1A],
        new: &[0xEB, 0x02, 0x90, 0x90],
    };

    #[test]
    fn mismatched_signature_is_a_no_op() {
        let mut buf = [0xCCu8; 32];
        buf[8..12].copy_from_slice(&[0x48, 0x8B, 0x05, 0x1B]);
        let before = buf;
        // SAFETY: `rva + len` is inside `buf`, which outlives the call.
        assert!(!unsafe { apply(buf.as_mut_ptr() as usize, &PATCH) });
        assert_eq!(buf, before);
    }

    #[test]
    fn matching_signature_patches_only_its_bytes() {
        let mut buf = [0xCCu8; 32];
        buf[8..12].copy_from_slice(PATCH.expect);
        // SAFETY: `rva + len` is inside `buf`, which outlives the call.
        assert!(unsafe { apply(buf.as_mut_ptr() as usize, &PATCH) });
        assert_eq!(&buf[8..12], PATCH.new);
        assert!(buf[..8].iter().chain(&buf[12..]).all(|&b| b == 0xCC));
        // A second pass sees the new bytes and leaves them alone.
        // SAFETY: as above.
        assert!(!unsafe { apply(buf.as_mut_ptr() as usize, &PATCH) });
        assert_eq!(&buf[8..12], PATCH.new);
    }

    #[test]
    fn other_build_hash_applies_nothing() {
        use std::ffi::OsStr;
        let buf = [0u8; 16];
        let hash = blake3::hash(b"not the title");
        // SAFETY: a foreign hash returns before any byte is read.
        assert_eq!(unsafe { disarm_watchdog(buf.as_ptr() as usize, &hash) }, 0);
        // SAFETY: a foreign hash returns before any byte is read, even with a valid scale.
        assert_eq!(
            unsafe {
                apply_render_scale_value(
                    buf.as_ptr() as usize,
                    buf.len(),
                    &hash,
                    Some(OsStr::new("0.5")),
                )
            },
            0
        );
    }

    #[test]
    fn no_watchdog_env_requires_non_empty_non_zero() {
        use std::ffi::OsStr;
        assert!(!super::no_watchdog_enabled(None));
        assert!(!super::no_watchdog_enabled(Some(OsStr::new(""))));
        assert!(!super::no_watchdog_enabled(Some(OsStr::new("   "))));
        assert!(!super::no_watchdog_enabled(Some(OsStr::new("0"))));
        assert!(!super::no_watchdog_enabled(Some(OsStr::new(" 0 "))));
        assert!(super::no_watchdog_enabled(Some(OsStr::new("1"))));
        assert!(super::no_watchdog_enabled(Some(OsStr::new(" 1 "))));
        assert!(super::no_watchdog_enabled(Some(OsStr::new("true"))));
        assert!(super::no_watchdog_enabled(Some(OsStr::new("yes"))));
    }

    #[test]
    fn parse_render_scale_checks_bounds() {
        use std::ffi::OsStr;
        assert_eq!(parse_render_scale(None), RenderScaleEnv::Unset);
        assert_eq!(parse_render_scale(Some(OsStr::new(""))), RenderScaleEnv::Unset);
        assert_eq!(parse_render_scale(Some(OsStr::new("   "))), RenderScaleEnv::Unset);
        assert_eq!(parse_render_scale(Some(OsStr::new("0.2"))), RenderScaleEnv::Valid(0.2));
        assert_eq!(parse_render_scale(Some(OsStr::new("0.5"))), RenderScaleEnv::Valid(0.5));
        assert_eq!(parse_render_scale(Some(OsStr::new(" 1 "))), RenderScaleEnv::Valid(1.0));
        assert_eq!(parse_render_scale(Some(OsStr::new("0"))), RenderScaleEnv::Invalid("0".into()));
        assert_eq!(parse_render_scale(Some(OsStr::new("0.1"))), RenderScaleEnv::Invalid("0.1".into()));
        assert_eq!(parse_render_scale(Some(OsStr::new("1.5"))), RenderScaleEnv::Invalid("1.5".into()));
        assert_eq!(parse_render_scale(Some(OsStr::new("NaN"))), RenderScaleEnv::Invalid("NaN".into()));
        assert_eq!(parse_render_scale(Some(OsStr::new("inf"))), RenderScaleEnv::Invalid("inf".into()));
        assert_eq!(parse_render_scale(Some(OsStr::new("half"))), RenderScaleEnv::Invalid("half".into()));
    }

    #[test]
    fn render_scale_patches_are_all_or_nothing() {
        let (min_expect, min_new) = render_scale_min_bytes(0.5);
        assert_eq!(&min_new[6..], &0.5f32.to_le_bytes());
        let gap = OWN_UPSCALER_MAX_RVA - OWN_UPSCALER_MIN_INSN_RVA;
        assert_eq!(gap, 15);
        let patches = [
            Patch {
                what: "min",
                rva: 4,
                expect: &min_expect,
                new: &min_new,
            },
            Patch {
                what: "max",
                rva: 4 + gap,
                expect: &OWN_UPSCALER_MAX_EXPECT,
                new: &OWN_UPSCALER_MAX_NEW,
            },
        ];

        // Mismatch in max leaves min untouched (no half-patched state).
        let mut buf = [0xCCu8; 32];
        buf[4..14].copy_from_slice(&min_expect);
        buf[19..27].copy_from_slice(&OWN_UPSCALER_MAX_EXPECT);
        buf[21] ^= 0xFF;
        let before = buf;
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) },
            Err("max")
        );
        assert_eq!(buf, before);

        // Image too small is refused before reading out of bounds.
        buf[21] ^= 0xFF;
        let before = buf;
        // SAFETY: `20 <= buf.len()`.
        assert_eq!(
            unsafe { apply_all_checked(buf.as_mut_ptr() as usize, 20, &patches) },
            Err("max")
        );
        assert_eq!(buf, before);

        // Matching signatures patch both min (+6..+10) and max, leaving the
        // 5-byte call gap (14..19) and surrounding bytes untouched.
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) },
            Ok(2)
        );
        assert_eq!(&buf[4..10], &min_expect[..6]);
        assert_eq!(&buf[10..14], &0.5f32.to_le_bytes());
        assert_eq!(&buf[14..19], &[0xCC; 5]);
        assert_eq!(&buf[19..27], &OWN_UPSCALER_MAX_NEW);
        assert_eq!(&buf[..4], &[0xCC; 4]);
        assert_eq!(&buf[27..], &[0xCC; 5]);

        // Second pass sees patched bytes and refuses to reapply.
        // SAFETY: as above.
        assert!(unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) }.is_err());
    }
}
