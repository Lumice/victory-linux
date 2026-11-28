//! Opt-in compatibility hooks for known title builds.
//!
//! Only per-build offsets and short byte signatures live here (asset policy:
//! nothing of the title itself). Every hook checks the build's hash and the
//! exact bytes it replaces, and does nothing otherwise.

use std::ffi::c_void;
use std::sync::Once;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// BLAKE3 of the Xbox Series 1.0.2.1 executable (`game_scarlett_master.exe`),
/// matching `victory-game`'s `KNOWN_BUILDS`.
const BUILD_1_0_2_1: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Environment variable that turns the watchdog hook on.
pub(crate) const NO_WATCHDOG_ENV: &str = "VICTORY_NO_WATCHDOG";

/// Environment variable that pins the title's internal 3D render scale
/// (`0.2..=1.0` of the output resolution). Off when unset or empty.
pub(crate) const RENDER_SCALE_ENV: &str = "VICTORY_RENDER_SCALE";

/// Environment variable that patches the missing SwissTable empty-slot (`0x80`)
/// termination check in `+0x50eb750` (off when unset, empty, or `"0"`).
pub(crate) const FIX_ENTITY_LOOKUP_ENV: &str = "VICTORY_FIX_ENTITY_LOOKUP";

/// Bounds enforced by the title's own temporal upscaler (`+0x7e9440`).
const RENDER_SCALE_MIN: f32 = 0.2;
const RENDER_SCALE_MAX: f32 = 1.0;

/// Poll interval for logging changes to [`ENTITY_LOOKUP_MISSES`].
const ENTITY_LOOKUP_LOG_INTERVAL: Duration = Duration::from_secs(5);

/// Total empty-slot misses intercepted by the `+0x50eb750` trampoline.
static ENTITY_LOOKUP_MISSES: AtomicU64 = AtomicU64::new(0);

/// Returns `true` only when a boolean env switch is set to a non-empty value
/// other than `"0"` (matching the workspace convention where `=0` or empty
/// disables switches).
fn env_flag_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    crate::pool_table::env_flag_enabled(value)
}

/// Returns `true` only when `VICTORY_NO_WATCHDOG` is set to a non-empty value
/// other than `"0"` (matching the workspace convention where `=0` or empty
/// disables switches).
pub(crate) fn no_watchdog_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    env_flag_enabled(value)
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

/// One read-only byte signature checked before applying a hook.
struct Signature<'a> {
    what: &'static str,
    rva: usize,
    expect: &'a [u8],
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

/// RVA of the SwissTable probe loop head inside `+0x50eb750` (probing the table
/// at `0x14876fc50`, 144-byte groups = 16 ctrl bytes + 16 `(u32 key, u32 val)`
/// slots). Checked read-only so the trampoline's register assumptions (`rax` =
/// zero-extended masked group index, `rdx` = table base, `rbx`/`r11`/`xmm1`
/// dead on group advance) are verified before patching.
///
/// ```text
/// +0x50eb80f: and eax, r10d                       ; 44 21 d0
/// +0x50eb812: lea rbx, [rax+rax*8]                ; 48 8d 1c c0
/// +0x50eb816: shl rbx, 4                          ; 48 c1 e3 04
/// +0x50eb81a: vpcmpeqb xmm1, xmm0, [rdx+rbx*1]    ; c5 f9 74 0c 1a
/// +0x50eb81f: vpmovmskb r11d, xmm1                ; c5 79 d7 d9
/// +0x50eb823: test r11d, r11d                     ; 45 85 db
/// +0x50eb826: je +0x50eb9d1                       ; 0f 84 a5 01 00 00
/// ```
const ENTITY_LOOKUP_LOOP_HEAD_RVA: usize = 0x50eb80f;
const ENTITY_LOOKUP_LOOP_HEAD_EXPECT: [u8; 29] = [
    0x44, 0x21, 0xD0, 0x48, 0x8D, 0x1C, 0xC0, 0x48, 0xC1, 0xE3, 0x04, 0xC5, 0xF9, 0x74, 0x0C, 0x1A,
    0xC5, 0x79, 0xD7, 0xD9, 0x45, 0x85, 0xDB, 0x0F, 0x84, 0xA5, 0x01, 0x00, 0x00,
];

/// RVA of the existing void early-return epilogue inside `+0x50eb750` (already
/// used at `+0x50eb889`). Restores `rsp` and all callee-saved registers.
///
/// ```text
/// +0x50eb910: add rsp, 0x28                       ; 48 83 c4 28
/// +0x50eb914: pop rbx; pop rbp; pop rdi; pop rsi  ; 5b 5d 5f 5e
/// +0x50eb918: pop r12; pop r13; pop r14; pop r15  ; 41 5c 41 5d 41 5e 41 5f
/// +0x50eb920: ret                                 ; c3
/// ```
const ENTITY_LOOKUP_EARLY_RETURN_RVA: usize = 0x50eb910;
const ENTITY_LOOKUP_EARLY_RETURN_EXPECT: [u8; 17] = [
    0x48, 0x83, 0xC4, 0x28, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5D, 0x41, 0x5E, 0x41, 0x5F,
    0xC3,
];

/// RVA of the inner key-compare loop tail immediately preceding `+0x50eb9d1`.
///
/// ```text
/// +0x50eb9c6: blsr r14d, r14d                     ; c4 c2 08 f3 ce
/// +0x50eb9cb: jne +0x50eb833                      ; 0f 85 62 fe ff ff
/// ```
const ENTITY_LOOKUP_INNER_TAIL_RVA: usize = 0x50eb9c6;
const ENTITY_LOOKUP_INNER_TAIL_EXPECT: [u8; 11] = [
    0xC4, 0xC2, 0x08, 0xF3, 0xCE, 0x0F, 0x85, 0x62, 0xFE, 0xFF, 0xFF,
];

/// RVA of the unterminated group-advance step inside `+0x50eb750`.
///
/// ```text
/// +0x50eb9d1: inc eax                             ; ff c0
/// +0x50eb9d3: jmp +0x50eb80f                      ; e9 37 fe ff ff
/// ```
const ENTITY_LOOKUP_PATCH_RVA: usize = 0x50eb9d1;
const ENTITY_LOOKUP_PATCH_EXPECT: [u8; 7] = [0xFF, 0xC0, 0xE9, 0x37, 0xFE, 0xFF, 0xFF];

/// Size in bytes of the emitted `+0x50eb750` empty-slot check trampoline.
const ENTITY_LOOKUP_TRAMPOLINE_LEN: usize = 53;

/// All read-only anchors and the patched miss step verified before installing
/// the `+0x50eb750` trampoline.
const ENTITY_LOOKUP_SIGNATURES: &[Signature<'static>] = &[
    Signature {
        what: "entity lookup: probe loop head (+0x50eb80f)",
        rva: ENTITY_LOOKUP_LOOP_HEAD_RVA,
        expect: &ENTITY_LOOKUP_LOOP_HEAD_EXPECT,
    },
    Signature {
        what: "entity lookup: early return epilogue (+0x50eb910)",
        rva: ENTITY_LOOKUP_EARLY_RETURN_RVA,
        expect: &ENTITY_LOOKUP_EARLY_RETURN_EXPECT,
    },
    Signature {
        what: "entity lookup: inner loop tail (+0x50eb9c6)",
        rva: ENTITY_LOOKUP_INNER_TAIL_RVA,
        expect: &ENTITY_LOOKUP_INNER_TAIL_EXPECT,
    },
    Signature {
        what: "entity lookup: miss step (+0x50eb9d1)",
        rva: ENTITY_LOOKUP_PATCH_RVA,
        expect: &ENTITY_LOOKUP_PATCH_EXPECT,
    },
];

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

/// Applies `VICTORY_FIX_ENTITY_LOOKUP` from the process environment to add the
/// missing SwissTable `0x80` empty-slot termination check to `+0x50eb750`.
///
/// # Safety
/// `base` is the mapped main image of `image_size` bytes whose original BLAKE3
/// is `hash`, and no title code is running yet.
pub(crate) unsafe fn apply_entity_lookup_fix(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe {
        apply_entity_lookup_fix_value(
            base,
            image_size,
            hash,
            std::env::var_os(FIX_ENTITY_LOOKUP_ENV).as_deref(),
        )
    }
}

/// Applies the `+0x50eb750` entity-lookup empty-slot trampoline all-or-nothing
/// after verifying the build hash, image bounds, and every expected byte.
///
/// # Safety
/// See [`apply_entity_lookup_fix`].
unsafe fn apply_entity_lookup_fix_value(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
    value: Option<&std::ffi::OsStr>,
) -> usize {
    if !env_flag_enabled(value) {
        return 0;
    }
    if hash.to_hex().as_str() != BUILD_1_0_2_1 {
        tracing::warn!(
            "{FIX_ENTITY_LOOKUP_ENV} skipped: unknown title build; nothing patched"
        );
        return 0;
    }
    // SAFETY: forwarded from this function's contract.
    if let Err(what) = unsafe { verify_signatures(base, image_size, ENTITY_LOOKUP_SIGNATURES) } {
        tracing::warn!(
            what,
            "{FIX_ENTITY_LOOKUP_ENV} skipped: expected bytes not found or out of bounds; nothing patched"
        );
        return 0;
    }

    let (Some(patch_va), Some(loop_head_va), Some(early_return_va)) = (
        base.checked_add(ENTITY_LOOKUP_PATCH_RVA),
        base.checked_add(ENTITY_LOOKUP_LOOP_HEAD_RVA),
        base.checked_add(ENTITY_LOOKUP_EARLY_RETURN_RVA),
    ) else {
        tracing::warn!(
            "{FIX_ENTITY_LOOKUP_ENV} skipped: target address overflow; nothing patched"
        );
        return 0;
    };

    let counter_addr = (&raw const ENTITY_LOOKUP_MISSES) as usize as u64;
    let Some(page) = alloc_near_page(base, image_size, |tramp_va| {
        encode_entity_lookup_jump(patch_va, tramp_va).is_some()
            && encode_entity_lookup_trampoline(tramp_va, loop_head_va, early_return_va, counter_addr)
                .is_some()
    }) else {
        tracing::warn!(
            "{FIX_ENTITY_LOOKUP_ENV} skipped: could not allocate executable trampoline within rel32 reach; nothing patched"
        );
        return 0;
    };

    let tramp_va = page as usize;
    let (Some(patch_new), Some(tramp_bytes)) = (
        encode_entity_lookup_jump(patch_va, tramp_va),
        encode_entity_lookup_trampoline(tramp_va, loop_head_va, early_return_va, counter_addr),
    ) else {
        // SAFETY: `page` was just allocated by `alloc_near_page` and never exposed.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
        tracing::warn!(
            "{FIX_ENTITY_LOOKUP_ENV} skipped: rel32 displacement out of range; nothing patched"
        );
        return 0;
    };

    // Fill unused trampoline page space with `int3`, copy the trampoline, seal
    // as RX, and flush the instruction cache before patching `+0x50eb9d1`.
    // SAFETY: `page` is our private 4096-byte `PAGE_READWRITE` allocation.
    unsafe {
        std::ptr::write_bytes(page, 0xCC, 4096);
        std::ptr::copy_nonoverlapping(tramp_bytes.as_ptr(), page, tramp_bytes.len());
    }
    let mut old = 0u32;
    // SAFETY: `page` is our private 4096-byte allocation.
    if unsafe { VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        // SAFETY: freeing our private allocation on error before patching.
        unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
        tracing::warn!(
            error = %std::io::Error::last_os_error(),
            "{FIX_ENTITY_LOOKUP_ENV} skipped: VirtualProtect(PAGE_EXECUTE_READ) for trampoline failed; nothing patched"
        );
        return 0;
    }
    // SAFETY: flushing our own process's instruction cache for our own RX page.
    unsafe { FlushInstructionCache(GetCurrentProcess(), page.cast(), 4096) };

    let patches = [Patch {
        what: "entity lookup: jump to empty-slot trampoline (+0x50eb9d1)",
        rva: ENTITY_LOOKUP_PATCH_RVA,
        expect: &ENTITY_LOOKUP_PATCH_EXPECT,
        new: &patch_new,
    }];
    // SAFETY: forwarded from this function's contract.
    match unsafe { apply_all_checked(base, image_size, &patches) } {
        Ok(applied) => {
            // The RX page is now intentionally leaked for the process lifetime:
            // title threads jump into it whenever `+0x50eb750` advances groups.
            start_entity_lookup_miss_logger();
            tracing::info!(
                applied,
                trampoline = format_args!("{tramp_va:#x}"),
                patched = "+0x50eb9d1 -> trampoline (0x80 empty check -> +0x50eb910, else inc eax; jmp +0x50eb80f)",
                "title entity lookup hook ({FIX_ENTITY_LOOKUP_ENV})"
            );
            applied
        }
        Err(what) => {
            // SAFETY: patch did not apply, so no title code can reach `page`.
            unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
            tracing::warn!(
                what,
                "{FIX_ENTITY_LOOKUP_ENV} skipped: expected bytes not found or out of bounds; nothing patched"
            );
            0
        }
    }
}

/// Applies `VICTORY_TITLE_POOL_PATCH` from the process environment to rewrite
/// the Series S `pool[2]` (GPU/RT) size u64 in the title's fixed pool table
/// (`.rdata +0x6186250`, Series S record, `+0x18` -> RVA `+0x6186268`) before
/// boot allocator init (`+0x1e1ced0` copying the record into `.bss
/// 0x1471bf9b0`, then the `+0x1e1cf60` loop `XMemVirtualAlloc`-ing each pool)
/// reads it. The Series X record (`+0x61862a0`) is verified but never
/// written, so the Series X path is unaffected.
///
/// # Safety
/// `base` is the mapped main image of `image_size` bytes whose original BLAKE3
/// is `hash`, and no title code is running yet.
pub(crate) unsafe fn apply_series_s_pool_patch(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe {
        apply_series_s_pool_patch_value(
            base,
            image_size,
            hash,
            std::env::var_os(crate::pool_table::TITLE_POOL_PATCH_ENV).as_deref(),
            std::env::var_os(crate::pool_table::SERIES_S_POOL2_MB_ENV).as_deref(),
        )
    }
}

/// Applies the Series S `pool[2]` override all-or-nothing after verifying the
/// build hash, image bounds, and the table's anchor bytes; `mb` defaults to
/// [`crate::pool_table::DEFAULT_POOL2_MB`] when unset or empty.
///
/// # Safety
/// See [`apply_series_s_pool_patch`].
unsafe fn apply_series_s_pool_patch_value(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
    flag: Option<&std::ffi::OsStr>,
    mb_value: Option<&std::ffi::OsStr>,
) -> usize {
    use crate::pool_table as pt;
    if !pt::env_flag_enabled(flag) {
        return 0;
    }
    let mb = match pt::parse_pool2_mb(mb_value) {
        Ok(mb) => mb,
        Err(raw) => {
            tracing::warn!(
                raw,
                "{} ignored: expected an integer MiB in 1..={}; nothing patched",
                pt::SERIES_S_POOL2_MB_ENV,
                pt::MAX_POOL2_MB
            );
            return 0;
        }
    };
    if hash.to_hex().as_str() != BUILD_1_0_2_1 {
        tracing::warn!(
            "{} skipped: unknown title build; nothing patched",
            pt::TITLE_POOL_PATCH_ENV
        );
        return 0;
    }
    let pool0_expect = pt::SERIES_S_POOL0_BYTES.to_le_bytes();
    let series_x_pool2_expect = pt::SERIES_X_POOL2_BYTES.to_le_bytes();
    let signatures = [
        Signature {
            what: "pool table: Series S pool[0] anchor (+0x6186258)",
            rva: pt::SERIES_S_POOL0_RVA,
            expect: &pool0_expect,
        },
        Signature {
            what: "pool table: Series X pool[2] anchor (+0x61862b8, never patched)",
            rva: pt::SERIES_X_POOL2_RVA,
            expect: &series_x_pool2_expect,
        },
    ];
    // SAFETY: forwarded from this function's contract.
    if let Err(what) = unsafe { verify_signatures(base, image_size, &signatures) } {
        tracing::warn!(
            what,
            "{} skipped: expected bytes not found or out of bounds; nothing patched",
            pt::TITLE_POOL_PATCH_ENV
        );
        return 0;
    }
    let (expect, new) = pt::pool2_patch_bytes(mb);
    let patches = [Patch {
        what: "pool table: Series S pool[2] GPU/RT size (+0x6186268)",
        rva: pt::SERIES_S_POOL2_RVA,
        expect: &expect,
        new: &new,
    }];
    // SAFETY: forwarded from this function's contract.
    match unsafe { apply_all_checked(base, image_size, &patches) } {
        Ok(applied) => {
            tracing::info!(
                applied,
                mb,
                old_bytes = pt::SERIES_S_POOL2_DEFAULT_BYTES,
                new_bytes = mb << 20,
                patched = "+0x6186268 (Series S record pool[2] GPU/RT); Series X record +0x61862b8 untouched",
                "title Series S pool table patch ({})",
                pt::TITLE_POOL_PATCH_ENV
            );
            applied
        }
        Err(what) => {
            tracing::warn!(
                what,
                "{} skipped: expected bytes not found or out of bounds; nothing patched",
                pt::TITLE_POOL_PATCH_ENV
            );
            0
        }
    }
}

/// Applies `VICTORY_SERIES_S_RT_PAGES` from the process environment: rewrites
/// the imm32 of the Series S `mov eax, 0x1290` in `rt_transient_heap_pages`
/// (`+0x1d488ac`, imm at `+0x1d488ad`) so the transient render-target heap
/// gets `n` 64 KiB pages instead of 4,752. The Series X `mov esi, 0x2c60`
/// right after it is verified but never written.
///
/// # Safety
/// `base` is the mapped main image of `image_size` bytes whose original BLAKE3
/// is `hash`, and no title code is running yet.
pub(crate) unsafe fn apply_series_s_rt_pages(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
) -> usize {
    // SAFETY: forwarded from this function's contract.
    unsafe {
        apply_series_s_rt_pages_value(
            base,
            image_size,
            hash,
            std::env::var_os(crate::pool_table::SERIES_S_RT_PAGES_ENV).as_deref(),
        )
    }
}

/// Applies the Series S RT transient heap page count all-or-nothing after
/// verifying the build hash and the instruction bytes around the imm32.
/// Inert when the value is unset or empty; an out-of-range value warns and
/// patches nothing.
///
/// # Safety
/// See [`apply_series_s_rt_pages`].
unsafe fn apply_series_s_rt_pages_value(
    base: usize,
    image_size: usize,
    hash: &blake3::Hash,
    value: Option<&std::ffi::OsStr>,
) -> usize {
    use crate::pool_table as pt;
    let pages = match pt::parse_rt_pages(value) {
        Ok(Some(pages)) => pages,
        Ok(None) => return 0,
        Err(raw) => {
            tracing::warn!(
                raw,
                "{} ignored: expected an integer page count in {}..={}; nothing patched",
                pt::SERIES_S_RT_PAGES_ENV,
                pt::MIN_RT_PAGES,
                pt::MAX_RT_PAGES
            );
            return 0;
        }
    };
    if hash.to_hex().as_str() != BUILD_1_0_2_1 {
        tracing::warn!(
            "{} skipped: unknown title build; nothing patched",
            pt::SERIES_S_RT_PAGES_ENV
        );
        return 0;
    }
    let signatures = [
        Signature {
            what: "rt heap pages: push/sub/call is_series_s/test/mov eax (+0x1d488a0)",
            rva: pt::RT_PAGES_FN_RVA,
            expect: &pt::RT_PAGES_SIG_BEFORE,
        },
        Signature {
            what: "rt heap pages: mov esi, 0x2c60/cmovne/mov/shl (+0x1d488b1, never patched)",
            rva: pt::RT_PAGES_SIG_AFTER_RVA,
            expect: &pt::RT_PAGES_SIG_AFTER,
        },
    ];
    // SAFETY: forwarded from this function's contract.
    if let Err(what) = unsafe { verify_signatures(base, image_size, &signatures) } {
        tracing::warn!(
            what,
            "{} skipped: expected bytes not found or out of bounds; nothing patched",
            pt::SERIES_S_RT_PAGES_ENV
        );
        return 0;
    }
    let (expect, new) = pt::rt_pages_patch_bytes(pages);
    let patches = [Patch {
        what: "rt heap pages: Series S mov eax imm32 (+0x1d488ad)",
        rva: pt::RT_PAGES_IMM_RVA,
        expect: &expect,
        new: &new,
    }];
    // SAFETY: forwarded from this function's contract.
    match unsafe { apply_all_checked(base, image_size, &patches) } {
        Ok(applied) => {
            tracing::info!(
                applied,
                old_pages = pt::SERIES_S_RT_PAGES_DEFAULT,
                new_pages = pages,
                old_mib = pt::SERIES_S_RT_PAGES_DEFAULT >> 4,
                new_mib = pages >> 4,
                series_x_pages = pt::SERIES_X_RT_PAGES,
                patched = "+0x1d488ad (Series S mov eax imm32); Series X mov esi +0x1d488b1 untouched",
                "title Series S RT transient heap patch ({})",
                pt::SERIES_S_RT_PAGES_ENV
            );
            applied
        }
        Err(what) => {
            tracing::warn!(
                what,
                "{} skipped: expected bytes not found or out of bounds; nothing patched",
                pt::SERIES_S_RT_PAGES_ENV
            );
            0
        }
    }
}

/// Computes a signed 32-bit RIP-relative displacement from `next_ip` to
/// `target`, returning `None` if it does not fit in `i32`.
fn checked_rel32(next_ip: usize, target: usize) -> Option<i32> {
    let delta = (target as i128).checked_sub(next_ip as i128)?;
    i32::try_from(delta).ok()
}

/// Encodes the 7-byte replacement at `+0x50eb9d1`: `jmp rel32` to `tramp_va`
/// followed by two 1-byte NOPs (covering `inc eax; jmp +0x50eb80f`).
fn encode_entity_lookup_jump(patch_va: usize, tramp_va: usize) -> Option<[u8; 7]> {
    let next_ip = patch_va.checked_add(5)?;
    let rel = checked_rel32(next_ip, tramp_va)?.to_le_bytes();
    Some([0xE9, rel[0], rel[1], rel[2], rel[3], 0x90, 0x90])
}

/// Encodes the 53-byte trampoline jumped to from `+0x50eb9d1`.
///
/// At `+0x50eb9d1`, on both incoming miss paths (`+0x50eb826` with `rbx` = byte
/// offset and fallthrough from `+0x50eb9cb` with `rbx` = group pointer):
/// - `rax` holds the zero-extended masked `group_idx` (`and eax, r10d` at
///   `+0x50eb80f`).
/// - `rdx` holds the SwissTable base pointer (`[0x14876fc50]`).
/// - `rbx`, `r11`, `xmm1`, and `EFLAGS` are dead on both outgoing paths
///   (`+0x50eb812/+0x50eb81a/+0x50eb81f` overwrite them on continue; `+0x50eb910`
///   pops `rbx` and returns `void` on empty).
/// - All live loop/post-loop registers (`rax`, `rcx`, `rdx`, `r8`, `r9`, `r10`,
///   `rsi`, `rdi`, `rbp`, `r12`, `r13`, `r15`, `rsp`, `xmm0`, `xmm6..xmm15`)
///   are preserved untouched until the chosen exit branch.
///
/// Layout (53 = `0x35` bytes):
/// ```text
/// +0x00: 48 8d 1c c0             lea       rbx, [rax + rax*8]
/// +0x04: 48 c1 e3 04             shl       rbx, 4
/// +0x08: c5 fa 6f 0c 1a          vmovdqu   xmm1, xmmword ptr [rdx + rbx]
/// +0x0d: c4 e2 71 08 c9          vpsignb   xmm1, xmm1, xmm1   ; MSB=1 iff byte == 0x80
/// +0x12: c5 79 d7 d9             vpmovmskb r11d, xmm1
/// +0x16: 45 85 db                test      r11d, r11d
/// +0x19: 75 07                   jne       +0x22 (.empty)
/// +0x1b: ff c0                   inc       eax
/// +0x1d: e9 <rel32>              jmp       loop_head_va
/// +0x22: 48 bb <imm64>           movabs    rbx, counter_addr
/// +0x2c: f0 48 ff 03             lock inc  qword ptr [rbx]
/// +0x30: e9 <rel32>              jmp       early_return_va
/// ```
fn encode_entity_lookup_trampoline(
    tramp_va: usize,
    loop_head_va: usize,
    early_return_va: usize,
    counter_addr: u64,
) -> Option<[u8; ENTITY_LOOKUP_TRAMPOLINE_LEN]> {
    let rel_loop = checked_rel32(tramp_va.checked_add(0x22)?, loop_head_va)?.to_le_bytes();
    let rel_ret = checked_rel32(tramp_va.checked_add(0x35)?, early_return_va)?.to_le_bytes();
    let counter = counter_addr.to_le_bytes();

    let mut code = [0u8; ENTITY_LOOKUP_TRAMPOLINE_LEN];
    code[0x00..0x04].copy_from_slice(&[0x48, 0x8D, 0x1C, 0xC0]);
    code[0x04..0x08].copy_from_slice(&[0x48, 0xC1, 0xE3, 0x04]);
    code[0x08..0x0D].copy_from_slice(&[0xC5, 0xFA, 0x6F, 0x0C, 0x1A]);
    code[0x0D..0x12].copy_from_slice(&[0xC4, 0xE2, 0x71, 0x08, 0xC9]);
    code[0x12..0x16].copy_from_slice(&[0xC5, 0x79, 0xD7, 0xD9]);
    code[0x16..0x19].copy_from_slice(&[0x45, 0x85, 0xDB]);
    code[0x19..0x1B].copy_from_slice(&[0x75, 0x07]);
    code[0x1B..0x1D].copy_from_slice(&[0xFF, 0xC0]);
    code[0x1D] = 0xE9;
    code[0x1E..0x22].copy_from_slice(&rel_loop);
    code[0x22..0x24].copy_from_slice(&[0x48, 0xBB]);
    code[0x24..0x2C].copy_from_slice(&counter);
    code[0x2C..0x30].copy_from_slice(&[0xF0, 0x48, 0xFF, 0x03]);
    code[0x30] = 0xE9;
    code[0x31..0x35].copy_from_slice(&rel_ret);
    Some(code)
}

/// Allocates one writable 4096-byte page near `[base, base + image_size)` whose
/// address satisfies `fits`.
fn alloc_near_page(base: usize, image_size: usize, fits: impl Fn(usize) -> bool) -> Option<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    const MAX_STEPS: usize = 1usize << 15; // up to 2 GiB each side

    let below_start = base & !(GRANULE - 1);
    let above_start = base
        .checked_add(image_size)
        .and_then(|end| end.checked_next_multiple_of(GRANULE));

    for k in 0..MAX_STEPS {
        let step = k * GRANULE;
        let below = below_start.checked_sub(step + GRANULE);
        let above = above_start.and_then(|start| start.checked_add(step));
        for hint in [below, above].into_iter().flatten() {
            if hint < GRANULE || !fits(hint) {
                continue;
            }
            // SAFETY: requesting a fresh anonymous page at an explicit non-null
            // 64 KiB-aligned hint; fails with null if the address is in use.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    4096,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if p.is_null() {
                continue;
            }
            if fits(p as usize) {
                return Some(p.cast());
            }
            // SAFETY: freeing a fresh page we just allocated that fell out of range.
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
        }
    }
    None
}

/// Tracks cumulative misses and yields `(total, delta)` only when the counter
/// changes since the previous poll.
struct MissLogTracker {
    last_logged: u64,
}

impl MissLogTracker {
    const fn new() -> Self {
        Self { last_logged: 0 }
    }

    fn poll(&mut self, total: u64) -> Option<(u64, u64)> {
        if total == self.last_logged {
            return None;
        }
        let delta = total.wrapping_sub(self.last_logged);
        self.last_logged = total;
        Some((total, delta))
    }
}

/// Starts a background logger once that reports changes in
/// [`ENTITY_LOOKUP_MISSES`] every [`ENTITY_LOOKUP_LOG_INTERVAL`].
fn start_entity_lookup_miss_logger() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("victory-lookup-log".into())
            .spawn(|| {
                let mut tracker = MissLogTracker::new();
                loop {
                    std::thread::sleep(ENTITY_LOOKUP_LOG_INTERVAL);
                    if crate::threads::is_exiting() {
                        break;
                    }
                    let total = ENTITY_LOOKUP_MISSES.load(Ordering::Relaxed);
                    if let Some((misses, delta)) = tracker.poll(total) {
                        tracing::info!(
                            misses,
                            delta,
                            "title entity lookup (+0x50eb750) empty-slot exits ({FIX_ENTITY_LOOKUP_ENV})"
                        );
                    }
                }
            });
    });
}

/// Verifies every read-only signature lies within `image_size` and matches
/// byte-for-byte. Returns `Err(what)` on the first failure.
///
/// # Safety
/// `base` points to `image_size` mapped bytes and no title code is running yet.
unsafe fn verify_signatures(
    base: usize,
    image_size: usize,
    signatures: &[Signature<'_>],
) -> Result<(), &'static str> {
    for sig in signatures {
        if sig.expect.is_empty() {
            return Err(sig.what);
        }
        let Some(end) = sig.rva.checked_add(sig.expect.len()) else {
            return Err(sig.what);
        };
        if end > image_size {
            return Err(sig.what);
        }
        let at = (base + sig.rva) as *const u8;
        // SAFETY: `[base + rva, base + end)` is inside the mapped image.
        let now = unsafe { std::slice::from_raw_parts(at, sig.expect.len()) };
        if now != sig.expect {
            return Err(sig.what);
        }
    }
    Ok(())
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
        BUILD_1_0_2_1, ENTITY_LOOKUP_EARLY_RETURN_EXPECT, ENTITY_LOOKUP_EARLY_RETURN_RVA,
        ENTITY_LOOKUP_INNER_TAIL_EXPECT, ENTITY_LOOKUP_INNER_TAIL_RVA,
        ENTITY_LOOKUP_LOOP_HEAD_EXPECT, ENTITY_LOOKUP_LOOP_HEAD_RVA, ENTITY_LOOKUP_PATCH_EXPECT,
        ENTITY_LOOKUP_PATCH_RVA, MissLogTracker, OWN_UPSCALER_MAX_EXPECT, OWN_UPSCALER_MAX_NEW,
        OWN_UPSCALER_MAX_RVA, OWN_UPSCALER_MIN_INSN_RVA, Patch, RenderScaleEnv, Signature, apply,
        apply_all_checked, apply_entity_lookup_fix_value, apply_render_scale_value,
        apply_series_s_pool_patch_value, apply_series_s_rt_pages_value, checked_rel32, disarm_watchdog,
        encode_entity_lookup_jump, encode_entity_lookup_trampoline, parse_render_scale,
        render_scale_min_bytes, verify_signatures,
    };
    use crate::pool_table as pt;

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
        // SAFETY: a foreign hash returns before any byte is read, even when enabled.
        assert_eq!(
            unsafe {
                apply_entity_lookup_fix_value(
                    buf.as_ptr() as usize,
                    buf.len(),
                    &hash,
                    Some(OsStr::new("1")),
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

    #[test]
    fn entity_lookup_trampoline_and_jump_encoding_match_assembled_bytes() {
        let base = 0x1_4000_0000usize;
        let loop_head_va = base + ENTITY_LOOKUP_LOOP_HEAD_RVA;
        let early_return_va = base + ENTITY_LOOKUP_EARLY_RETURN_RVA;
        let patch_va = base + ENTITY_LOOKUP_PATCH_RVA;

        // Forward trampoline above image (0x14b100000).
        let tramp_above = 0x1_4b10_0000usize;
        let counter_a = 0x0000_7ff6_1234_5678u64;
        assert_eq!(
            encode_entity_lookup_jump(patch_va, tramp_above),
            Some([
                0xE9, 0x2A, 0x46, 0x01, 0x06, // jmp 0x14b100000 (rel32 = +0x0601462a)
                0x90, 0x90, // nop; nop
            ])
        );
        let expected_above: [u8; 53] = [
            0x48, 0x8D, 0x1C, 0xC0, // lea rbx, [rax+rax*8]
            0x48, 0xC1, 0xE3, 0x04, // shl rbx, 4
            0xC5, 0xFA, 0x6F, 0x0C, 0x1A, // vmovdqu xmm1, xmmword ptr [rdx+rbx]
            0xC4, 0xE2, 0x71, 0x08, 0xC9, // vpsignb xmm1, xmm1, xmm1
            0xC5, 0x79, 0xD7, 0xD9, // vpmovmskb r11d, xmm1
            0x45, 0x85, 0xDB, // test r11d, r11d
            0x75, 0x07, // jne +7 -> +0x22
            0xFF, 0xC0, // inc eax
            0xE9, 0xED, 0xB7, 0xFE, 0xF9, // jmp 0x1450eb80f (rel32 = -0x06014813)
            0x48, 0xBB, 0x78, 0x56, 0x34, 0x12, 0xF6, 0x7F, 0x00, 0x00, // movabs rbx, counter_a
            0xF0, 0x48, 0xFF, 0x03, // lock inc qword ptr [rbx]
            0xE9, 0xDB, 0xB8, 0xFE, 0xF9, // jmp 0x1450eb910 (rel32 = -0x06014725)
        ];
        assert_eq!(
            encode_entity_lookup_trampoline(tramp_above, loop_head_va, early_return_va, counter_a),
            Some(expected_above)
        );

        // Backward trampoline below image (0x13fff0000).
        let tramp_below = 0x1_3fff_0000usize;
        let counter_b = 0x0000_7ff7_dead_beefu64;
        assert_eq!(
            encode_entity_lookup_jump(patch_va, tramp_below),
            Some([
                0xE9, 0x2A, 0x46, 0xF0, 0xFA, // jmp 0x13fff0000 (rel32 = -0x050fb9d6)
                0x90, 0x90, // nop; nop
            ])
        );
        let expected_below: [u8; 53] = [
            0x48, 0x8D, 0x1C, 0xC0, // lea rbx, [rax+rax*8]
            0x48, 0xC1, 0xE3, 0x04, // shl rbx, 4
            0xC5, 0xFA, 0x6F, 0x0C, 0x1A, // vmovdqu xmm1, xmmword ptr [rdx+rbx]
            0xC4, 0xE2, 0x71, 0x08, 0xC9, // vpsignb xmm1, xmm1, xmm1
            0xC5, 0x79, 0xD7, 0xD9, // vpmovmskb r11d, xmm1
            0x45, 0x85, 0xDB, // test r11d, r11d
            0x75, 0x07, // jne +7 -> +0x22
            0xFF, 0xC0, // inc eax
            0xE9, 0xED, 0xB7, 0x0F, 0x05, // jmp 0x1450eb80f (rel32 = +0x050fb7ed)
            0x48, 0xBB, 0xEF, 0xBE, 0xAD, 0xDE, 0xF7, 0x7F, 0x00, 0x00, // movabs rbx, counter_b
            0xF0, 0x48, 0xFF, 0x03, // lock inc qword ptr [rbx]
            0xE9, 0xDB, 0xB8, 0x0F, 0x05, // jmp 0x1450eb910 (rel32 = +0x050fb8db)
        ];
        assert_eq!(
            encode_entity_lookup_trampoline(tramp_below, loop_head_va, early_return_va, counter_b),
            Some(expected_below)
        );

        // Displacements beyond signed 32-bit range are rejected cleanly.
        let too_far = base + 0x1_0000_0000usize;
        assert_eq!(checked_rel32(patch_va + 5, too_far), None);
        assert_eq!(encode_entity_lookup_jump(patch_va, too_far), None);
        assert_eq!(
            encode_entity_lookup_trampoline(too_far, loop_head_va, early_return_va, counter_a),
            None
        );
    }

    #[test]
    fn entity_lookup_signatures_are_verified_all_or_nothing() {
        // Place the four signatures at their exact relative spacing inside a
        // small buffer starting at `ENTITY_LOOKUP_LOOP_HEAD_RVA`.
        let origin = ENTITY_LOOKUP_LOOP_HEAD_RVA;
        let early_off = ENTITY_LOOKUP_EARLY_RETURN_RVA - origin;
        let tail_off = ENTITY_LOOKUP_INNER_TAIL_RVA - origin;
        let patch_off = ENTITY_LOOKUP_PATCH_RVA - origin;
        assert_eq!(tail_off + ENTITY_LOOKUP_INNER_TAIL_EXPECT.len(), patch_off);

        let total_len = patch_off + ENTITY_LOOKUP_PATCH_EXPECT.len() + 8;
        let mut buf = vec![0xCCu8; total_len];
        buf[0..ENTITY_LOOKUP_LOOP_HEAD_EXPECT.len()]
            .copy_from_slice(&ENTITY_LOOKUP_LOOP_HEAD_EXPECT);
        buf[early_off..early_off + ENTITY_LOOKUP_EARLY_RETURN_EXPECT.len()]
            .copy_from_slice(&ENTITY_LOOKUP_EARLY_RETURN_EXPECT);
        buf[tail_off..tail_off + ENTITY_LOOKUP_INNER_TAIL_EXPECT.len()]
            .copy_from_slice(&ENTITY_LOOKUP_INNER_TAIL_EXPECT);
        buf[patch_off..patch_off + ENTITY_LOOKUP_PATCH_EXPECT.len()]
            .copy_from_slice(&ENTITY_LOOKUP_PATCH_EXPECT);

        let sigs = [
            Signature {
                what: "loop head",
                rva: 0,
                expect: &ENTITY_LOOKUP_LOOP_HEAD_EXPECT,
            },
            Signature {
                what: "early return",
                rva: early_off,
                expect: &ENTITY_LOOKUP_EARLY_RETURN_EXPECT,
            },
            Signature {
                what: "inner tail",
                rva: tail_off,
                expect: &ENTITY_LOOKUP_INNER_TAIL_EXPECT,
            },
            Signature {
                what: "miss step",
                rva: patch_off,
                expect: &ENTITY_LOOKUP_PATCH_EXPECT,
            },
        ];

        // Exact match succeeds.
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { verify_signatures(buf.as_ptr() as usize, buf.len(), &sigs) },
            Ok(())
        );

        // Truncated image is refused before reading out of bounds.
        // SAFETY: `patch_off + 3 <= buf.len()`.
        assert_eq!(
            unsafe { verify_signatures(buf.as_ptr() as usize, patch_off + 3, &sigs) },
            Err("miss step")
        );

        // Flipping any byte in each anchor fails with that anchor's label.
        for (idx, expected_err) in [
            (0usize, "loop head"),
            (early_off + 4, "early return"),
            (tail_off + 2, "inner tail"),
            (patch_off + 1, "miss step"),
        ] {
            buf[idx] ^= 0xFF;
            // SAFETY: `buf` covers `buf.len()` bytes.
            assert_eq!(
                unsafe { verify_signatures(buf.as_ptr() as usize, buf.len(), &sigs) },
                Err(expected_err)
            );
            buf[idx] ^= 0xFF;
        }

        // Applying the jump patch touches only the 7 bytes at `patch_off`, and
        // a second verification/apply pass sees the patched bytes and refuses.
        let jump_new = encode_entity_lookup_jump(buf.as_ptr() as usize + patch_off, buf.as_ptr() as usize)
            .expect("within local buffer");
        let patches = [Patch {
            what: "miss step",
            rva: patch_off,
            expect: &ENTITY_LOOKUP_PATCH_EXPECT,
            new: &jump_new,
        }];
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) },
            Ok(1)
        );
        assert_eq!(&buf[patch_off..patch_off + 7], &jump_new);
        assert_eq!(
            &buf[tail_off..tail_off + ENTITY_LOOKUP_INNER_TAIL_EXPECT.len()],
            &ENTITY_LOOKUP_INNER_TAIL_EXPECT
        );
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { verify_signatures(buf.as_ptr() as usize, buf.len(), &sigs) },
            Err("miss step")
        );
    }

    #[test]
    fn entity_lookup_miss_log_tracker_reports_only_changes() {
        let mut tracker = MissLogTracker::new();
        assert_eq!(tracker.poll(0), None);
        assert_eq!(tracker.poll(1), Some((1, 1)));
        assert_eq!(tracker.poll(1), None);
        assert_eq!(tracker.poll(42), Some((42, 41)));
        assert_eq!(tracker.poll(42), None);
    }

    /// Decodes [`BUILD_1_0_2_1`] into a `blake3::Hash` so tests can exercise
    /// the matching-build path.
    fn title_build_hash() -> blake3::Hash {
        let hex = BUILD_1_0_2_1.as_bytes();
        let mut bytes = [0u8; 32];
        for (i, pair) in hex.chunks(2).enumerate() {
            let hi = (pair[0] as char).to_digit(16).unwrap();
            let lo = (pair[1] as char).to_digit(16).unwrap();
            bytes[i] = ((hi << 4) | lo) as u8;
        }
        blake3::Hash::from_bytes(bytes)
    }

    #[test]
    fn series_s_pool_patch_is_inert_without_flag_or_with_bad_values() {
        use std::ffi::OsStr;
        let buf = [0u8; 16];
        let title = title_build_hash();
        let foreign = blake3::hash(b"not the title");
        // Flag unset/empty/"0": no read, no write, even with a good hash+mb.
        for flag in [None, Some(OsStr::new("")), Some(OsStr::new("0"))] {
            // SAFETY: a disabled flag returns before any byte is read.
            assert_eq!(
                unsafe {
                    apply_series_s_pool_patch_value(
                        buf.as_ptr() as usize,
                        buf.len(),
                        &title,
                        flag,
                        Some(OsStr::new("2048")),
                    )
                },
                0
            );
        }
        // Flag on but the MiB value is invalid: nothing patched.
        // SAFETY: an invalid value returns before any byte is read.
        assert_eq!(
            unsafe {
                apply_series_s_pool_patch_value(
                    buf.as_ptr() as usize,
                    buf.len(),
                    &title,
                    Some(OsStr::new("1")),
                    Some(OsStr::new("lots")),
                )
            },
            0
        );
        // Flag on, valid mb, but a foreign build hash: nothing patched.
        // SAFETY: a foreign hash returns before any byte is read.
        assert_eq!(
            unsafe {
                apply_series_s_pool_patch_value(
                    buf.as_ptr() as usize,
                    buf.len(),
                    &foreign,
                    Some(OsStr::new("1")),
                    Some(OsStr::new("2048")),
                )
            },
            0
        );
    }

    #[test]
    fn series_s_pool_patch_bytes_round_trip_through_apply_all_checked() {
        // Place the Series S pool[2] expect bytes at a small buffer offset and
        // patch them with the real pool2_patch_bytes output.
        let (expect, new) = pt::pool2_patch_bytes(2048);
        assert_eq!(expect, pt::SERIES_S_POOL2_DEFAULT_BYTES.to_le_bytes());
        let patches = [Patch {
            what: "pool table: Series S pool[2] GPU/RT size",
            rva: 8,
            expect: &expect,
            new: &new,
        }];
        let mut buf = [0xCCu8; 32];
        buf[8..16].copy_from_slice(&expect);
        let before = buf;
        // Mismatched surroundings do not matter; only the patch bytes are
        // verified. A second pass must refuse (bytes already patched).
        // SAFETY: `buf` covers `buf.len()` bytes.
        assert_eq!(
            unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) },
            Ok(1)
        );
        assert_eq!(&buf[8..16], &new);
        assert_eq!(&buf[..8], &before[..8]);
        assert_eq!(&buf[16..], &before[16..]);
        assert_eq!(u64::from_le_bytes(new), 2048u64 << 20);
        // SAFETY: as above.
        assert!(unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) }.is_err());

        // A flipped expect byte leaves the buffer untouched (all-or-nothing).
        let mut buf = [0xCCu8; 32];
        buf[8..16].copy_from_slice(&expect);
        buf[10] ^= 0xFF;
        let before = buf;
        // SAFETY: as above.
        assert!(unsafe { apply_all_checked(buf.as_mut_ptr() as usize, buf.len(), &patches) }.is_err());
        assert_eq!(buf, before);
    }

    /// A buffer laid out like the title around `rt_transient_heap_pages`:
    /// shipped bytes at the real RVAs, 0xCC elsewhere.
    fn rt_pages_image() -> Vec<u8> {
        let mut img = vec![0xCCu8; pt::RT_PAGES_SIG_AFTER_RVA + 0x40];
        let f = pt::RT_PAGES_FN_RVA;
        img[f..f + pt::RT_PAGES_SIG_BEFORE.len()].copy_from_slice(&pt::RT_PAGES_SIG_BEFORE);
        img[pt::RT_PAGES_IMM_RVA..pt::RT_PAGES_IMM_RVA + 4]
            .copy_from_slice(&pt::SERIES_S_RT_PAGES_DEFAULT.to_le_bytes());
        let a = pt::RT_PAGES_SIG_AFTER_RVA;
        img[a..a + pt::RT_PAGES_SIG_AFTER.len()].copy_from_slice(&pt::RT_PAGES_SIG_AFTER);
        img
    }

    #[test]
    fn series_s_rt_pages_is_inert_unset_out_of_range_or_foreign() {
        use std::ffi::OsStr;
        let title = title_build_hash();
        let foreign = blake3::hash(b"not the title");
        let mut img = rt_pages_image();
        let before = img.clone();
        let cases: [(Option<&OsStr>, &blake3::Hash); 6] = [
            (None, &title),
            (Some(OsStr::new("")), &title),
            (Some(OsStr::new("6918")), &title),
            (Some(OsStr::new("16385")), &title),
            (Some(OsStr::new("abc")), &title),
            (Some(OsStr::new("11360")), &foreign),
        ];
        for (value, hash) in cases {
            // SAFETY: `img` covers `img.len()` bytes; these cases return
            // before any write.
            let n = unsafe {
                apply_series_s_rt_pages_value(img.as_mut_ptr() as usize, img.len(), hash, value)
            };
            assert_eq!(n, 0, "{value:?}");
            assert_eq!(img, before);
        }
        // A changed byte in either signature blocks the write.
        for at in [pt::RT_PAGES_FN_RVA + 7, pt::RT_PAGES_SIG_AFTER_RVA + 2] {
            let mut img = rt_pages_image();
            img[at] ^= 0xFF;
            let before = img.clone();
            // SAFETY: as above.
            let n = unsafe {
                apply_series_s_rt_pages_value(
                    img.as_mut_ptr() as usize,
                    img.len(),
                    &title,
                    Some(OsStr::new("11360")),
                )
            };
            assert_eq!(n, 0);
            assert_eq!(img, before);
        }
        // An image too short to hold the site is refused, not read past.
        let short = rt_pages_image();
        // SAFETY: the reported size is smaller than the buffer.
        let n = unsafe {
            apply_series_s_rt_pages_value(
                short.as_ptr() as usize,
                pt::RT_PAGES_IMM_RVA,
                &title,
                Some(OsStr::new("11360")),
            )
        };
        assert_eq!(n, 0);
    }

    #[test]
    fn series_s_rt_pages_writes_only_the_imm32() {
        use std::ffi::OsStr;
        let title = title_build_hash();
        let mut img = rt_pages_image();
        let before = img.clone();
        // SAFETY: `img` covers `img.len()` bytes.
        let n = unsafe {
            apply_series_s_rt_pages_value(
                img.as_mut_ptr() as usize,
                img.len(),
                &title,
                Some(OsStr::new("11360")),
            )
        };
        assert_eq!(n, 1);
        let imm = pt::RT_PAGES_IMM_RVA;
        assert_eq!(&img[imm..imm + 4], &[0x60, 0x2c, 0x00, 0x00]);
        assert_eq!(&img[..imm], &before[..imm]);
        assert_eq!(&img[imm + 4..], &before[imm + 4..]);
        // A second pass refuses: the imm no longer holds 0x1290.
        // SAFETY: as above.
        let n = unsafe {
            apply_series_s_rt_pages_value(
                img.as_mut_ptr() as usize,
                img.len(),
                &title,
                Some(OsStr::new("11360")),
            )
        };
        assert_eq!(n, 0);
    }
}
