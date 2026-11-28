//! The title's fixed `rage::sysMemAllocator` pool table in `.rdata`, and the
//! opt-in Series S `pool[2]` (GPU/RT) size override
//! (`VICTORY_TITLE_POOL_PATCH=1` + `VICTORY_SERIES_S_POOL2_MB=<mb>`).
//!
//! Pure, Windows-API-free module so the layout constants, env parsing, and
//! patch-byte construction compile and unit-test directly on Linux. The
//! actual in-image write lives in `hooks` (Windows-only).
//!
//! Layout (Xbox Series 1.0.2.1 `game_scarlett_master.exe`, verified against
//! the cached mapped image; RVAs are image-relative):
//!
//! - `.rdata +0x6186250` holds two 0x50-byte console pool records. Boot
//!   allocator init (`+0x1e1ced0`) selects one with `al = is_series_s() ^ 1`
//!   (`call +0x75140; xor al, 1; lea rcx, [rax*5]; shl rcx, 4` =
//!   `record = base + al * 0x50`) and copies the 9 pool sizes (u64 each from
//!   `record + 0x08 + i*8`) into `.bss 0x1471bf9b0`; the init loop
//!   (`+0x1e1cf60`) then allocates each pool with `XMemVirtualAlloc` using
//!   those sizes before any pool is used. Series S selects record 0
//!   (`+0x6186250`), Series X record 1 (`+0x61862a0`).
//! - `pool[2]` (GPU/RT, `XMem` flags `0x283`) is the u64 at `record + 0x18`.
//!   Series S hardcodes `0x4FD00000` (1,277 MiB); that fixed sub-heap is what
//!   `rage::sysMemAllocator::HandleOutOfMemory` (`int3` at `+0x2219650`)
//!   traps on when Series S renders at scale 1.0 (1920x1080).
//! - Series X `pool[2]` is `0x89700000` (~2,197 MiB) in record 1; the patch
//!   never touches record 1, so the Series X path is unaffected even if the
//!   env keys are set on a Series X run.

use std::ffi::OsStr;

/// Environment variable that enables the Series S `pool[2]` patch (off when
/// unset, empty, or `"0"`).
pub const TITLE_POOL_PATCH_ENV: &str = "VICTORY_TITLE_POOL_PATCH";

/// Environment variable overriding the Series S `pool[2]` size in MiB
/// (default [`DEFAULT_POOL2_MB`]); only read when [`TITLE_POOL_PATCH_ENV`] is
/// on.
pub const SERIES_S_POOL2_MB_ENV: &str = "VICTORY_SERIES_S_POOL2_MB";

/// RVA of the pool table: two 0x50-byte console records in `.rdata`.
pub const POOL_TABLE_RVA: usize = 0x6186250;

/// Stride between the Series S record and the Series X record.
pub const CONSOLE_RECORD_STRIDE: usize = 0x50;

/// Offset of `pool[0]`'s size u64 within a record (the boot copy starts here).
pub const POOL0_OFFSET_IN_RECORD: usize = 0x08;

/// Offset of `pool[2]`'s (GPU/RT) size u64 within a record.
pub const POOL2_OFFSET_IN_RECORD: usize = 0x18;

/// Series S record RVA (selected when `is_series_s() ^ 1 == 0`).
pub const SERIES_S_RECORD_RVA: usize = POOL_TABLE_RVA;

/// Series X record RVA (never patched).
pub const SERIES_X_RECORD_RVA: usize = POOL_TABLE_RVA + CONSOLE_RECORD_STRIDE;

/// RVA of the Series S `pool[0]` size u64 (signature anchor).
pub const SERIES_S_POOL0_RVA: usize = SERIES_S_RECORD_RVA + POOL0_OFFSET_IN_RECORD;

/// RVA of the Series S `pool[2]` size u64 (the patched 8 bytes).
pub const SERIES_S_POOL2_RVA: usize = SERIES_S_RECORD_RVA + POOL2_OFFSET_IN_RECORD;

/// RVA of the Series X `pool[2]` size u64 (signature anchor, never written).
pub const SERIES_X_POOL2_RVA: usize = SERIES_X_RECORD_RVA + POOL2_OFFSET_IN_RECORD;

/// Series S `pool[0]` size as shipped: `0x48A00000` bytes.
pub const SERIES_S_POOL0_BYTES: u64 = 0x48A0_0000;

/// Series S `pool[2]` (GPU/RT) size as shipped: `0x4FD00000` = 1,277 MiB.
pub const SERIES_S_POOL2_DEFAULT_BYTES: u64 = 0x4FD0_0000;

/// Series X `pool[2]` size as shipped: `0x89700000` bytes (~2,197 MiB).
pub const SERIES_X_POOL2_BYTES: u64 = 0x8970_0000;

/// Default `pool[2]` override in MiB when [`SERIES_S_POOL2_MB_ENV`] is unset
/// or empty: 4,096 MiB.
pub const DEFAULT_POOL2_MB: u64 = 4096;

/// Largest accepted `pool[2]` override in MiB (the Series S title VA budget
/// reserved at boot is 16 GiB).
pub const MAX_POOL2_MB: u64 = 16 * 1024;

/// Returns `true` only when a boolean env switch is set to a non-empty value
/// other than `"0"` (matching the workspace convention where `=0` or empty
/// disables switches).
pub fn env_flag_enabled(value: Option<&OsStr>) -> bool {
    value.is_some_and(|v| match v.to_str() {
        Some(s) => {
            let trimmed = s.trim();
            !trimmed.is_empty() && trimmed != "0"
        }
        None => !v.is_empty(),
    })
}

/// Parses [`SERIES_S_POOL2_MB_ENV`]: unset or empty selects
/// [`DEFAULT_POOL2_MB`]; otherwise requires an integer in `1..=[MAX_POOL2_MB]`.
pub fn parse_pool2_mb(value: Option<&OsStr>) -> Result<u64, String> {
    let Some(raw) = value else {
        return Ok(DEFAULT_POOL2_MB);
    };
    let Some(text) = raw.to_str() else {
        return Err(raw.to_string_lossy().into_owned());
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_POOL2_MB);
    }
    match trimmed.parse::<u64>() {
        Ok(mb) if (1..=MAX_POOL2_MB).contains(&mb) => Ok(mb),
        _ => Err(trimmed.to_owned()),
    }
}

/// Returns the `(expect, new)` 8-byte little-endian slices for the Series S
/// `pool[2]` entry: `expect` is the shipped 1,277 MiB, `new` is `mb` MiB.
///
/// `mb` must come from [`parse_pool2_mb`] so `mb << 20` fits `u64` and the
/// size stays 1 MiB-aligned like the shipped value.
pub fn pool2_patch_bytes(mb: u64) -> ([u8; 8], [u8; 8]) {
    debug_assert!((1..=MAX_POOL2_MB).contains(&mb));
    (
        SERIES_S_POOL2_DEFAULT_BYTES.to_le_bytes(),
        (mb << 20).to_le_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_requires_non_empty_non_zero() {
        assert!(!env_flag_enabled(None));
        assert!(!env_flag_enabled(Some(OsStr::new(""))));
        assert!(!env_flag_enabled(Some(OsStr::new("   "))));
        assert!(!env_flag_enabled(Some(OsStr::new("0"))));
        assert!(!env_flag_enabled(Some(OsStr::new(" 0 "))));
        assert!(env_flag_enabled(Some(OsStr::new("1"))));
        assert!(env_flag_enabled(Some(OsStr::new(" true "))));
    }

    #[test]
    fn pool2_mb_defaults_and_parses() {
        assert_eq!(parse_pool2_mb(None), Ok(DEFAULT_POOL2_MB));
        assert_eq!(parse_pool2_mb(Some(OsStr::new(""))), Ok(DEFAULT_POOL2_MB));
        assert_eq!(parse_pool2_mb(Some(OsStr::new("  "))), Ok(DEFAULT_POOL2_MB));
        assert_eq!(parse_pool2_mb(Some(OsStr::new("4096"))), Ok(4096));
        assert_eq!(parse_pool2_mb(Some(OsStr::new(" 1277 "))), Ok(1277));
        assert_eq!(parse_pool2_mb(Some(OsStr::new("1"))), Ok(1));
        assert_eq!(
            parse_pool2_mb(Some(OsStr::new("16384"))),
            Ok(MAX_POOL2_MB)
        );
        for bad in ["0", "-1", "16385", "4096.5", "4GB", "abc", "99999999999999999999"] {
            assert!(parse_pool2_mb(Some(OsStr::new(bad))).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn pool_table_layout_constants() {
        // The boot copy reads 9 u64 sizes from record + 0x08 .. record + 0x48.
        assert_eq!(POOL2_OFFSET_IN_RECORD, POOL0_OFFSET_IN_RECORD + 2 * 8);
        assert_eq!(SERIES_S_POOL2_RVA, 0x6186268);
        assert_eq!(SERIES_X_POOL2_RVA, 0x61862b8);
        assert_eq!(SERIES_S_POOL0_RVA, 0x6186258);
        // pool[2] fits inside the 0x50-byte record with the copied 9 u64s.
        assert!(POOL2_OFFSET_IN_RECORD + 8 <= CONSOLE_RECORD_STRIDE);
        // Shipped Series S pool[2] is exactly 1,277 MiB.
        assert_eq!(SERIES_S_POOL2_DEFAULT_BYTES, 1277 * 1024 * 1024);
        assert_eq!(SERIES_S_POOL2_DEFAULT_BYTES >> 20, 1277);
    }

    #[test]
    fn pool2_patch_bytes_are_little_endian_and_aligned() {
        let (expect, new) = pool2_patch_bytes(4096);
        assert_eq!(expect, 0x4FD00000u64.to_le_bytes());
        assert_eq!(u64::from_le_bytes(new), 4096u64 << 20);
        assert_eq!(u64::from_le_bytes(new) % (1 << 20), 0);
        // 1,277 MiB round-trips to the shipped bytes.
        let (_, same) = pool2_patch_bytes(1277);
        assert_eq!(same, expect);
    }
}
