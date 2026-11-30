//! The title's FidelityFX upscaler path, patched in for DLSS and DLSS Frame
//! Generation (`victory_hle::streamline`, `VICTORY_DLSS=1`,
//! `VICTORY_FRAMEGEN=1`). Our known build's patches make the title take its
//! own temporal pass (renderer 6) every time, which never calls FidelityFX:
//! there is no upscale dispatch for DLSS to take, nor depth and motion
//! vectors for frame generation. With either switch on, those patches are
//! left out and these make the title render through its FidelityFX path
//! (renderer 7, as Series S picks with the upscaler there) with the scene at
//! the DLSS mode's scale of the output; its upscale dispatches then reach
//! `victory_hle::modules::ffx`. Without the switches nothing here runs.
//!
//! Ported from victory-nvidia (trustno1-coder/victory-nvidia @ 829188e9,
//! `apps/victory/src/native_1440p.rs`, `prepare_upscaler`, from DexNom's
//! fork, GPL-3.0-or-later). Every place is checked against the stock bytes'
//! BLAKE3 first (no bytes of the title are in this repository); nothing is
//! patched if one differs.

use anyhow::{Context, Result, ensure};
use victory_hle::streamline::Mode;
use victory_loader::PreparedImage;

/// The retail build the places are known for (1.0.2.1).
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The title's renderer selection: `mov eax, 6; cmovne eax, ecx` (its own
/// temporal pass, or on Series S with the upscaler there the FidelityFX
/// path, 7).
const RENDERER_SELECTION: u32 = 0x007e_9421;
const STOCK_RENDERER_SELECTION: &str = "f0633abf37df17124108b1e37be64645bd4b2412b0524c2f89334f22bd948464";
/// The FidelityFX path's render size: the console check's result is noted as
/// the FidelityFX quality mode and picks the scaled branch, whose scale
/// multiplies the output size.
const UPSCALER_SIZING: u32 = 0x028e_f69a;
const STOCK_UPSCALER_SIZING: &str = "2ae2ac102d12ca003cb218413ef018e4dba68fc2003654a30c1743e13a820ffd";
/// The native branch's load of 1.0, and the scaled branch's of the scale.
const NATIVE_LOAD: u32 = 0x028e_f6a8;
const STOCK_NATIVE_LOAD: &str = "2579c24601d173b086a8136edf54ffd82720e6bf186f9139274bb09a45ddadf5";
const SCALED_LOAD: u32 = 0x028e_f6b2;
const STOCK_SCALED_LOAD: &str = "e218882c95d2e16163a409d55b3451519414eb87c4d6220785dc09852d4e14f4";
/// The scale the scaled branch loads (shared with other code: not written).
const UPSCALER_SCALE: u32 = 0x0615_d95c;
/// The title's own temporal pass's scene scale (the immediate
/// `VICTORY_RENDER_SCALE` patches at load time, `victory_loader::hooks`).
const TEMPORAL_SCALE: u32 = 0x028f_1e7e;

fn same(bytes: &[u8], hash: &str) -> bool {
    blake3::hash(bytes).to_hex().as_str() == hash
}

fn field<const N: usize>(image: &PreparedImage, rva: u32) -> Result<[u8; N]> {
    let offset = image.info.rva_to_file_offset(rva).context("upscaler path field missing")? as usize;
    image
        .bytes
        .get(offset..offset + N)
        .context("incomplete upscaler path field")?
        .try_into()
        .context("invalid upscaler path field length")
}

/// The patches, as `(rva, stock bytes, new bytes)`, that make the title
/// render through its FidelityFX path at `mode`'s scale; for
/// `PreparedImage::patch` with the rest of the title patches.
pub(crate) fn patches(image: &PreparedImage, mode: Mode) -> Result<Vec<(u32, Vec<u8>, Vec<u8>)>> {
    ensure!(
        image.original_hash.to_hex().as_str() == RETAIL_BUILD,
        "the upscaler path is only known for the retail build {RETAIL_BUILD}"
    );
    let selection = field::<8>(image, RENDERER_SELECTION)?;
    ensure!(same(&selection, STOCK_RENDERER_SELECTION), "unexpected renderer selection");
    let sizing = field::<14>(image, UPSCALER_SIZING)?;
    ensure!(same(&sizing, STOCK_UPSCALER_SIZING), "unexpected upscaler render size selection");
    ensure!(same(&field::<10>(image, NATIVE_LOAD)?, STOCK_NATIVE_LOAD), "unexpected upscaler native scale load");
    ensure!(same(&field::<8>(image, SCALED_LOAD)?, STOCK_SCALED_LOAD), "unexpected upscaler scaled load");
    ensure!(field::<4>(image, UPSCALER_SCALE)? == (2.0f32 / 3.0).to_le_bytes(), "unexpected upscaler scale");
    let temporal = field::<4>(image, TEMPORAL_SCALE)?;
    ensure!(temporal == (2.0f32 / 3.0).to_le_bytes(), "unexpected temporal scene scale");
    let mut out = vec![
        // Renderer 7 every time it is asked (the console check has run).
        (RENDERER_SELECTION, selection.to_vec(), vec![0xb8, 7, 0, 0, 0, 0x90, 0x90, 0x90]),
        // `mov eax, mode; mov [r14+0x90], eax; jmp scaled`.
        (UPSCALER_SIZING, sizing.to_vec(), vec![0xb8, mode.ffx_mode(), 0, 0, 0, 0x41, 0x89, 0x86, 0x90, 0, 0, 0, 0xeb, 0x0a]),
    ];
    if mode != Mode::Quality {
        // The jump leaves the native branch unreached: its load's operand
        // becomes a literal of ours, which the scaled branch loads.
        let literal = NATIVE_LOAD + 4;
        out.push((literal, field::<4>(image, literal)?.to_vec(), mode.scale().to_le_bytes().to_vec()));
        let displacement = literal as i32 - (SCALED_LOAD as i32 + 8);
        out.push((SCALED_LOAD + 4, field::<4>(image, SCALED_LOAD + 4)?.to_vec(), displacement.to_le_bytes().to_vec()));
    }
    let scale = mode.scale().to_le_bytes();
    if scale != temporal {
        out.push((TEMPORAL_SCALE, temporal.to_vec(), scale.to_vec()));
    }
    Ok(out)
}
