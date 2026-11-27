//! Mesh draws launched by the card: an amplification shader of ours
//! (`launch.hlsl`, embedded in `launch_code.rs`) in front of every translated
//! mesh shader (`VICTORY_MESH_LAUNCH=1`; off by default: the clamp of
//! `crate::indirect` before each record, as before).
//!
//! The title draws its meshes one indirect record a call, each from the
//! next slot of an argument buffer its own compute passes wrote: ~1,600–1,864
//! records a frame in the first rooms and 3,000–5,000 in heavy frames. Each
//! was bounded by a compute dispatch of ours between UAV barriers
//! (`crate::indirect::bound`), switching the GPU from graphics to compute and
//! back on every record.
//!
//! Here the record is read by the draw itself in pipeline order: the
//! pipeline's 1-thread amplification stage loads its three words where the
//! title's passes wrote them, bounds them as the clamp does (65,535 groups,
//! one-dimensional), charges the list's budget atomically (a record that does
//! not fit runs empty), and invokes `DispatchMesh`. Because the amplification
//! stage runs inside the draw at the exact command-list position of the
//! title's `ExecuteIndirect`, the title's own D3D12 barriers order its
//! culling/skinning compute passes before the draw without hoisting clamps
//! ahead of time or inserting extra full-UAV drains between draws.
//!
//! A mesh dispatch the CPU knows (`DispatchMesh`) gives its count as a root
//! constant and is launched the same way, unbounded by the budget as before.
//! An indirect call with a count buffer or more than one record keeps the
//! clamp and runs on the same pipeline made without the amplification stage
//! (`HostPipeline::launch::plain`, made the first time one needs it): the
//! translated mesh shader declares the 4-byte payload either way
//! (`victory_shader::emit::mesh_payload_bytes`), which the driver takes with
//! or without an amplification shader.

#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

#[cfg(windows)]
use crate::host::HostList;

#[path = "launch_code.rs"]
mod launch_code;

/// The amplification shader's signed DXIL container (see `launch.hlsl`).
const CODE: &[u8] = launch_code::CODE;

/// The root constant that tells the amplification stage to read the indirect
/// record on the card.
#[cfg(windows)]
pub(crate) const DIRECT_NONE: u32 = u32::MAX;

/// Where the amplification shader binds: `b0`, `t0`, `u0` in this space.
#[cfg(windows)]
const SPACE: u32 = victory_shader::emit::LAUNCH_SPACE;

/// Parses `VICTORY_MESH_LAUNCH`: `0` off (the default), `1` on, `2` alternating
/// (`alt`, 20 s on / 20 s off). Pure, for testing.
pub(crate) fn parse_mode(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("1") => 1,
        Some("alt") => 2,
        _ => 0,
    }
}

/// Whether mesh pipelines get the amplification stage and indirect mesh
/// records are launched by it (`VICTORY_MESH_LAUNCH=1` or `alt`; off by
/// default). The translated mesh shaders declare the 4-byte payload under the
/// same switch (`victory_shader::emit::mesh_payload_bytes`).
#[cfg(windows)]
pub(crate) fn on() -> bool {
    mode() != 0
}

/// `VICTORY_MESH_LAUNCH`: 0 off (default), 1 on, 2 in turn (`alt`, [`now`]).
#[cfg(windows)]
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("VICTORY_MESH_LAUNCH").ok().as_deref());
        if m != 0 {
            tracing::info!(
                mode = if m == 1 { "1" } else { "alt" },
                "VICTORY_MESH_LAUNCH active: mesh draws launched via amplification stage"
            );
        }
        m
    })
}

/// Whether a mesh draw is launched by the stage now: with `=1` always; with
/// `alt` twenty seconds with, twenty without, in turn, each change logged.
#[cfg(windows)]
pub(crate) fn now() -> bool {
    match mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "mesh draws from now (VICTORY_MESH_LAUNCH=alt): {}",
                    if on {
                        "ON, launched by the amplification stage"
                    } else {
                        "off, the clamp before each record"
                    }
                );
            }
            on
        }
    }
}

/// The amplification stage's code.
#[cfg(windows)]
pub(crate) fn code() -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: CODE.as_ptr().cast(),
        BytecodeLength: CODE.len(),
    }
}

/// The bytes of [`code`], for the pipeline library's names.
#[cfg(windows)]
pub(crate) fn bytes() -> &'static [u8] {
    CODE
}

/// The three root parameters the stage reads, in order: the direct group
/// count (one constant), the record (a root SRV), the list's budget (a
/// root UAV). Five root words.
#[cfg(windows)]
pub(crate) fn params() -> [D3D12_ROOT_PARAMETER1; 3] {
    let descriptor = |kind| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: SPACE,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
    };
    [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: SPACE,
                    Num32BitValues: 1,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_AMPLIFICATION,
        },
        descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV),
        descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV),
    ]
}

/// Mesh draws launched since the last line: records read by the card, and
/// dispatches whose count the CPU gave.
#[cfg(windows)]
static LAUNCHED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Records the launch of one mesh draw, the mesh pipeline with its stage
/// bound and the stage's parameters at `roots`: `record` the record's
/// address on the card (the card reads it), or the group count the CPU
/// knows. False if the list has no budget for a record.
#[cfg(windows)]
pub(crate) fn record(list: &HostList, roots: [u32; 3], what: Launch) -> bool {
    let l6 = match windows::core::Interface::cast::<ID3D12GraphicsCommandList6>(&list.list) {
        Ok(l6) => l6,
        Err(_) => return false,
    };
    let budget = list.budget();
    let (direct, record, budget) = match what {
        Launch::Record(address) => {
            let Some(budget) = budget else {
                return false;
            };
            (DIRECT_NONE, address, budget)
        }
        // The stage reads neither the record nor the budget; live
        // addresses all the same where the list has them.
        Launch::Direct(x) => (x, budget.unwrap_or(0), budget.unwrap_or(0)),
    };
    // SAFETY: an open list with the mesh pipeline and its root signature
    // set; the record and the budget are live buffers the list keeps.
    unsafe {
        list.list.SetGraphicsRoot32BitConstant(roots[0], direct, 0);
        list.list.SetGraphicsRootShaderResourceView(roots[1], record);
        list.list.SetGraphicsRootUnorderedAccessView(roots[2], budget);
        l6.DispatchMesh(1, 1, 1);
    }
    LAUNCHED[usize::from(matches!(what, Launch::Direct(_)))].fetch_add(1, Ordering::Relaxed);
    each_second();
    true
}

/// What one launch reads.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) enum Launch {
    /// The record at this address on the card.
    Record(u64),
    /// A group count known on the CPU.
    Direct(u32),
}

/// Says [`line`] once a second, from the launches themselves, per frame begun meanwhile.
#[cfg(windows)]
fn each_second() {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static SECOND: AtomicU64 = AtomicU64::new(0);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = SECOND.load(Ordering::Relaxed);
    if now > last && SECOND.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let frame = crate::frame::current();
        let frames = frame.saturating_sub(FRAME.swap(frame, Ordering::Relaxed)).max(1);
        line(frames as f64);
    }
}

/// The counts since the last line, per frame.
#[cfg(windows)]
fn line(frames: f64) {
    let [records, direct] = [0, 1].map(|i| LAUNCHED[i].swap(0, Ordering::Relaxed));
    if records + direct > 0 {
        tracing::info!(
            "mesh draws launched by the card per frame: {:.0} records read where the title wrote them, {:.0} counts \
             known on the CPU (no pass of ours between them; without VICTORY_MESH_LAUNCH=1 each record is clamped by one)",
            records as f64 / frames,
            direct as f64 / frames
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_launch_mode_defaults_off_and_parses_opt_in_values() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("")), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("false")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 1 ")), 1);
        assert_eq!(parse_mode(Some("alt")), 2);
        assert_eq!(parse_mode(Some(" alt ")), 2);
    }

    #[test]
    fn embedded_launch_shader_is_valid_signed_as_6_6_container() {
        use victory_shader::{Container, FourCC};
        assert!(CODE.starts_with(b"DXBC"));
        let c = Container::parse(CODE).expect("embedded launch DXIL container parses");
        let dxil = c.part(FourCC::DXIL).expect("DXIL part present");
        assert!(dxil.data.len() >= 24);
        let version = u32::from_le_bytes(dxil.data[0..4].try_into().unwrap());
        // Program kind 14 = amplification shader, SM 6.6 = 0x66.
        assert_eq!(version >> 16, 14, "expected amplification shader kind (14)");
        assert_eq!(version & 0xff, 0x66, "expected SM 6.6");
        assert!(c.part(FourCC::PSV0).is_some(), "PSV0 part present");
    }
}
