//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`victory_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::ffi::{CStr, CString};
use std::sync::Arc;

use victory_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

/// A `UINT` or `SINT` render target format: the host does not blend into
/// those ([`GraphicsState::host_blend`]).
fn integer_format(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

impl GraphicsState {
    /// The blend state the host can make for these render targets. D3D12
    /// refuses a pipeline that blends into a target of an integer format
    /// (`UINT` or `SINT`): the title does, and the console's GPU lets it
    /// (the blend is a no-op there). Blending is switched off for those
    /// targets and kept for the others; with no integer target that blends
    /// the state is returned as it is (so a logic op on an integer target,
    /// which D3D12 refuses together with independent blending, stays valid).
    pub(crate) fn host_blend(&self) -> D3D12_BLEND_DESC {
        let mut blend = self.blend;
        let n = (self.targets.NumRenderTargets as usize).min(8);
        let independent = blend.IndependentBlendEnable.as_bool();
        // Without independent blending, target 0's state stands for all.
        let integer = |i: usize| {
            integer_format(self.targets.RTFormats[i])
                && self.blend.RenderTarget[if independent { i } else { 0 }].BlendEnable.as_bool()
        };
        if !(0..n).any(integer) {
            return blend;
        }
        if !independent {
            let first = blend.RenderTarget[0];
            blend.RenderTarget = [first; 8];
            blend.IndependentBlendEnable = true.into();
        }
        for i in (0..n).filter(|&i| integer(i)) {
            blend.RenderTarget[i].BlendEnable = false.into();
        }
        blend
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers).
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => {}
            }
        }
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// the library and of the key a title pipeline is started early by.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    /// Serializes every field of the graphics state for [`super::warm_store`].
    pub(crate) fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.depth_bounds));
        for f in [
            self.rasterizer.DepthBiasClamp,
            self.rasterizer.SlopeScaledDepthBias,
        ] {
            out.extend(f.to_le_bytes());
        }
        let mut push_u32 = |v: u32| out.extend(v.to_le_bytes());
        push_u32(self.blend.AlphaToCoverageEnable.0 as u32);
        push_u32(self.blend.IndependentBlendEnable.0 as u32);
        for t in &self.blend.RenderTarget {
            push_u32(t.BlendEnable.0 as u32);
            push_u32(t.LogicOpEnable.0 as u32);
            push_u32(t.SrcBlend.0 as u32);
            push_u32(t.DestBlend.0 as u32);
            push_u32(t.BlendOp.0 as u32);
            push_u32(t.SrcBlendAlpha.0 as u32);
            push_u32(t.DestBlendAlpha.0 as u32);
            push_u32(t.BlendOpAlpha.0 as u32);
            push_u32(t.LogicOp.0 as u32);
            push_u32(u32::from(t.RenderTargetWriteMask));
        }
        push_u32(self.sample_mask);
        push_u32(self.rasterizer.FillMode.0 as u32);
        push_u32(self.rasterizer.CullMode.0 as u32);
        push_u32(self.rasterizer.FrontCounterClockwise.0 as u32);
        push_u32(self.rasterizer.DepthBias as u32);
        push_u32(self.rasterizer.DepthClipEnable.0 as u32);
        push_u32(self.rasterizer.MultisampleEnable.0 as u32);
        push_u32(self.rasterizer.AntialiasedLineEnable.0 as u32);
        push_u32(self.rasterizer.ForcedSampleCount);
        push_u32(self.rasterizer.ConservativeRaster.0 as u32);
        push_u32(self.depth.DepthEnable.0 as u32);
        push_u32(self.depth.DepthWriteMask.0 as u32);
        push_u32(self.depth.DepthFunc.0 as u32);
        push_u32(self.depth.StencilEnable.0 as u32);
        push_u32(u32::from(self.depth.StencilReadMask));
        push_u32(u32::from(self.depth.StencilWriteMask));
        for face in [&self.depth.FrontFace, &self.depth.BackFace] {
            push_u32(face.StencilFailOp.0 as u32);
            push_u32(face.StencilDepthFailOp.0 as u32);
            push_u32(face.StencilPassOp.0 as u32);
            push_u32(face.StencilFunc.0 as u32);
        }
        push_u32(self.strip_cut.0 as u32);
        push_u32(self.topology.0 as u32);
        push_u32(self.targets.NumRenderTargets);
        for format in &self.targets.RTFormats {
            push_u32(format.0 as u32);
        }
        push_u32(self.depth_format.0 as u32);
        push_u32(self.samples.Count);
        push_u32(self.samples.Quality);

        let count = u16::try_from(self.inputs.len().min(self.names.len())).unwrap_or(0);
        out.extend(count.to_le_bytes());
        for (e, name) in self.inputs.iter().zip(&self.names).take(usize::from(count)) {
            let name = name.as_bytes();
            let name_len = u16::try_from(name.len()).unwrap_or(0);
            out.extend(name_len.to_le_bytes());
            out.extend(&name[..usize::from(name_len)]);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    /// Deserializes a graphics state written by [`Self::put`].
    pub(crate) fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let next_u32 = |rest: &mut &[u8]| -> Option<u32> {
            let (head, after) = rest.split_first_chunk::<4>()?;
            *rest = after;
            Some(u32::from_le_bytes(*head))
        };
        let next_u16 = |rest: &mut &[u8]| -> Option<u16> {
            let (head, after) = rest.split_first_chunk::<2>()?;
            *rest = after;
            Some(u16::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next_u32(&mut rest)?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next_u32(&mut rest)?);
        g.blend.AlphaToCoverageEnable.0 = next_u32(&mut rest)? as i32;
        g.blend.IndependentBlendEnable.0 = next_u32(&mut rest)? as i32;
        for t in &mut g.blend.RenderTarget {
            t.BlendEnable.0 = next_u32(&mut rest)? as i32;
            t.LogicOpEnable.0 = next_u32(&mut rest)? as i32;
            t.SrcBlend.0 = next_u32(&mut rest)? as i32;
            t.DestBlend.0 = next_u32(&mut rest)? as i32;
            t.BlendOp.0 = next_u32(&mut rest)? as i32;
            t.SrcBlendAlpha.0 = next_u32(&mut rest)? as i32;
            t.DestBlendAlpha.0 = next_u32(&mut rest)? as i32;
            t.BlendOpAlpha.0 = next_u32(&mut rest)? as i32;
            t.LogicOp.0 = next_u32(&mut rest)? as i32;
            t.RenderTargetWriteMask = next_u32(&mut rest)? as u8;
        }
        g.sample_mask = next_u32(&mut rest)?;
        g.rasterizer.FillMode.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.CullMode.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.FrontCounterClockwise.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.DepthBias = next_u32(&mut rest)? as i32;
        g.rasterizer.DepthClipEnable.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.MultisampleEnable.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.AntialiasedLineEnable.0 = next_u32(&mut rest)? as i32;
        g.rasterizer.ForcedSampleCount = next_u32(&mut rest)?;
        g.rasterizer.ConservativeRaster.0 = next_u32(&mut rest)? as i32;
        g.depth.DepthEnable.0 = next_u32(&mut rest)? as i32;
        g.depth.DepthWriteMask.0 = next_u32(&mut rest)? as i32;
        g.depth.DepthFunc.0 = next_u32(&mut rest)? as i32;
        g.depth.StencilEnable.0 = next_u32(&mut rest)? as i32;
        g.depth.StencilReadMask = next_u32(&mut rest)? as u8;
        g.depth.StencilWriteMask = next_u32(&mut rest)? as u8;
        for face in [&mut g.depth.FrontFace, &mut g.depth.BackFace] {
            face.StencilFailOp.0 = next_u32(&mut rest)? as i32;
            face.StencilDepthFailOp.0 = next_u32(&mut rest)? as i32;
            face.StencilPassOp.0 = next_u32(&mut rest)? as i32;
            face.StencilFunc.0 = next_u32(&mut rest)? as i32;
        }
        g.strip_cut.0 = next_u32(&mut rest)? as i32;
        g.topology.0 = next_u32(&mut rest)? as i32;
        g.targets.NumRenderTargets = next_u32(&mut rest)?;
        for format in &mut g.targets.RTFormats {
            format.0 = next_u32(&mut rest)? as i32;
        }
        g.depth_format.0 = next_u32(&mut rest)? as i32;
        g.samples.Count = next_u32(&mut rest)?;
        g.samples.Quality = next_u32(&mut rest)?;

        let count = usize::from(next_u16(&mut rest)?);
        if count > 64 {
            return None;
        }
        let mut elements = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = usize::from(next_u16(&mut rest)?);
            let (name, after) = rest.split_at_checked(name_len)?;
            rest = after;
            let mut v = [0u32; 6];
            for slot in &mut v {
                *slot = next_u32(&mut rest)?;
            }
            elements.push((CString::new(name).ok()?, v));
        }
        if !rest.is_empty() {
            return None;
        }
        // `names` owns heap-allocated CStrings so raw pointers stored in
        // `inputs` remain valid when `GraphicsState` is moved.
        g.names = elements.iter().map(|(n, _)| n.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                next[slot] = offset + bytes;
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;
const _: () = assert!(RECTANGLES == crate::drawdebug::PSO_TOPOLOGY_RECTANGLES);

/// Whether the title's root SRVs are bound as one-view tables of the
/// buffer's host copy, whose reads past its end return zeros, rather than
/// as root descriptors, which have no size: a mesh shader's vertex fetch
/// has no record limit, and a read past the copy reaches whatever the host
/// placed after it (memory it has freed: the device is removed, upstream
/// PR #493). `VICTORY_ROOT_SRV_DIRECT=1` goes back to root descriptors.
pub(crate) fn bounded_root_srvs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ROOT_SRV_DIRECT").is_none())
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables like the SRVs (or root descriptors with
    /// `VICTORY_ROOT_SRV_DIRECT=1`).
    pub(crate) root_uavs: Vec<(u8, u32)>,
}

impl Stage {
    pub(crate) fn translated(&self) -> &Translated {
        self.shader
            .translated()
            .expect("host pipelines are made from translated shaders")
    }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`victory_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// Legacy `after_writes` UAV-writer flags (matches `cfb6bcc7`).
    pub(crate) legacy_writes: crate::segment_hazard::WriteFlags,
    /// Precise memory-writer flags (`VICTORY_SEGMENT_SYNC=writes|writes+state`).
    pub(crate) writes: crate::segment_hazard::WriteFlags,
    /// Release-enabled drawdebug metadata (pipeline key, stages/names, raster, formats).
    pub(crate) meta: crate::drawdebug::PipelineMeta,
    /// A mesh pipeline with the amplification stage of `crate::launch`.
    pub(crate) launch: Option<Launch>,
}

/// What a mesh pipeline with the amplification stage of `crate::launch` has
/// besides: the stage's root parameters, and the same pipeline without the
/// stage for indirect calls the stage does not launch (a count buffer, more
/// than one record, or the off phase of `VICTORY_MESH_LAUNCH=alt`), made
/// lazily the first time one arrives.
pub(crate) struct Launch {
    /// The direct group count, the record, the budget.
    pub(crate) roots: [u32; 3],
    plain: std::sync::OnceLock<Option<ID3D12PipelineState>>,
    recipe: Recipe,
}

/// How [`Launch::plain`] is made.
struct Recipe {
    root: ID3D12RootSignature,
    root_blob: Vec<u8>,
    ms: Arc<Shader>,
    ps: Option<Arc<Shader>>,
    pair: Option<Arc<(victory_shader::emit::HostShader, victory_shader::emit::HostShader)>>,
    state: MeshState,
    describe: String,
    depth_bounds: bool,
    pso_label: String,
    shaders: String,
}

impl Launch {
    /// The pipeline without the amplification stage (`None` if the host
    /// refused it: the call is dropped).
    pub(crate) fn plain(&self) -> Option<&ID3D12PipelineState> {
        self.plain
            .get_or_init(|| {
                let r = &self.recipe;
                let host = host()?;
                let bytecode = |dxil: &[u8]| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: dxil.as_ptr().cast(),
                    BytecodeLength: dxil.len(),
                };
                let code = |s: &Arc<Shader>| {
                    s.translated()
                        .map_or(D3D12_SHADER_BYTECODE::default(), |t| bytecode(&t.host.dxil))
                };
                let (ms, ps) = match &r.pair {
                    Some(pair) => (bytecode(&pair.0.dxil), bytecode(&pair.1.dxil)),
                    None => (
                        code(&r.ms),
                        r.ps.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), code),
                    ),
                };
                let name = super::library::name(
                    "mesh payload",
                    &r.root_blob,
                    &[&code_bytes(&ms), &code_bytes(&ps)],
                    &r.describe,
                );
                let none = Some(D3D12_SHADER_BYTECODE::default());
                match mesh_pipeline(&host.device, &r.root, none, ms, ps, &r.state, r.depth_bounds, &name) {
                    Ok(pso) => {
                        tracing::info!(
                            shaders = %r.shaders,
                            "host mesh pipeline without the launch stage, for an indirect call it does not launch"
                        );
                        crate::drawdebug::name_pso(&pso, || format!("{} without the launch stage", r.pso_label));
                        Some(pso)
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            shaders = %r.shaders,
                            "host mesh pipeline without the launch stage refused: its indirect calls with a count buffer or several records are dropped"
                        );
                        host.log_messages();
                        None
                    }
                }
            })
            .as_ref()
    }
}

// SAFETY: D3D12 objects are free-threaded; the rest is plain data.
unsafe impl Send for Launch {}
// SAFETY: as above.
unsafe impl Sync for Launch {}

/// The graphics state a mesh pipeline's stream names, with host blend and
/// effective rasterizer state (`VICTORY_CULL_NONE*`, `VICTORY_FLIP_FRONT_FACE`)
/// already resolved.
#[derive(Clone, Copy)]
struct MeshState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth1: D3D12_DEPTH_STENCIL_DESC1,
    targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

impl MeshState {
    fn of(g: &GraphicsState, rasterizer: D3D12_RASTERIZER_DESC) -> MeshState {
        MeshState {
            blend: g.host_blend(),
            sample_mask: g.sample_mask,
            rasterizer,
            depth: g.depth,
            depth1: g.depth1(),
            targets: g.targets,
            depth_format: g.depth_format,
            samples: g.samples,
        }
    }
}

impl HostPipeline {
    /// Returns the memory-write flags applicable to the active
    /// `VICTORY_SEGMENT_SYNC` mode.
    pub(crate) fn write_flags(
        &self,
        mode: crate::segment_hazard::SegmentSync,
    ) -> crate::segment_hazard::WriteFlags {
        if mode.uses_precise_writes() {
            self.writes
        } else {
            self.legacy_writes
        }
    }
}

/// Computes `(legacy_writes, precise_writes)` once for a pipeline's bound stages.
fn classify_pipeline_writes(
    stages: &[Stage],
    compute: bool,
) -> (
    crate::segment_hazard::WriteFlags,
    crate::segment_hazard::WriteFlags,
) {
    use crate::segment_hazard::{
        StageWriteMeta, WriteFlags, classify_stage_writes, classify_stage_writes_legacy,
    };
    let mut legacy = WriteFlags::NONE;
    let mut precise = WriteFlags::NONE;
    for stage in stages {
        let t = stage.translated();
        let meta = StageWriteMeta {
            compute,
            legacy_stores: t.stores,
            code_writes: t.code_writes,
            has_root_uav: stage
                .root_uavs
                .iter()
                .any(|&(slot, _)| slot != victory_shader::emit::SLOT_FAULTS),
            has_table_buffer_uav: t.has_table_buffer_uav,
            has_table_image_uav: t.has_table_image_uav,
            has_other_resource: t.has_other_resource,
            has_root_indexed_views: !t.host.root_indexed_views.is_empty(),
            has_slot_strides: t
                .host
                .root_srvs
                .contains(&victory_shader::emit::SLOT_STRIDES),
            has_slot_memory: t
                .host
                .root_srvs
                .contains(&victory_shader::emit::SLOT_MEMORY),
            has_resource_heap: t.has_resource_heap,
        };
        legacy |= classify_stage_writes_legacy(meta);
        precise |= classify_stage_writes(meta);
    }
    (legacy, precise)
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "no host pipeline: {reason} (logged once)");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        super::library::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)));
            stages
        };
        if mesh.is_some() && !host()?.mesh_shaders() {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for (s, _) in &stages {
            s.translated()?;
        }
        let pipeline_key = {
            let mut h = blake3::Hasher::new();
            for s in shaders {
                h.update(s.stage.as_bytes());
                h.update(s.hash.as_bytes());
            }
            h.update(g.map(GraphicsState::describe).unwrap_or_default().as_bytes());
            h.finalize().to_hex()[..32].to_owned()
        };
        let stage_hashes: Vec<&str> = shaders.iter().map(|s| s.hash.as_str()).collect();
        let stage_metas: Vec<crate::drawdebug::StageMeta> = stages
            .iter()
            .map(|&(s, _)| crate::drawdebug::StageMeta {
                stage: s.stage,
                hash: s.hash.clone(),
                name: s.program_name().map(str::to_owned),
                overridden: s.translated().is_some_and(|t| t.overridden),
            })
            .collect();
        let host = host()?;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        for &(shader, visibility) in &stages {
            let t = &shader.translated()?.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    let ours = if uav {
                        slot == victory_shader::emit::SLOT_FAULTS
                    } else {
                        slot == victory_shader::emit::SLOT_STRIDES
                            || slot == victory_shader::emit::SLOT_MEMORY
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV) && !ours && bounded_root_srvs() {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last()?;
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            super::samplers::know(&t.static_samplers);
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        let (legacy_writes, writes) = classify_pipeline_writes(&bound, compute.is_some());
        // A mesh pipeline's amplification stage (`crate::launch`): its three
        // parameters after the translated stages' (five root words).
        let mut launch_roots = (mesh.is_some() && crate::launch::on()).then(|| {
            let first = params.len() as u32;
            params.extend(crate::launch::params());
            [first, first + 1, first + 2]
        });
        let made = match root_signature(&host.device, &params, &samplers, compute.is_some()) {
            Err(e) if let Some([first, ..]) = launch_roots => {
                // Over the root signature's 64 words with them: fall back to
                // the clamped path without the amplification stage.
                tracing::warn!(
                    error = %e,
                    ?shaders,
                    "host root signature refused with the launch stage's parameters: made without"
                );
                params.truncate(first as usize);
                launch_roots = None;
                root_signature(&host.device, &params, &samplers, compute.is_some())
            }
            made => made,
        };
        let (root, root_blob) = match made {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return None;
            }
        };
        let code = |i: usize| {
            stages.get(i).and_then(|(s, _)| s.translated()).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |t| D3D12_SHADER_BYTECODE {
                    pShaderBytecode: t.host.dxil.as_ptr().cast(),
                    BytecodeLength: t.host.dxil.len(),
                },
            )
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::library::name("compute", &root_blob, &[&code_bytes(&code(0))], "");
            let made = super::library::pipeline(
                &name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateComputePipelineState(&desc) },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return None;
                }
            };
            let pso_label = crate::drawdebug::format_pso_name(
                shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            );
            tracing::info!(?shaders, "host pipeline");
            crate::drawdebug::name_pso(&pso, || pso_label.clone());
            return Some(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: pso_label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                legacy_writes,
                writes,
                meta: crate::drawdebug::PipelineMeta {
                    pipeline_hash: pipeline_key,
                    stages: stage_metas,
                    compute: true,
                    pso_topology: 0,
                    rt_formats: Vec::new(),
                    dsv_format: 0,
                    raster: None,
                },
                launch: None,
            });
        }
        let Some(g) = g else {
            return refuse("graphics state not kept (plain description)", shaders);
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let is_mesh = mesh.is_some();
        let raster_overrides = crate::drawdebug::raster_overrides(
            cull_none_mode(),
            is_mesh,
            g.topology.0,
            &pipeline_key,
            &stage_hashes,
        );
        let mut state = g.describe();
        raster_overrides.append_cache_suffix(&mut state);
        let rt_formats: Vec<i32> = g.targets.RTFormats
            [..g.targets.NumRenderTargets.min(8) as usize]
            .iter()
            .map(|f| f.0)
            .collect();
        let effective_rasterizer = rasterizer_for(g.rasterizer, raster_overrides);
        let raster_meta = crate::drawdebug::RasterMeta {
            cull_mode: g.rasterizer.CullMode.0,
            effective_cull_mode: effective_rasterizer.CullMode.0,
            front_ccw: g.rasterizer.FrontCounterClockwise.as_bool(),
            effective_front_ccw: effective_rasterizer.FrontCounterClockwise.as_bool(),
            cull_none_applied: raster_overrides.disable_cull,
            front_face_flipped: raster_overrides.flip_front_face,
        };
        if let Some(ms) = mesh {
            // A mesh program whose outputs pass D3D12's 32 KiB is linked with this pixel
            // program ([`linked`]): the pipeline gets the two made for each other, which bind
            // as the shared translations do. Skip linking if either stage uses a DXIL override
            // from `VICTORY_SHADER_OVERRIDE_DIR` so the overridden bytecode is preserved.
            let any_overridden = stage_metas.iter().any(|s| s.overridden);
            let pair = (!any_overridden)
                .then(|| stages.get(1).and_then(|(ps, _)| linked(ms, ps)))
                .flatten();
            let bytecode = |dxil: &[u8]| D3D12_SHADER_BYTECODE {
                pShaderBytecode: dxil.as_ptr().cast(),
                BytecodeLength: dxil.len(),
            };
            let (ms_code, ps_code) = match &pair {
                Some(pair) => (bytecode(&pair.0.dxil), bytecode(&pair.1.dxil)),
                None => (code(0), code(1)),
            };
            let pso_label = crate::drawdebug::format_pso_name(
                shaders.iter().map(|s| (s.stage, s.hash.as_str())),
            );
            let mesh_state = MeshState::of(g, effective_rasterizer);
            let with_payload = victory_shader::emit::mesh_payload_bytes() != 0;
            let make = |launched: bool| {
                let (amplification, name) = if launched {
                    (
                        Some(crate::launch::code()),
                        super::library::name(
                            "mesh launched",
                            &root_blob,
                            &[&code_bytes(&ms_code), &code_bytes(&ps_code), crate::launch::bytes()],
                            &state,
                        ),
                    )
                } else if with_payload {
                    (
                        Some(D3D12_SHADER_BYTECODE::default()),
                        super::library::name(
                            "mesh payload",
                            &root_blob,
                            &[&code_bytes(&ms_code), &code_bytes(&ps_code)],
                            &state,
                        ),
                    )
                } else {
                    // Default-off path: keep the exact "mesh triangles" stream
                    // layout without an AS subobject for existing cache hits.
                    (
                        None,
                        super::library::name(
                            "mesh triangles",
                            &root_blob,
                            &[&code_bytes(&ms_code), &code_bytes(&ps_code)],
                            &state,
                        ),
                    )
                };
                mesh_pipeline(
                    &host.device,
                    &root,
                    amplification,
                    ms_code,
                    ps_code,
                    &mesh_state,
                    depth_bounds,
                    &name,
                )
            };
            let refused = |e: windows::core::Error| {
                tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                host.log_messages();
            };
            let (pso, launch) = match launch_roots {
                Some(roots) => match make(true) {
                    Ok(pso) => {
                        let recipe = Recipe {
                            root: root.clone(),
                            root_blob: root_blob.clone(),
                            ms: stages[0].0.clone(),
                            ps: stages.get(1).map(|(s, _)| (*s).clone()),
                            pair: pair.clone(),
                            state: mesh_state,
                            describe: state.clone(),
                            depth_bounds,
                            pso_label: pso_label.clone(),
                            shaders: format!("{shaders:?}"),
                        };
                        (
                            pso,
                            Some(Launch {
                                roots,
                                plain: std::sync::OnceLock::new(),
                                recipe,
                            }),
                        )
                    }
                    Err(e) => {
                        tracing::warn!(
                            error = %e,
                            ?shaders,
                            "host mesh pipeline refused with the launch stage: made without"
                        );
                        host.log_messages();
                        match make(false) {
                            Ok(pso) => (pso, None),
                            Err(e) => {
                                refused(e);
                                return None;
                            }
                        }
                    }
                },
                None => match make(false) {
                    Ok(pso) => (pso, None),
                    Err(e) => {
                        refused(e);
                        return None;
                    }
                },
            };
            tracing::info!(?shaders, launched = launch.is_some(), "host mesh pipeline");
            crate::drawdebug::name_pso(&pso, || pso_label.clone());
            return Some(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: pso_label,
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                legacy_writes,
                writes,
                meta: crate::drawdebug::PipelineMeta {
                    pipeline_hash: pipeline_key,
                    stages: stage_metas,
                    compute: false,
                    pso_topology: g.topology.0,
                    rt_formats,
                    dsv_format: g.depth_format.0,
                    raster: Some(raster_meta),
                },
                launch,
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = stages.get(1).and_then(|(s, _)| s.translated());
            let vs = &stages[0].0.translated()?.host.dxil;
            match victory_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        // Apply scoped CULL_NONE (`VICTORY_CULL_NONE=rectlist|1` or
        // `VICTORY_CULL_NONE_ONLY`) and optional winding flip
        // (`VICTORY_FLIP_FRONT_FACE`).
        let rasterizer = effective_rasterizer;
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: g.host_blend(),
            SampleMask: g.sample_mask,
            RasterizerState: rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::library::name(
                "graphics rectangles",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1)), &gs[..]],
                &state,
            ),
            None => super::library::name(
                "graphics",
                &root_blob,
                &[&code_bytes(&code(0)), &code_bytes(&code(1))],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(&host.device, &root, desc, g.depth1(), name);
            }
            super::library::pipeline(
                name,
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                // SAFETY: as above.
                || unsafe { host.device.CreateGraphicsPipelineState(desc) },
            )
        };
        let mut made = make(&desc, &name(rect_gs.as_ref()));
        if made.is_err() && rect_gs.is_some() {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(?shaders, "host pipeline refused with the rectangle geometry stage");
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, &name(None));
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return None;
            }
        };
        let pso_label = crate::drawdebug::format_pso_name(
            shaders.iter().map(|s| (s.stage, s.hash.as_str())),
        );
        tracing::info!(?shaders, "host pipeline");
        crate::drawdebug::name_pso(&pso, || pso_label.clone());
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Some(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: pso_label,
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
            legacy_writes,
            writes,
            meta: crate::drawdebug::PipelineMeta {
                pipeline_hash: pipeline_key,
                stages: stage_metas,
                compute: false,
                pso_topology: g.topology.0,
                rt_formats,
                dsv_format: g.depth_format.0,
                raster: Some(raster_meta),
            },
            launch: None,
        })
    }
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let device = device.cast::<ID3D12Device2>()?;
    super::library::pipeline(
        name,
        // SAFETY: the stream holds whole subobjects pointing at live data.
        |library, name| unsafe { library.LoadPipeline(name, &desc) },
        // SAFETY: as above.
        || unsafe { device.CreatePipelineState(&desc) },
    )
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    let base = Stream {
        root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
        vs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS),
        ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS),
        blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState),
        mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask),
        raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState),
        depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth),
        input: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout),
        strip_cut: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue),
        topology: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType),
        targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets),
        dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat),
        samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc),
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = base;
        stream_pipeline(device, &mut stream, name)
    } else {
        let mut stream = StreamGs {
            base,
            gs: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS),
        };
        stream_pipeline(device, &mut stream, name)
    }
}

/// The mesh program `ms` and the pixel program `ps` translated for one pipeline
/// ([`victory_shader::emit::link_mesh`]), when `ms`'s outputs pass D3D12's 32 KiB as it is
/// translated alone: 71 of the title's mesh programs (pedestrian, vehicle and prop transforms
/// with fire, spatter, decal and transmission variants) declare 65 to 71 output components
/// for 128 vertices, which the validator refuses; NVIDIA's driver built them anyway. Linked,
/// the mesh program writes only the outputs `ps` reads and `ps` declares only the inputs it
/// reads. Made once per pair (both programs translated again, not kept on disk: the pipeline
/// library keeps the pipeline); `None` when `ms` fits, or the pair does not link (then the
/// pipeline is made of the shared translations, as before). `VICTORY_MESH_LINK=0` turns it
/// off.
fn linked(
    ms: &Arc<Shader>,
    ps: &Arc<Shader>,
) -> Option<Arc<(victory_shader::emit::HostShader, victory_shader::emit::HostShader)>> {
    type Pair = Option<Arc<(victory_shader::emit::HostShader, victory_shader::emit::HostShader)>>;
    static PAIRS: std::sync::Mutex<Option<std::collections::HashMap<(String, String), Pair>>> =
        std::sync::Mutex::new(None);
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_MESH_LINK").is_none_or(|v| v != "0")) {
        return None;
    }
    let (tm, tp) = (ms.translated()?, ps.translated()?);
    // (most mesh programs fit: nothing more to do for them)
    if victory_shader::emit::mesh_fits(&tm.host.dxil).unwrap_or(true) {
        return None;
    }
    let key = (ms.hash.clone(), ps.hash.clone());
    if let Some(pair) = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).get(&key) {
        return pair.clone();
    }
    // (translated outside the lock: two workers on one pair translate it twice at worst)
    let pair = match victory_shader::emit::link_mesh(&ms.container, &tm.host, &ps.container, &tp.host) {
        Ok(Some(pair)) => {
            tracing::info!(shaders = ?[ms, ps], "mesh outputs over 32 KiB: the pair is linked for its pipeline");
            Some(Arc::new(pair))
        }
        Ok(None) => {
            tracing::warn!(shaders = ?[ms, ps], "mesh outputs over 32 KiB, and the pair does not link");
            None
        }
        Err(e) => {
            tracing::warn!(shaders = ?[ms, ps], error = %e, "mesh outputs over 32 KiB, and the pair does not translate linked");
            None
        }
    };
    PAIRS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert(key, pair.clone());
    pair
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader: without it the pipeline library refuses to load a stored
/// pipeline with the very stream it was made from (`E_INVALIDARG`; debug
/// layer message 972, "does not match the one used to create the PSO"), so
/// every mesh pipeline was compiled again, and its store then refused (970,
/// "already exists"). The translation makes triangle mesh shaders only
/// (`mesh_prologue` refuses others), and the debug layer wants the two to
/// agree (1323).
fn cull_none_mode_from(value: Option<&std::ffi::OsStr>) -> crate::drawdebug::CullNoneMode {
    match crate::drawdebug::parse_cull_none_mode(value.and_then(|v| v.to_str())) {
        Ok(mode) => mode,
        Err(bad) => {
            tracing::warn!(
                value = bad,
                "unrecognized VICTORY_CULL_NONE value (expected 0|1|rectlist); keeping title CullMode"
            );
            crate::drawdebug::CullNoneMode::Off
        }
    }
}

fn cull_none_mode() -> crate::drawdebug::CullNoneMode {
    static MODE: std::sync::OnceLock<crate::drawdebug::CullNoneMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = cull_none_mode_from(std::env::var_os("VICTORY_CULL_NONE").as_deref());
        match mode {
            crate::drawdebug::CullNoneMode::Off => {}
            crate::drawdebug::CullNoneMode::RectList => {
                tracing::info!(
                    "VICTORY_CULL_NONE=rectlist active: forcing D3D12_CULL_MODE_NONE only on RECTLIST pipelines (topology 19)"
                );
            }
            crate::drawdebug::CullNoneMode::All => {
                tracing::info!(
                    "VICTORY_CULL_NONE active: forcing D3D12_CULL_MODE_NONE on graphics and mesh pipelines"
                );
            }
        }
        mode
    })
}

fn rasterizer_for(
    mut rasterizer: D3D12_RASTERIZER_DESC,
    overrides: crate::drawdebug::RasterOverrides,
) -> D3D12_RASTERIZER_DESC {
    if overrides.disable_cull {
        rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    }
    if overrides.flip_front_face {
        rasterizer.FrontCounterClockwise = (!rasterizer.FrontCounterClockwise.as_bool()).into();
    }
    rasterizer
}

#[allow(clippy::too_many_arguments)]
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    amplification: Option<D3D12_SHADER_BYTECODE>,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &MeshState,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    #[repr(C)]
    struct StreamWithAs<D> {
        root: Sub<*mut std::ffi::c_void>,
        amplification: Sub<D3D12_SHADER_BYTECODE>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    if let Some(amplification) = amplification {
        let build = |depth: Sub<_>| {
            let mut stream = StreamWithAs {
                root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
                amplification: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, amplification),
                ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
                ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
                blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
                mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
                raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
                depth,
                targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
                dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
                samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
                topology: Sub(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                ),
            };
            stream_pipeline(device, &mut stream, name)
        };
        if depth_bounds {
            let mut stream = StreamWithAs {
                root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
                amplification: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, amplification),
                ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
                ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
                blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
                mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
                raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
                depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1),
                targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
                dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
                samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
                topology: Sub(
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                ),
            };
            return stream_pipeline(device, &mut stream, name);
        }
        return build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth));
    }
    let build = |depth: Sub<_>| {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth,
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    };
    if depth_bounds {
        let mut stream = Stream {
            root: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw()),
            ms: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms),
            ps: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps),
            blend: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, g.blend),
            mask: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, g.sample_mask),
            raster: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer),
            depth: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, g.depth1),
            targets: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets),
            dsv: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format),
            samples: Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples),
            topology: Sub(
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            ),
        };
        stream_pipeline(device, &mut stream, name)
    } else {
        build(Sub(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, g.depth))
    }
}

/// The bytes of shader code (none for an absent stage).
fn code_bytes(code: &D3D12_SHADER_BYTECODE) -> Vec<u8> {
    if code.pShaderBytecode.is_null() {
        return Vec::new();
    }
    // SAFETY: a translation's own bytes, alive while its shader is.
    unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast::<u8>(), code.BytecodeLength) }.to_vec()
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input
                    | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("root signature: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok((device.CreateRootSignature(0, bytes)?, bytes.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::*;

    /// A triangle mesh shader of our own and a pixel shader for it.
    const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
    const PS: &str = "float4 main() : SV_Target { return 1; }";

    /// The PC `dxc.exe` (`VICTORY_PC_DXC`, else the newest Windows SDK's).
    fn dxc() -> Option<PathBuf> {
        let dxc = match std::env::var_os("VICTORY_PC_DXC") {
            Some(p) => PathBuf::from(p),
            None => victory_shader::emit::validator::Validator::default_path()?
                .with_file_name("dxc.exe"),
        };
        dxc.exists().then_some(dxc)
    }

    fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
        let (hlsl, out) = (
            dir.join(format!("{profile}.hlsl")),
            dir.join(format!("{profile}.dxil")),
        );
        std::fs::write(&hlsl, src).unwrap();
        let status = std::process::Command::new(dxc)
            .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
            .arg(&out)
            .arg(&hlsl)
            .status()
            .unwrap();
        assert!(status.success(), "dxc failed for {profile}");
        std::fs::read(out).unwrap()
    }

    fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
        D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        }
    }

    /// A mesh pipeline made once is loaded from the library the next time,
    /// not compiled again (a stream without a topology never loads).
    #[test]
    fn a_mesh_pipeline_loads_from_the_library() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        if !host.mesh_shaders() {
            eprintln!("no host mesh shader support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        // This pipeline has only a color target, with no depth buffer.
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
        let state = MeshState::of(&g, g.rasterizer);
        mesh_pipeline(&host.device, &root, None, code(&ms), code(&ps), &state, false, &name).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        mesh_pipeline(&host.device, &root, None, code(&ms), code(&ps), &state, false, &name).expect("made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the mesh pipeline was compiled again instead of loaded from the library"
        );
    }

    /// Offline compile probe (ignored; run by hand under Wine on a host GPU):
    /// `VICTORY_COMPILE_PROBE=<console .cdxil>` makes that compute
    /// container's host pipeline through the run's own path (translation,
    /// root signature, `CreateComputePipelineState`) and prints how long it
    /// took. A driver compile that never returns hangs here, so run it under
    /// a wall-clock timeout. The translator's switches come from the
    /// environment, as in a run; `VICTORY_SHADER_OVERRIDE_DIR` swaps in
    /// edited DXIL under the same root signature.
    #[test]
    #[ignore = "needs a host GPU and VICTORY_COMPILE_PROBE"]
    fn compile_probe() {
        let Some(path) = std::env::var_os("VICTORY_COMPILE_PROBE") else {
            eprintln!("VICTORY_COMPILE_PROBE unset; skipped");
            return;
        };
        assert!(host().is_some(), "no host GPU");
        let bytes = std::fs::read(&path).expect("read the container");
        let shader = super::super::shader("compute", &bytes);
        let began = std::time::Instant::now();
        let translated = shader.translated().is_some();
        eprintln!(
            "COMPILE-PROBE {} translated={translated} after {:.2} s",
            shader.hash,
            began.elapsed().as_secs_f64()
        );
        let began = std::time::Instant::now();
        let made = HostPipeline::new(std::slice::from_ref(&shader), None);
        eprintln!(
            "COMPILE-PROBE {} made={} in {:.2} s",
            shader.hash,
            made.is_some(),
            began.elapsed().as_secs_f64()
        );
        assert!(made.is_some(), "no host pipeline");
    }

    const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

    #[test]
    fn blending_into_integer_targets_is_switched_off_and_kept_elsewhere() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 3;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R32_UINT;
        g.targets.RTFormats[2] = DXGI_FORMAT_R16_SINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        g.blend.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        // Not independent: target 0's state stands for all three.
        let b = g.host_blend();
        assert!(b.IndependentBlendEnable.as_bool());
        assert!(b.RenderTarget[0].BlendEnable.as_bool(), "the unorm target keeps it");
        assert!(!b.RenderTarget[1].BlendEnable.as_bool());
        assert!(!b.RenderTarget[2].BlendEnable.as_bool());
        assert_eq!(b.RenderTarget[1].SrcBlend, D3D12_BLEND_SRC_ALPHA, "the rest of the state is copied");

        // Independent: each target's own state, only the integer ones cleared.
        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[1].BlendEnable = true.into();
        g.blend.RenderTarget[2].BlendEnable = false.into();
        let b = g.host_blend();
        assert!(b.RenderTarget[0].BlendEnable.as_bool());
        assert!(!b.RenderTarget[1].BlendEnable.as_bool());
        assert!(!b.RenderTarget[2].BlendEnable.as_bool());

        // A logic op on an integer target, no blending: D3D12 refuses a logic
        // op together with independent blending, so nothing is changed.
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R32_UINT;
        g.blend.RenderTarget[0].LogicOpEnable = true.into();
        g.blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
        let b = g.host_blend();
        assert!(!b.IndependentBlendEnable.as_bool());
        assert!(b.RenderTarget[0].LogicOpEnable.as_bool());

        // No integer target among those in use (target 3 is past the count):
        // the state is returned as it is.
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[3] = DXGI_FORMAT_R32_UINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        let b = g.host_blend();
        assert!(!b.IndependentBlendEnable.as_bool());
        assert!(b.RenderTarget[0].BlendEnable.as_bool());
    }

    /// The host refuses a pipeline that blends into an integer target; with
    /// the blending switched off (`host_blend`) it makes it.
    #[test]
    fn a_pipeline_blending_into_an_integer_target_is_made_without_the_blending() {
        let Some(host) = host() else {
            return;
        };
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), "uint main() : SV_Target { return 1; }", "ps_6_5");
        let (root, _) = root_signature(&host.device, &[], &[], false).unwrap();
        let mut g = GraphicsState::default();
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.depth.DepthEnable = false.into();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R32_UINT;
        g.blend.RenderTarget[0].BlendEnable = true.into();
        let make = |blend: D3D12_BLEND_DESC| {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed pointer, never released by the descriptor.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: code(&vs),
                PS: code(&ps),
                BlendState: blend,
                SampleMask: g.sample_mask,
                RasterizerState: g.rasterizer,
                DepthStencilState: g.depth,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: g.targets.RTFormats,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            // SAFETY: a plain creation call on the host device.
            unsafe { host.device.CreateGraphicsPipelineState::<ID3D12PipelineState>(&desc) }
        };
        assert!(make(g.blend).is_err(), "this host makes a pipeline that blends into R32_UINT");
        assert!(make(g.host_blend()).is_ok(), "the host makes it without the blending");

        // A logic op on the integer target, with no blending, is valid as it
        // is; `host_blend` must not turn it into a state the host refuses.
        g.blend.RenderTarget[0].BlendEnable = false.into();
        g.blend.RenderTarget[0].LogicOpEnable = true.into();
        g.blend.RenderTarget[0].LogicOp = D3D12_LOGIC_OP_XOR;
        assert!(make(g.blend).is_ok(), "the host makes a logic op on R32_UINT");
        assert!(make(g.host_blend()).is_ok(), "and still does through host_blend");
    }

    /// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
    /// pipeline library and culls or passes fragments according to
    /// `OMSetDepthBounds` (including across a command-list cut).
    #[test]
    #[ignore = "fails on the CI runner's software renderer (WARP); run it by name with --ignored on a card"]
    fn depth_bounds_pipeline_loads_and_filters_draws() {
        let Some(host) = host() else {
            return;
        };
        if !host.depth_bounds() {
            eprintln!("no host depth bounds support; skipped");
            return;
        }
        let Some(dxc) = dxc() else {
            eprintln!("no PC dxc.exe; skipped");
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
        let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
        let (root, root_blob) = root_signature(&host.device, &[], &[], false).unwrap();

        let mut g = GraphicsState::default();
        // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
        // depth test itself off so only depth bounds gates the draw.
        #[repr(C, align(8))]
        struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
        let sub = Sub21(
            21,
            D3D12_DEPTH_STENCIL_DESC1 {
                DepthEnable: false.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
                DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                DepthBoundsTestEnable: true.into(),
                ..Default::default()
            },
        );
        // SAFETY: `sub` is a complete subobject 21.
        unsafe { g.read(21, (&raw const sub).cast()) };
        assert!(g.depth_bounds);
        assert!(g.describe().contains("depth-bounds"));
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;

        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed pointer, never released by the descriptor.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(&vs),
            PS: code(&ps),
            BlendState: g.blend,
            SampleMask: g.sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            IBStripCutValue: g.strip_cut,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        let name = super::super::library::name(
            "graphics depth-bounds test",
            &root_blob,
            &[&vs, &ps],
            &g.describe(),
        );
        let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
            .expect("depth-bounds PSO made again");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "the depth-bounds pipeline was compiled again instead of loaded from the library"
        );

        // Execute two draws against a depth buffer cleared to 0.5:
        // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
        // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
        let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4,
                Height: 4,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid heap and resource descriptions.
            unsafe {
                host.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, Some(&clear), &mut out)
                    .unwrap();
            }
            out.unwrap()
        };
        let color = make_tex(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
            },
        );
        let depth = make_tex(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 0.5,
                        Stencil: 0,
                    },
                },
            },
        );
        let readback = {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_READBACK,
                ..Default::default()
            };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 1024,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: valid readback buffer description.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &rd,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut out,
                    )
                    .unwrap();
            }
            out.unwrap()
        };

        let run_draw = |min: f32, max: f32| -> u8 {
            let mut state = crate::draw::State::default();
            let first_list = host.new_list().unwrap();
            state.set_depth_bounds(&first_list, min, max);
            first_list.close();
            // Replay onto a second host list, exercising `State::replay`.
            let list = host.new_list().unwrap();
            state.replay(&list);
            let rtv = host.rtv(Some(&color), None);
            let dsv = host.dsv(&depth, None);
            let vp = D3D12_VIEWPORT {
                TopLeftX: 0.0,
                TopLeftY: 0.0,
                Width: 4.0,
                Height: 4.0,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };
            let rect = windows::Win32::Foundation::RECT {
                left: 0,
                top: 0,
                right: 4,
                bottom: 4,
            };
            // SAFETY: open command list, live resources and views.
            unsafe {
                list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                list.list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
                list.list.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
                list.list.RSSetViewports(&[vp]);
                list.list.RSSetScissorRects(&[rect]);
                list.list.SetGraphicsRootSignature(&root);
                list.list.SetPipelineState(&pso);
                list.list
                    .IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.list.DrawInstanced(3, 1, 0, 0);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: 4,
                                Height: 4,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&color),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.list.ResourceBarrier(&[crate::host::transition(
                    &color,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
            }
            list.close();
            host.execute(&[&list]);
            let mut ptr = std::ptr::null_mut();
            // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).unwrap();
                let pixel = *ptr.cast::<u8>();
                readback.Unmap(0, None);
                pixel
            }
        };

        assert_eq!(run_draw(0.6, 1.0), 0, "depth 0.5 outside [0.6, 1.0] must be rejected");
        assert_eq!(run_draw(0.4, 0.6), 255, "depth 0.5 inside [0.4, 0.6] must pass");
    }

    #[test]
    fn graphics_state_round_trips_all_fields() {
        let mut g = GraphicsState {
            sample_mask: 0x0f0f_a5a5,
            depth_bounds: true,
            ..Default::default()
        };
        g.blend.AlphaToCoverageEnable = true.into();
        g.blend.IndependentBlendEnable = true.into();
        g.blend.RenderTarget[3].BlendEnable = true.into();
        g.blend.RenderTarget[3].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        g.blend.RenderTarget[3].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 0x5;
        g.rasterizer.FillMode = D3D12_FILL_MODE_WIREFRAME;
        g.rasterizer.CullMode = D3D12_CULL_MODE_FRONT;
        g.rasterizer.FrontCounterClockwise = true.into();
        g.rasterizer.DepthBias = -7;
        g.rasterizer.DepthBiasClamp = 0.25;
        g.rasterizer.SlopeScaledDepthBias = -1.5;
        g.depth.StencilEnable = true.into();
        g.depth.StencilReadMask = 0x7f;
        g.depth.StencilWriteMask = 0x3f;
        g.depth.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
        g.depth.BackFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
        g.strip_cut = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
        g.targets.RTFormats[1] = DXGI_FORMAT_R16G16B16A16_FLOAT;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.samples = DXGI_SAMPLE_DESC { Count: 4, Quality: 1 };
        g.names = vec![
            CString::new("POSITION").unwrap(),
            CString::new("TEXCOORD").unwrap(),
        ];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32B32_FLOAT,
                InputSlot: n as u32 + 1,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 2,
            })
            .collect();

        let mut encoded = Vec::new();
        g.put(&mut encoded);
        let decoded = GraphicsState::get(&encoded).expect("valid encoded GraphicsState");
        assert_eq!(decoded.describe(), g.describe());
        assert!(GraphicsState::get(&encoded[..encoded.len() - 1]).is_none());
        let mut with_trailing = encoded.clone();
        with_trailing.push(0);
        assert!(GraphicsState::get(&with_trailing).is_none());
        assert!(GraphicsState::get(&encoded[..8]).is_none());
    }

    #[test]
    fn cull_none_parses_off_rectlist_all_and_overrides_rasterizer() {
        use crate::drawdebug::{CullNoneMode, RasterOverrides};
        use std::ffi::OsStr;
        assert_eq!(cull_none_mode_from(None), CullNoneMode::Off);
        assert_eq!(cull_none_mode_from(Some(OsStr::new(""))), CullNoneMode::Off);
        assert_eq!(cull_none_mode_from(Some(OsStr::new("0"))), CullNoneMode::Off);
        assert_eq!(
            cull_none_mode_from(Some(OsStr::new("rectlist"))),
            CullNoneMode::RectList
        );
        assert_eq!(cull_none_mode_from(Some(OsStr::new("1"))), CullNoneMode::All);
        assert_eq!(
            cull_none_mode_from(Some(OsStr::new("bogus"))),
            CullNoneMode::Off
        );

        let mut base = GraphicsState::default().rasterizer;
        base.FrontCounterClockwise = true.into();
        assert_eq!(base.CullMode, D3D12_CULL_MODE_BACK);

        let plain = rasterizer_for(
            base,
            RasterOverrides {
                disable_cull: false,
                flip_front_face: false,
            },
        );
        assert_eq!(plain.CullMode, D3D12_CULL_MODE_BACK);
        assert!(plain.FrontCounterClockwise.as_bool());

        let culled = rasterizer_for(
            base,
            RasterOverrides {
                disable_cull: true,
                flip_front_face: false,
            },
        );
        assert_eq!(culled.CullMode, D3D12_CULL_MODE_NONE);
        assert!(culled.FrontCounterClockwise.as_bool());

        let flipped = rasterizer_for(
            base,
            RasterOverrides {
                disable_cull: false,
                flip_front_face: true,
            },
        );
        assert_eq!(flipped.CullMode, D3D12_CULL_MODE_BACK);
        assert!(!flipped.FrontCounterClockwise.as_bool());

        let both = rasterizer_for(
            base,
            RasterOverrides {
                disable_cull: true,
                flip_front_face: true,
            },
        );
        assert_eq!(both.CullMode, D3D12_CULL_MODE_NONE);
        assert!(!both.FrontCounterClockwise.as_bool());
    }
}
