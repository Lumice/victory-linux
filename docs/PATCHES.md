# Patches in this tree

Base: `soldsawn/victory-nvidia-8gb` @ `7b7b952` (fxceless/victory-fork
`ca8829f`). Seven changes on top, each small and independent.

## 1. The indirect-argument clamp compiles with DXC (required for any 3D)

**Files:** `crates/victory-gpu/Cargo.toml`, `crates/victory-gpu/src/indirect.rs`

Wine's `d3dcompiler_47` rejects the clamp's `InterlockedAdd` / `InterlockedOr`
on `RWByteAddressBuffer`:

```
argument clamp: clamp:139:10: E5005: Method 'InterlockedOr' is not defined on type 'RWByteAddressBuffer'.
```

With no clamp, `victory-gpu` refuses indirect execution:

```
dropped 3790.5/frame: indirect kind 10: not bounded (no clamp, ...)
dropped  964.5/frame: indirect kind 2
dropped  262.0/frame: indirect kind 0
dropped   97.0/frame: indirect kind 1
```

That leaves menus, subtitles and audio — and no 3D. The fix adds a
`dxc_compile(source)` helper (DXC loaded from `dxcompiler.dll` beside the exe,
`cs_6_0`) and falls back to it when `D3DCompile` fails. `setup-linux.sh` copies
`dxcompiler.dll`/`dxil.dll` next to `victory.exe`; without them the fallback
reports `Module not found (0x8007007E)` and the clamp is still lost.

Ported from the same fix used in `rorodev6/victory`; the DXC compile helper is
from VIctory's own tree.

## 2. A pixel's quad is read through quad reads, helper lanes included

**File:** `crates/victory-shader/src/emit/lower.rs` (~40 lines)

At a triangle's edge the quad's other pixels are helper lanes; a read lane
gives 0 from them, so a derivative taken by hand was the whole value and the
edges showed as lines on skin, glass and car paint. Adds `helpers_read(quad)`
(pixel shaders always include helpers) and uses it wherever the old code only
used quad reads for mesh pipelines. Also ports `helper_reads_own`: a helper
lane's `v_readfirstlane` takes its own value, so a waterfall loop no longer
runs to its limit in helper lanes with a bogus descriptor.

Source: belobug `094ea1a`, also in `byartesao/victory-giga-fork`; helper-lane
read from Neptune_VI `aee44cd`/`0601955`.

## 3. Mesh expanded-primitive vertex indices masked to 9 bits

**File:** `crates/victory-shader/src/emit/lower.rs` (4 lines)

GFX10 `exp prim` packs three 9-bit vertex indices at bits 0..9, 10..19, 20..29.
Bits 9, 19 and 29 are edge flags; masking with `0x3FF` treated them as index
bits and fed wrong vertices to mesh pipelines (head/face are mesh draws).

Source: `zm0kiemedia/Neptune_VI` `afbfcb5`.

## 4. The card-compare shader compiles with DXC too

**Files:** `crates/victory-gpu/src/host.rs`, `crates/victory-gpu/src/indirect.rs`

The GPU-side compare that gates copy-back is compiled with `D3DCompile` for the
same reason as the clamp, and Wine's `d3dcompiler_47` rejects it:

```
card compare: E5005: Method 'Load4' is not defined on type 'RWByteAddressBuffer'
```

Without it the compare never initialised and the CPU snapshotted title memory
every frame (~850 MB; copy-back backlog 35 MB/frame). With the DXC fallback the
copy-back dropped to ~2.3 MB/frame and the scene settled at ~2 fps.

## 5. Typed buffer views use the format the shader declares

**File:** `crates/victory-gpu/src/descriptor/host.rs` (~20 lines)

Translated shaders declare typed buffer loads/stores as 32-bit float. A view in
an `R32_*INT` format converts values, so a store of an integer's bits as a float
wrote the integer the float rounds to (zero for most). The view now uses the
float format of the same width, so bits move unchanged (meshlet culling appends
packed meshlet numbers through an `R32_UINT` list).

## 6. `v_div_fixup_f32` keeps qNaN below `make_zero`

**File:** `crates/victory-shader/src/emit/lower.rs`

The old select order turned `0 / x` and `x / Inf` (qNaN from
`v_div_scale_f32` / `v_fma_f32(-Inf, 0, 1)`) into signed zero. The selects now
follow the ISA priority: NaNs, invalid 0/0 and Inf/Inf, Inf/0 and 0/Inf, then
signed zero, then the quotient (overflow to signed Inf). Ported from
Neptune_VI `6ad18d6`.

## 7. Signature rows share one interpolation mode

**File:** `crates/victory-shader/src/emit/shader.rs` (~70 lines, with a test)

DXIL requires every element packed into a signature row to declare the same
interpolation mode. One integer or `SV_IsFrontFace` element forces the row to
`constant`; otherwise a used element's mode wins over unread siblings in the
same row. Without this, a row mixing modes is rejected or misread.

## 8. Draw both faces: the missing head and hair

**Files:** `crates/victory-gpu/src/pipeline/host.rs`, `scripts/run-linux.sh`

The body, arms, hands, eyes and teeth drew; every character's head and hair
were absent. With `VICTORY_CULL_NONE=1` the head, profile and hair render on the
same save and scene, so the character meshes are wound the opposite way to the
world's. Drawing both faces restores them; the scene (walls, railing, plants,
HUD) was checked and looks right. Backfaces cost fill time; on this card the
GPU is not the limit. `VICTORY_CULL_NONE=0` restores the title's culling and the
head disappears again.

Not yet proven: the face **texture** under good light. Every view so far is
backlit, so the head is a silhouette; the geometry is fixed, the shading is
still to be checked.

## 9. Host pipelines are kept across runs (the empty-library blob)

**Files:** `crates/victory-gpu/src/pipeline/library.rs`, `scripts/run-linux.sh`,
`scripts/setup-linux.sh`

The safe `CreatePipelineLibrary` wrapper passes `[].as_ptr()` — a dangling
`0x1` — for an empty blob; the device answers `E_INVALIDARG` for a non-null
blob of length 0, so the empty library was never made, `host-pipelines.bin` was
never written, and every start remade all ~2,168 pipelines. The vtable is now
called directly with a real null blob (from
`viyourmom/victory-8gb-linux-lowram` `69cca8a`).

With it, `host-pipelines.bin` is written, the early list is 2,190 keys, and
1,926 pipelines start during loading instead of on first draw. `run-linux.sh`
also points `VKD3D_SHADER_CACHE_PATH` at a persistent cache, so vkd3d-proton's
shader/pipeline cache survives a boot. `setup-linux.sh` copies vkd3d-proton's
`libvkd3d-*` DLLs beside `d3d12.dll` for a fresh prefix.

## 10. Constant buffer views: the cap before the rounding

**File:** `crates/victory-gpu/src/descriptor/host.rs`

`size.next_multiple_of(256)` on a size within 255 of `u32::MAX` overflows: 0 in
a release build, so a zero-byte CBV was made with no line said. The cap now
comes before the rounding, with the three cases as tests (fxceless `a183ea2`).

## 11. Small buffers fold into their window copy

**File:** `crates/victory-gpu/src/shadow.rs`, `VICTORY_FOLD_BUFFERS` (on unless
`0`)

A buffer that fits one window takes the window the title's memory around it is
already copied into instead of a second copy of the same bytes. Two copies of
one range made every submission that refreshed one while a flight's shaders
wrote the other wait for the card to drain. Ported from
`viyourmom/victory-8gb-linux-lowram` `a540bb8` (from Neptune, where the world
measured 179.2 → 160.1 ms a frame and settles 4.5 → 1.0); not yet A/B'd here.

## Not yet applied (known candidates)

- `da1f7e9` (fxceless): textures picked by index looked at again after upload —
  soldsawn already carries this feature (`233a65f`).
- victory-giga: blend-shape skinning and hair programs (named in its README,
  no single commit identified).
- `viyourmom/victory-8gb-linux-lowram` `69cca8a`: DXC retry for the root signature and the depth plane
  (we ported the card-compare fallback already), RAM-pressure idle thresholds,
  and an abort-to-log handler. The depth-plane retry is worth trying if depth
  or shadow passes still go missing under Wine.
