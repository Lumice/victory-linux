# Patches in this tree

Base: `soldsawn/victory-nvidia-8gb` @ `7b7b952` (fxceless/victory-fork
`ca8829f`). Eight changes on top, each small and independent.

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

## 8. Textures wait for title memory to hold still (the missing head)

**File:** `crates/victory-gpu/src/texture.rs` (default flipped)

`VICTORY_TEXTURE_NO_WAIT` let a refresh read through the kernel while the
runtime was remapping. If a page was not there, the texture was left for its
next refresh — and while the world streams that page may never be there. The
head's material kept a blank texture and its alpha test discarded every
fragment; the same save draws the character's head with the wait. The wait is
now the default (Neptune's tree has the same default off); `=1` still turns the
old behavior on for speed.

## Not yet applied (known candidates for the open head/face defect)

- `da1f7e9` (fxceless): textures picked by index looked at again after upload —
  soldsawn already carries this feature (`233a65f`).
- victory-giga: blend-shape skinning and hair programs (named in its README,
  no single commit identified).
