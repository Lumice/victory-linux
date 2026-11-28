# Lumice's victory-linux — GTA VI (retail Xbox build) on Linux/NVIDIA

A public fork of [`meeyao/victory-8gb-linux`](https://github.com/meeyao/victory-8gb-linux):
a VIctory-family D3D12 runtime that runs the **retail Xbox build of GTA VI** on
Linux through **Wine / GE-Proton 11-14 + vkd3d-proton** on NVIDIA GPUs. Tested on
an **RTX 5070 (12 GB)**; the 8 GB VRAM target means RTX 3070-class cards and up
should work.

**This repository contains no game files, dumps or screenshots.** The game is
read-only input at runtime; you need your own copy of the title. Licensed
**GPL-3.0**, same as upstream ([LICENSE](LICENSE)).

## Current state (2026-11-28)

Base: branch [`linux/3484a425-next8`](BRANCHES.md) @ `13c1bac4`, staged exe
`c001b5a86310`. Measured in retail trial run `ge-meeyao-next8-walk-r1`
(600 s, Series S, 1280×720 internal at `VICTORY_RENDER_SCALE=0.667`, patched
GE-Proton11-14 wineserver; see [BRANCHES.md](BRANCHES.md) for the evidence trail):

| | |
|---|---|
| Frame rate | **11.25 static / 11.17 moving true fps** (1% low 8.20 / 6.25) |
| Crashes | **0** (timeout end, no exceptions) |
| Milestones reached | Account Picker → intro movie → controllable player in the cell → leaves cell → corridor → Social Room (~580 s) |
| VRAM | peak 8,624 MiB (median 8,206) of 12,227 MiB |

See [BRANCHES.md](BRANCHES.md) for the full branch map (which branch is the
current base, integration candidates, experiments, retained checkpoints),
[OUR-FORK.md](OUR-FORK.md) for what this fork is and its base-and-patch policy,
and [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.

## Build

Offline toolchain (paths relative to the workspace root that contains this repo):

```sh
set -x PATH "$PWD/xcl-trial/offline-toolchain-cache/toolchain/bin" $PATH
set -x CARGO_HOME "$PWD/victory-trial/build/cargo-home"

# in this repo:
cargo build --offline --release --bin victory --target x86_64-pc-windows-gnu
# -> target/x86_64-pc-windows-gnu/release/victory.exe
# stage it with Microsoft d3dcompiler_47.dll 10.0.26100 (no DXC) into a bin dir
```

### Runtime files (sidecar DLLs)

A working runtime directory contains **exactly two files**:

| File | What it is |
|---|---|
| `victory.exe` | the runtime built above |
| `d3dcompiler_47.dll` | Microsoft's own x64 DLL (10.0.26100.9457, 4,669,440 bytes, sha256 `2e3526354dbcd9cf013f7b74...`), needed by the game for its HLSL compiles |

The runner mounts the whole directory read-only at `Z:\binx`
(`xcl-trial/run.py --ro-bind <exe.parent> /binx`), and the profile sets
`WINEDLLOVERRIDES=d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n`.

- `d3dcompiler_47.dll` is **not in this repository and must never be committed
  or redistributed here** — supply your own copy from a Windows install
  (`C:\Windows\System32\d3dcompiler_47.dll`).
- **No DXC is needed: do not place `dxcompiler.dll` or `dxil.dll` next to
  `victory.exe`.** The runtime translates GCN to DXIL itself (the
  `victory-shader` crate) and vkd3d-proton parses, validates and compiles DXIL
  on its own; nothing loads `dxil.dll` in any current run (zero mentions in
  the latest trial logs). No Streamline/FidelityFX DLLs and no Xalia either.
- The only other input is the retail game itself, mounted read-only — it is
  never part of this repo.

## Upstream README (2026-11-26, historical)

# VIctory on Linux — NVIDIA 8 GB, ready to run

A VIctory build tuned for **8 GB NVIDIA cards on Linux under Proton**, plus the
shader and layer fixes that took it from "audio and subtitles only" to the prison
cell actually rendering on an RTX 3070.

Based on [`soldsawn/victory-nvidia-8gb`](https://github.com/soldsawn/victory-nvidia-8gb)
(fxceless/victory-fork `ca8829f`) with its 8 GB preset — a 1080p resolution cap,
mip dropping, and the async/copy switches — plus the fixes below.

**This repository contains no game files.** You need your own copy of the title.

## State (2026-11-26)

| | |
|---|---|
| Prologue / prison cell | renders: cell, window light, textures, HUD, subtitles, body |
| Frame rate | ~2 fps (≈530 ms) at 1920×1080 on an RTX 3070, 3700X |
| VRAM | 4.9 of 8 GB |
| Head/face | renders: head, hair, skin and the face texture were verified in run `1126-060846` (patch 8); a rectangular shirt texture patch remains |
| Driver | no NVRM / device loss in a normal run |

Measured frame (5,728 draws): preparing 229 ms (copies 64 ms/104 MB, textures
5 ms), GPU 75 ms, copy-back 149 ms/35 MB. The layer's copies, not the GPU, are
the limit.

## Requirements

- x86-64 Linux with an NVIDIA GPU (8 GB tested; more is better)
- Rust + [`cargo-xwin`](https://github.com/rust-cross/cargo-xwin):
  `rustup target add x86_64-pc-windows-msvc && cargo install cargo-xwin`
- Proton (tested with **Proton Experimental**; any Proton with
  `files/bin/wine`, `files/lib/wine/vkd3d-proton` and `files/lib/wine/dxvk`)
- Microsoft's `dxcompiler.dll` and `dxil.dll` (Windows SDK / any game that
  ships them). **Required:** Wine's compiler cannot build the indirect-argument
  clamp, and without it every indirect draw is dropped (no 3D).

## Quick start

```sh
git clone https://github.com/meeyao/victory-8gb-linux.git
cd victory-8gb-linux

# once: build, create the Wine prefix, install Proton's vkd3d/DXVK DLLs
./scripts/setup-linux.sh \
  --proton "$HOME/.local/share/Steam/steamapps/common/Proton - Experimental" \
  --dxc /path/to/folder/with/dxcompiler.dll

# every time
./scripts/run-linux.sh --game "/path/to/game_scarlett_master.exe"
```

The first launch translates shaders as it loads and takes several minutes.
Later launches reuse the cache.

`setup-linux.sh` options: `--proton DIR`, `--dxc DIR`, `--prefix DIR`
(default `~/.local/share/victory-8gb/prefix`). The same three can be set with
`PROTON_DIR`, `VICTORY_DXC_DIR`, `VICTORY_PREFIX`.

## What the run script sets

The 8 GB preset from the upstream launcher, unchanged:

```
VICTORY_RESOLUTION=1920x1080      # cap the 4K ladder
VICTORY_TEXTURE_DROP_MIPS=2      # keeps textures in 8 GB
VICTORY_ASYNC_SUBMIT=1  VICTORY_QUEUE2=1  VICTORY_INDIRECT_WINDOW=1
VICTORY_INDIRECT_WINDOW_DRAWS=1  VICTORY_INDIRECT_GATHER=1
VICTORY_CLAMP_WAITS=0  VICTORY_JOIN_PARTS=1  VICTORY_BACK_OWN_VIEW=1
VICTORY_GUARD_HOLES_FRAME=1  VICTORY_HEAP_WORKER=1  VICTORY_ALIAS_ONCE=1
VICTORY_TEXTURE_NO_WAIT=1  VICTORY_COPY_PLAIN=1  VICTORY_SKIP_WC_COMPARE=1
VICTORY_WIDE_TEXTURES=1  VICTORY_DISK_CORES=slow  VICTORY_XMEM_PERSISTENT_VIEW=1
VICTORY_CULL_NONE=1       # the head/hair fix (patch 8); 0 brings the blank head back
VKD3D_SHADER_CACHE_PATH=$HOME/.cache/victory-vkd3d  # vkd3d's cache, kept across boots
```

plus the Linux runtime settings `VKD3D_CONFIG=descriptor_heap` and
`VKD3D_DISABLE_EXTENSIONS=VK_NV_raw_access_chains`.

Override anything by exporting it before `run-linux.sh`; the script does not
clobber variables you set.

## The fixes in this tree

See [`docs/PATCHES.md`](docs/PATCHES.md). In short:

1. **DXC clamp fallback** — Wine's `d3dcompiler_47` rejects the indirect-argument
   clamp (`InterlockedAdd`/`InterlockedOr` on `RWByteAddressBuffer`, `E5005`).
   The clamp now compiles with DXC from `dxcompiler.dll`. Without it:
   `dropped 3790/frame: indirect kind 10: not bounded (no clamp)`.
2. **Quad reads include helper lanes** — a derivative taken by hand at a
   triangle's edge was the whole value; edges showed as lines on skin, glass
   and car paint (belobug `094ea1a`). A helper lane's `v_readfirstlane` also
   reads its own value now (Neptune_VI `aee44cd`).
3. **Mesh expanded-primitive indices masked to 9 bits** — GFX10 packs three
   9-bit vertex indices; bit 9/19/29 are edge flags, not index bits
   (zm0kiemedia/Neptune_VI `afbfcb5`).
4. **Card-compare shader compiles with DXC** — Wine rejects its `Load4`; without
   it every frame snapshotted ~850 MB of title memory (copy-back 35 MB/frame).
   With it: ~2.3 MB/frame.
5. **Typed buffer views use the shader's float format** — integer-format views
   converted the bits a shader stored (meshlet culling's packed list).
6. **`v_div_fixup_f32` NaN/sign priority** — `0 / x` and `x / Inf` stay qNaN,
   not signed zero (Neptune_VI `6ad18d6`).
7. **Signature rows share one interpolation mode** — an integer element or
   `SV_IsFrontFace` makes its row `constant`; unread siblings take the used
   element's mode.
8. **Draw both faces** — character head/hair meshes are wound opposite to the
   world's and were culled away. `VICTORY_CULL_NONE=1` restores the head and
   hair; `0` brings the blank head back. Verified: skin, hair, beard and face
   render in run `1126-060846`.
9. **Host pipelines are kept** — `CreatePipelineLibrary` was given a dangling
   pointer for an empty blob (`E_INVALIDARG`), so no library was ever made and
   ~2,168 pipelines were remade each boot. With a null blob the library is
   written, 2,190 early keys prewarm pipelines during loading, and
   `VKD3D_SHADER_CACHE_PATH` keeps vkd3d's cache across runs
   (viyourmom fork `69cca8a`).
10. **CBV size capped before rounding** — a size within 255 of `u32::MAX`
    overflowed to 0 in release, making a zero-byte view (fxceless `a183ea2`;
    tests included).
11. **Small buffers fold into their window copy** — one copy instead of two,
    removing the card-drain waits between them (viyourmom `a540bb8`; Neptune
    measured 179.2 → 160.1 ms a frame).

## Troubleshooting

### A black window, or a world that never appears

The usual cause is the prefix missing Proton's `vkd3d-proton` and DXVK DLLs;
`setup-linux.sh` copies them. Check the run log for
`no host view heaps hold ...` or a device-removed line before anything else.

### Rectangular patches of another surface over skin, hair or clothes

That is the **DXC fallback** drawing the indirect clamp, not missing textures
(reported against issue #1 and reproduced on a clean prefix). It has nothing to
do with textures: the patches stay put while the camera holds still.

Use Microsoft's compiler instead of DXC:

1. Copy Microsoft's x64 `d3dcompiler_47.dll` into `$PREFIX/drive_c/windows/system32/`.
   Use **build 10.0.26100** (4,346,120 bytes, from a Windows 11 24H2 install). Wine's
   built-in one and the older 6.3.9600 build (winetricks) refuse some helper shaders
   (`cs_5_1`, `InterlockedMax`), and then the indirect draws are dropped and the
   screen is mostly black.
2. Keep `d3dcompiler_47=n` in `WINEDLLOVERRIDES` — `run-linux.sh` sets it.
3. **Remove `dxcompiler.dll` and `dxil.dll` from beside `victory.exe`.** While
   they are there the clamp falls back to DXC and the patches come back.

With Microsoft's compiler in place, no shader is built by DXC, the clamp and the
card-compare both build through `D3DCompile` as on Windows, and no indirect
execution is dropped. The report also found `vcruntime140_1.dll` and
`msvcp140.dll` worth copying by hand: winetricks' `vcrun2022` installs
`vcruntime140` and `concrt140` but not those two.

Set `MESA_SHADER_CACHE_MAX_SIZE=16G` on Mesa drivers: the default 1 GB cache is
evicted each boot and your shaders are translated again.

## Findings

[`docs/FINDINGS.md`](docs/FINDINGS.md) records the measurements, why the
earlier builds showed only UI/audio, which forks do what, and the crash rules
(no SIGKILL; a driver NVRM assert ends the boot).

## Credits and license

GPL-3.0-or-later, as upstream. Built on
[VIctory](https://github.com/Marvisak/VIctory),
[fxceless/victory-fork](https://github.com/fxceless/victory-fork),
[soldsawn/victory-nvidia-8gb](https://github.com/soldsawn/victory-nvidia-8gb),
[Neptune_VI](https://github.com/zm0kiemedia/Neptune_VI),
[victory-giga-fork](https://gitlab.com/byartesao/victory-giga-fork) and
[viyourmom/victory-8gb-linux-lowram](https://github.com/viyourmom/victory-8gb-linux-lowram)
(the empty-pipeline-library fix and the libvkd3d setup fix). No game
data, no binaries from the game.
