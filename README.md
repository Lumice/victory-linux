# victory-linux: GTA VI (retail Xbox build) on Linux and NVIDIA

This is a fork of `meeyao/victory-8gb-linux` (no longer public on GitHub as
of 2026-11-28; this repository keeps its history up to `3484a425`).
It is a VIctory-family runtime that runs the retail Xbox build of GTA VI on
Linux through Wine/GE-Proton and vkd3d-proton on NVIDIA GPUs. It is tested on
an RTX 5070 (12 GB), and that is the target: the aim is the best picture and
frame rate a 12 GB card allows. Fitting in 8 GB of VRAM is no longer the goal,
but an 8 GB-friendly preset stays available as an option (see
[Settings](#settings)). Only the 5070 has been tested.

> **Disclaimer.** This is an unofficial project. It is not affiliated with or
> endorsed by Rockstar Games, Take-Two Interactive or Microsoft. You need your
> own legally obtained copy of the game. This repository contains no game
> files, dumps or screenshots, and none are provided anywhere.

Licensed GPL-3.0, the same as upstream ([LICENSE](LICENSE)).

## Current state (2026-11-30)

Branch to build: `main`, the default branch. It always points at the current
recommended build, now [`linux/3484a425-next16`](BRANCHES.md).
next16 is next15 plus less waiting in the per-frame refresh of game memory
kept on the card, on in both presets, and an opt-in port of DLSS, DLSS Frame
Generation and Reflex, off in both presets:

- A written 4 KiB part whose hash matches the card's copy is left without
  reading the copy (`VICTORY_REFRESH_PREFILTER=1`).
- Our own writes into game memory are noted by the 4 KiB parts they write
  instead of whole 64 KiB pages (`VICTORY_OWN_PART_NOTES=1`).
- Each submission asks about the game memory it reads once, in one hold;
  the refreshes after it are answered under a shared lock instead of every
  thread waiting on one journal lock (`VICTORY_JOURNAL_SPLIT=1`).
- DLSS Super Resolution, DLSS Frame Generation 2x and Reflex, ported from
  victory-nvidia (see [DLSS and Frame Generation](#dlss-and-frame-generation)).
  Off by default; you supply NVIDIA's DLLs yourself.

next15 had added the open-world picture fixes (the game's own daylight
outdoors, partly loaded textures drawn from their loaded mips, more VRAM
for textures), the exact wave64 fold (no hair mosaic) and three per-frame
cuts; see [BRANCHES.md](BRANCHES.md).

The 12 GB numbers below come from a local run with exactly these switches
(420 s, Series S, RTX 5070 12 GB, patched GE-Proton11-14 wineserver); the
8 GB column is still next14's. Run ids are the maintainer's local test-run
ids; the logs are not part of this repo.

| | 12 GB preset (recommended) | 8 GB preset |
|---|---|---|
| Internal resolution | 1920×1080 (`VICTORY_RENDER_SCALE=1.0` + pool patches) | 1280×720 (`VICTORY_RENDER_SCALE=0.667` + pool patches) |
| Frame rate | 18.95 fps standing, 17.15 looking around (1% low 11.25 / 5.70) | 16.58 fps standing, 15.19 walking (1% low 13.39 / 5.57), next14 |
| VRAM | peak 10,007 MiB of 12,227 | peak 8,082 MiB of 12,227, next14 |
| Test run | `ge-meeyao-refreshpre5-q12-b1` | `ge-meeyao-pqfix-walk-r1` |

The 12 GB run ended at its time limit with 0 crashes and no frame over
250 ms. Against the same build with the three switches off it is +6.7 %
standing and +18.7 % moving; part of the moving gain may be scene variance.
The card is not the limit: the frame is bound by our CPU-side work and
syncing. What is still wrong in the picture is under
[Known issues](#known-issues).

## Requirements

- x86-64 Linux with an NVIDIA GPU and a current proprietary driver.
- [GE-Proton](https://github.com/GloriousEggroll/proton-ge-custom) 11-14
  (the tested version). Other Proton builds that ship vkd3d-proton may work.
- Rust through [rustup](https://rustup.rs). The toolchain version comes from
  [rust-toolchain.toml](rust-toolchain.toml).
- A mingw-w64 cross compiler for x86-64 Windows.
- Microsoft's x64 `d3dcompiler_47.dll`, build 10.0.26100.9457, from your
  own Windows installation (`C:\Windows\System32\d3dcompiler_47.dll`).
  The tested file is 4,669,440 bytes with sha256
  `2e3526354dbcd9cf013f7b741c549df2170fe6af607628442216a21e7d584883`.
  It is not in this repository and must never be committed here.
- Your own copy of the game (the folder that contains
  `game_scarlett_master.exe`). The runtime only reads it.

You do not need DXC: do not put `dxcompiler.dll` or `dxil.dll` next to
`victory.exe`. The runtime translates the console shaders to DXIL itself and
vkd3d-proton compiles them.

## Build

Install the cross linker. Package names by distribution:

| Distribution | Package |
|---|---|
| Debian, Ubuntu | `gcc-mingw-w64-x86-64` |
| Arch | `mingw-w64-gcc` |
| Fedora | `mingw64-gcc` |
| openSUSE | `mingw64-cross-gcc` |

Then, from a fresh clone:

```sh
git clone https://github.com/Lumice/victory-linux.git
cd victory-linux
rustup toolchain install        # the version in rust-toolchain.toml
rustup target add x86_64-pc-windows-gnu
cargo build --release --bin victory --target x86_64-pc-windows-gnu
```

The result is `target/x86_64-pc-windows-gnu/release/victory.exe`. Make a
runtime folder that holds exactly two files: `victory.exe` and your
`d3dcompiler_47.dll`.

```sh
mkdir -p "$HOME/victory-bin"
cp target/x86_64-pc-windows-gnu/release/victory.exe "$HOME/victory-bin/"
cp /path/to/your/d3dcompiler_47.dll "$HOME/victory-bin/"
```

## Run

The upstream scripts `scripts/setup-linux.sh` and `scripts/run-linux.sh` do
not match this branch. They build with `cargo-xwin` for the MSVC target, look
for the exe in `target/x86_64-pc-windows-msvc/`, always set
`VICTORY_RESOLUTION=1920x1080` (which drew the picture into the top-left
quarter in our tests), cannot pass `--console series-s`, and do not set this
branch's switches. Use the steps below instead.

Launch through Proton's own `proton` script with a separate prefix. On first
use Proton creates the prefix and installs vkd3d-proton and DXVK into it. The
maintainer's test harness also launches through the `proton` script, but
inside a sandbox; these exact commands have not been tested in this form.

```sh
PROTON="$HOME/.steam/root/compatibilitytools.d/GE-Proton11-14"
GAME="/path/to/game/game_scarlett_master.exe"

mkdir -p "$HOME/.local/share/victory/compat"
export STEAM_COMPAT_DATA_PATH="$HOME/.local/share/victory/compat"
export STEAM_COMPAT_CLIENT_INSTALL_PATH="$HOME/.steam/steam"

set -a
. ./scripts/next16-env.sh       # 12 GB preset; next16-env-8gb.sh for smaller cards
set +a

"$PROTON/proton" run "$HOME/victory-bin/victory.exe" \
  run "Z:$(printf '%s' "$GAME" | tr / '\\')" --execute --console series-s
```

The first launch translates shaders while it loads and can take several
minutes. Later launches reuse the cache.

### Settings

There are two presets. Source one of them from the repository root, as in
the example above:

| Script | For | Internal resolution |
|---|---|---|
| [scripts/next16-env.sh](scripts/next16-env.sh) | 12 GB cards (recommended) | 1920×1080 |
| [scripts/next16-env-8gb.sh](scripts/next16-env-8gb.sh) | cards with less VRAM | 1280×720 |

They hold the runtime switches used for the measurements above, without the
maintainer's diagnostics. The 8 GB script reads the 12 GB one and then
changes only the resolution; both keep the pool patches on. The switches you are most
likely to change:

| Variable | Meaning |
|---|---|
| `WINEDLLOVERRIDES=d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n` | Use vkd3d-proton, DXVK and Microsoft's `d3dcompiler_47.dll` instead of Wine's built-in DLLs. |
| `VKD3D_CONFIG=descriptor_heap,pipeline_library_app_cache` | vkd3d-proton options the runtime needs; the second keeps pipelines across runs. |
| `VKD3D_DISABLE_EXTENSIONS=VK_NV_raw_access_chains` | Turns off one NVIDIA Vulkan extension in vkd3d-proton, as upstream does. |
| `VICTORY_RENDER_SCALE` | Internal 3D resolution as a fraction of the output: 1.0 is 1920×1080 on Series S (12 GB preset), 0.667 is 1280×720 (8 GB preset). |
| `VICTORY_TITLE_POOL_PATCH=1`, `VICTORY_SERIES_S_POOL2_MB=2048`, `VICTORY_SERIES_S_RT_PAGES=11360` | Enlarge two of the game's fixed Series S memory pools so that render scale 1.0 fits. Without them, 1.0 stops when a pool runs out. Both presets keep them on: at 0.667 the unpatched Series S pool is about 96 % full and some boots crashed. They did not raise measured VRAM. |
| `VICTORY_TEXTURE_DROP_MIPS=2` | Drops the two largest mip levels to save VRAM. Both presets use 2; 0 (full-size textures) has not been measured yet. |
| `VICTORY_NO_WATCHDOG=1` | Turns off the game's 30-second GPU watchdog, which fires during slow loading. |
| `VICTORY_PRESENT_QUEUE=1` | Presents from a queue of its own so the game's submissions do not wait behind Present. Set it to 0 if you see stale or torn frames. |
| `VICTORY_CARD_WINDOWS_MB=1280`, `VICTORY_CARD_WINDOWS_PLAIN_MB=768` | VRAM for windows of game memory kept on the card. Raising them takes room from textures: next14's 2048 left distant ground black in the open world. |
| `VICTORY_WAVE_FOLDED=1` | Runs console wave64 compute programs exactly on 32-lane host waves. Set it to 0 if a compute effect looks wrong; hair then shows as a mosaic. |
| `VICTORY_REFRESH_PREFILTER=1`, `VICTORY_OWN_PART_NOTES=1`, `VICTORY_JOURNAL_SPLIT=1` | Less reading and waiting when game memory kept on the card is refreshed each frame. All three are exact: they leave out only work whose result is known. |

`--console series-s` makes the game see an Xbox Series S. All measurements
above use it. Without the flag the game sees a Series X.

### VRAM

The 12 GB preset peaked at 9,533 MiB and left at least 2.2 GiB free on a
12 GB card. The 8 GB preset peaked at 8,759 MiB, so a real 8 GB card is
not guaranteed to fit; it is the smaller of the two, not a tested 8 GB
setup. Only the RTX 5070 has been tested.

### Fullscreen, mouse and controls

Fullscreen and the mouse are off by default. Add these to your environment
(or to a copy of the preset script) to turn them on:

| Variable | Meaning |
|---|---|
| `VICTORY_FULLSCREEN=1` | Borderless fullscreen on the monitor the window opens on. The game keeps its own frame size and the picture is stretched to the screen. **Alt+Enter** switches between fullscreen and a window. |
| `VICTORY_MOUSE=1` | Mouse look and the PC keyboard layout (below). Click into the picture to capture the pointer; hold **Alt** or switch to another window to let it go. That first click is not passed to the game. |
| `VICTORY_MOUSE_WARP=0` | Read mouse moves without putting the pointer back in the middle of the window each time. Use it when the game runs on a nested X server (for example Xephyr), where a pointer put back jumps out again and every move reads as a large one. The pointer is then not held inside the window, so turning stops at the screen's edge: use it together with `VICTORY_FULLSCREEN=1`. |
| `VICTORY_MOUSE_SENS=1` | Mouse look speed; 2 turns twice as fast. |
| `VICTORY_MOUSE_INVERT=1` | Inverts up and down. |
| `VICTORY_MOUSE_DEADZONE=0.2` | Where the stand-in stick starts (0 to 0.9), so that even a slow mouse move turns the camera; the game ignores a stick pushed less. |

An Xbox-compatible gamepad works as usual (through XInput). Without one,
the keyboard drives a stand-in gamepad. The table lists the gamepad input
each key gives; what that input does depends on the game's own controls.

| Gamepad input | Classic layout (default) | PC layout (`VICTORY_MOUSE=1`) |
|---|---|---|
| Left stick (move) | W A S D | W A S D |
| Right stick (camera) | I J K L | Mouse |
| Left trigger | Z | Right mouse button |
| Right trigger | C | Left mouse button |
| A | Enter | Enter, left Shift |
| B | Backspace | Backspace, R |
| X | X | Space |
| Y | Y | F |
| Left bumper | Q | Tab |
| Right bumper | E | Q |
| Left stick click | F | left Ctrl |
| Right stick click | H | C, right Ctrl, middle mouse button |
| D-pad | arrow keys | arrow keys (E is also right) |
| Menu | Esc | Esc |
| View | Tab | V |

In the PC layout, **Caps Lock** turns the driving keys on and off, because
the runtime cannot tell when you are in a vehicle: W and S become the right
and left trigger (accelerate and brake) and Space becomes the right bumper
(handbrake). Press it again on foot.

### DLSS and Frame Generation

next16 carries a port of victory-nvidia's DLSS Super Resolution, DLSS Frame
Generation and Reflex ([docs/dlss.md](docs/dlss.md)). It is off in both
presets. With it off, no NVIDIA library is loaded. It is not part of the
measurements above.

The NVIDIA Streamline and DLSS DLLs are **not** in this repository and must
never be committed to it. Download them yourself from NVIDIA's official
Streamline release on GitHub (tested: Streamline 2.14.16 with DLSS
310.9.16), and put `sl.interposer.dll`, its plugins and the `nvngx_dlss*.dll`
files in one folder. The runtime checks their signatures before it loads
them and never downloads anything.

To turn it on, add these to the preset's settings:

| Variable | Meaning |
|---|---|
| `WINEDLLOVERRIDES=d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n;nvapi64=n` | Also use dxvk-nvapi, which DLSS and Reflex need. |
| `VICTORY_STREAMLINE_DIR` | The folder with the Streamline and DLSS DLLs, as a Windows path (for example `Z:\home\you\streamline\bin\x64`). |
| `VICTORY_DLSS=1`, `VICTORY_DLSS_MODE=quality` | DLSS Super Resolution. The game then renders through its own FidelityFX path at the mode's scale (1280×720 for a 1920×1080 output) and `VICTORY_RENDER_SCALE` is not used. |
| `VICTORY_FRAMEGEN=1`, `VICTORY_FRAMEGEN_X=2` | DLSS Frame Generation, one generated frame for each rendered one. Reflex is on while it is on. |
| `VICTORY_TEXTURE_ROOM_PERCENT=86` | Leaves VRAM for DLSS and frame generation (about 0.5-1.0 GB at 1080p). |

In one local test (`ge-meeyao-dlssfg-walk-r1`, on the port before next16)
DLSS upscaled every frame, frame generation showed about 33 fps from
16.4 rendered, and the picture was sharper than the stretched one. Frame
generation is poor below about 25 rendered fps, and DLSS upscaling gains
little while the frame is CPU-bound.

### Optional: patched wineserver

A GE-Proton11-14 wineserver rebuilt with GE's patch 0078 (RB-tree views)
raised walking fps from 8.25 to 11.96 in one of our tests and removed the
long frames. It is optional. Stock GE-Proton11-14 works, but walking is
slower.

## Known issues

- About 17-19 fps on an RTX 5070 at native 1920×1080. The frame is bound
  by our CPU-side work (copying and syncing the game's memory with the
  card), not by the card.
- The frame rate drops for a moment when the camera turns fast or the player
  enters a new area (1% lows of about 5 fps while walking).
- Ray tracing is off. The game's ray-traced passes are skipped
  (`VICTORY_BVH_NO_HIT=1` and the deny list in the presets); a port of
  upstream's ray tracing is included but switched off while it is work in
  progress.
- In our fullscreen test runs the frame rate was lower (about 11 fps). The
  test harness runs the game on a nested display and captures every frame,
  which may cause it; this is not yet confirmed on a normal desktop.
- Rarely, a race inside the game crashes it during the prologue, at the first
  3D frame (~70 s). Start again if it happens.
- For cards with less than 12 GB, use the 8 GB preset; it is not confirmed
  to fit in 8 GB.
- Early boot crashes (a race in the game's job system, about one boot in
  five before) are much rarer with per-page remapping
  (`VICTORY_REMAP_COALESCE=0`, now in both presets): 0 of 21 test
  boots crashed. If one still happens, start again.
- Outdoor ground flickers (in the prison yard, outside the diner window and
  in the open world). The cause is in this runtime or its shader
  translation (the same build flickers on native Windows D3D12, while
  victory-nvidia on the same Linux setup does not); it is still unknown.
- Clear-sky blocks show inside clouds in daylight.
- Boat hulls get white blotches because the ray-tracing resolve passes are
  skipped (`scripts/deny-raytracing-resolve.txt`).
- Boats float with `VICTORY_TEXTURE_BACK=1`, now in both presets. Without
  it, the first boat mission fails because the boat sinks.

## More documentation

- [BRANCHES.md](BRANCHES.md): every branch and its test result.
- [OUR-FORK.md](OUR-FORK.md): what this fork is and how it tracks upstream.
- [CONTRIBUTING.md](CONTRIBUTING.md): bug reports and pull requests.
- [docs/PATCHES.md](docs/PATCHES.md) and [docs/FINDINGS.md](docs/FINDINGS.md):
  the upstream fixes and measurements.
- [docs/asset-policy.md](docs/asset-policy.md): what may never be committed.
- [docs/UPSTREAM-README.md](docs/UPSTREAM-README.md): upstream's README as of
  `3484a425`, unchanged. Its relative links point at the repository root.

## Credits

This fork builds on, in order:
meeyao/victory-8gb-linux (no longer public),
[soldsawn/victory-nvidia-8gb](https://github.com/soldsawn/victory-nvidia-8gb),
[fxceless/victory-fork](https://github.com/fxceless/victory-fork) and
[VIctory](https://github.com/Marvisak/VIctory).
It also carries fixes from
[Neptune_VI](https://github.com/zm0kiemedia/Neptune_VI),
[victory-giga-fork](https://gitlab.com/byartesao/victory-giga-fork),
[viyourmom/victory-8gb-linux-lowram](https://github.com/viyourmom/victory-8gb-linux-lowram),
belobug, RAZDA4A-XEN and TuxBox (see [docs/PATCHES.md](docs/PATCHES.md) and
[BRANCHES.md](BRANCHES.md)). Thanks to everyone who worked on them.
