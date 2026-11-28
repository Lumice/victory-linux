# victory-8gb-linux-fork: GTA VI (retail Xbox build) on Linux and NVIDIA

This is a fork of [`meeyao/victory-8gb-linux`](https://github.com/meeyao/victory-8gb-linux).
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

## Current state (2026-11-28)

Branch to build: `main`, the default branch. It always points at the current
recommended build, now [`linux/3484a425-next8`](BRANCHES.md).
Its runtime code is at `13c1bac4`; later commits change only docs. Measured
in local test run `ge-meeyao-next8-walk-r1` (600 s, Series S, 1280×720
internal with `VICTORY_RENDER_SCALE=0.667`, patched GE-Proton11-14
wineserver). Run ids are the maintainer's local test-run ids; the logs are
not part of this repo.

| | |
|---|---|
| Frame rate | 11.25 fps standing, 11.17 fps walking (1% low 8.20 / 6.25) |
| Crashes | 0 (the run ended at its time limit) |
| Furthest point | Account Picker → intro movie → player control in the cell → corridor → Social Room (~580 s) |
| VRAM | peak 8,624 MiB (median 8,206) of 12,227 MiB |

`linux/3484a425-next9` and `linux/3484a425-next10` are candidates under test;
see [BRANCHES.md](BRANCHES.md). next10 has not been measured yet.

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
git clone https://github.com/Lumice/victory-8gb-linux-fork.git
cd victory-8gb-linux-fork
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
. ./scripts/next8-env.sh        # this branch's settings, see below
set +a

"$PROTON/proton" run "$HOME/victory-bin/victory.exe" \
  run "Z:$(printf '%s' "$GAME" | tr / '\\')" --execute --console series-s
```

The first launch translates shaders while it loads and can take several
minutes. Later launches reuse the cache.

### Settings

[scripts/next8-env.sh](scripts/next8-env.sh) holds the runtime switches used
for the measurements above, without the maintainer's diagnostics. The ones
you are most likely to change:

| Variable | Meaning |
|---|---|
| `WINEDLLOVERRIDES=d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n` | Use vkd3d-proton, DXVK and Microsoft's `d3dcompiler_47.dll` instead of Wine's built-in DLLs. |
| `VKD3D_CONFIG=descriptor_heap,pipeline_library_app_cache` | vkd3d-proton options the runtime needs; the second keeps pipelines across runs. |
| `VKD3D_DISABLE_EXTENSIONS=VK_NV_raw_access_chains` | Turns off one NVIDIA Vulkan extension in vkd3d-proton, as upstream does. |
| `VICTORY_RENDER_SCALE=0.667` | Internal 3D resolution as a fraction of the output; 0.667 is 1280×720 on Series S. |
| `VICTORY_TEXTURE_DROP_MIPS=2` | Drops the two largest mip levels to save VRAM. Part of the 8 GB-friendly settings; set it to 0 for full-resolution textures on a 12 GB card (not yet measured). |
| `VICTORY_NO_WATCHDOG=1` | Turns off the game's 30-second GPU watchdog, which fires during slow loading. |

`--console series-s` makes the game see an Xbox Series S. All measurements
above use it. Without the flag the game sees a Series X.

### VRAM

The settings in `scripts/next8-env.sh` are the tested ones. They come from
upstream's 8 GB preset (internal 1280×720, two mip levels dropped), but the
measured peak was 8,624 MiB, so a real 8 GB card is not guaranteed to fit.
Higher-quality settings for 12 GB cards (render scale 1.0, full textures) are
being tested. The 8 GB-oriented settings will stay as a separate preset.

### Optional: patched wineserver

A GE-Proton11-14 wineserver rebuilt with GE's patch 0078 (RB-tree views)
raised walking fps from 8.25 to 11.96 in one of our tests and removed the
long frames. It is optional. Stock GE-Proton11-14 works, but walking is
slower.

## Known issues

- About 11-12 fps at 1280×720 internal on an RTX 5070.
- The Social Room floor is too dark.
- A veil in the yard flickers.
- Series S at `VICTORY_RENDER_SCALE=1.0` stops when the game's fixed memory
  pool runs out. An opt-in pool patch is on branch
  `linux/3484a425-poolpatch`; it has not been tested yet.
- Rarely, a race inside the game crashes it during the prologue, at the first
  3D frame (~70 s). Start again if it happens.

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
[meeyao/victory-8gb-linux](https://github.com/meeyao/victory-8gb-linux),
[soldsawn/victory-nvidia-8gb](https://github.com/soldsawn/victory-nvidia-8gb),
[fxceless/victory-fork](https://github.com/fxceless/victory-fork) and
[VIctory](https://github.com/Marvisak/VIctory).
It also carries fixes from
[Neptune_VI](https://github.com/zm0kiemedia/Neptune_VI),
[victory-giga-fork](https://gitlab.com/byartesao/victory-giga-fork),
[viyourmom/victory-8gb-linux-lowram](https://github.com/viyourmom/victory-8gb-linux-lowram),
belobug, RAZDA4A-XEN and TuxBox (see [docs/PATCHES.md](docs/PATCHES.md) and
[BRANCHES.md](BRANCHES.md)). Thanks to everyone who worked on them.
