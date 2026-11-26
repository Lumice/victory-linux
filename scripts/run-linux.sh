#!/usr/bin/env bash
# Run the title through this build.
#
#   ./scripts/run-linux.sh --game "/path/to/game_scarlett_master.exe"
#
# Options (or the matching environment variables):
#   --game PATH    the title's game_scarlett_master.exe (required)
#   --proton DIR   Proton install (default $PROTON_DIR or Proton Experimental)
#   --prefix DIR   Wine prefix (default $VICTORY_PREFIX or ~/.local/share/victory-8gb/prefix)
#
# Any VICTORY_* variable already in the environment is kept; the defaults below
# only fill what is unset.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
PROTON=${PROTON_DIR:-"$HOME/.local/share/Steam/steamapps/common/Proton - Experimental"}
PREFIX=${VICTORY_PREFIX:-"$HOME/.local/share/victory-8gb/prefix"}
GAME=

while [ $# -gt 0 ]; do
  case "$1" in
    --game) GAME=$2; shift 2 ;;
    --proton) PROTON=$2; shift 2 ;;
    --prefix) PREFIX=$2; shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

[ -n "$GAME" ] || { echo "--game <game_scarlett_master.exe> is required" >&2; exit 2; }
GAME=$(cd "$(dirname "$GAME")" && pwd)/$(basename "$GAME")
[ -f "$GAME" ] || { echo "not found: $GAME" >&2; exit 1; }

WINE="$PROTON/files/bin/wine"
REL="$ROOT/target/x86_64-pc-windows-msvc/release"
[ -x "$WINE" ] || { echo "Proton wine not found: $WINE (pass --proton)" >&2; exit 1; }
[ -f "$REL/victory.exe" ] || { echo "not built: run ./scripts/setup-linux.sh first" >&2; exit 1; }
# DXC beside victory.exe is a fallback for prefixes without a real Microsoft
# d3dcompiler_47.dll; when it is there, the clamp's first compile falls back to
# it and the patch appears. Say so once rather than refuse.
if [ -f "$REL/dxcompiler.dll" ]; then
  echo "note: dxcompiler.dll sits beside victory.exe: if your prefix has Microsoft's" >&2
  echo "      d3dcompiler_47.dll, removing them gives the clean picture (see README," >&2
  echo "      Troubleshooting: rectangular patches on characters)." >&2
fi

export WINEPREFIX="$PREFIX"
export WINEDEBUG=${WINEDEBUG:--all}
# `d3dcompiler_47=n` keeps Wine's stub out of the way so the prefix's real
# Microsoft d3dcompiler_47.dll (build 10.0.26100) builds every shader. Wine's own
# and the older 6.3.9600 build refuse some helper shaders (cs_5_1, InterlockedMax)
# and the world's indirect draws are then dropped: mostly black. Without it the indirect
# clamp falls back to DXC (a dxcompiler.dll beside victory.exe), which rendered
# rectangular patches of a decoration atlas over characters' skin and clothes
# (report on issue #1, confirmed against a clean prefix).
export WINEDLLOVERRIDES='d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n'
export VKD3D_CONFIG=${VKD3D_CONFIG:-descriptor_heap}
export VKD3D_DISABLE_EXTENSIONS=${VKD3D_DISABLE_EXTENSIONS:-VK_NV_raw_access_chains}

# soldsawn/victory-nvidia-8gb's preset, as in tools/play-nvidia-8gb.ps1.
export VICTORY_RESOLUTION=${VICTORY_RESOLUTION:-1920x1080}
export VICTORY_TEXTURE_DROP_MIPS=${VICTORY_TEXTURE_DROP_MIPS:-2}
export VICTORY_ASYNC_SUBMIT=${VICTORY_ASYNC_SUBMIT:-1}
export VICTORY_QUEUE2=${VICTORY_QUEUE2:-1}
export VICTORY_INDIRECT_WINDOW=${VICTORY_INDIRECT_WINDOW:-1}
export VICTORY_INDIRECT_WINDOW_DRAWS=${VICTORY_INDIRECT_WINDOW_DRAWS:-1}
export VICTORY_INDIRECT_GATHER=${VICTORY_INDIRECT_GATHER:-1}
export VICTORY_CLAMP_WAITS=${VICTORY_CLAMP_WAITS:-0}
export VICTORY_JOIN_PARTS=${VICTORY_JOIN_PARTS:-1}
export VICTORY_BACK_OWN_VIEW=${VICTORY_BACK_OWN_VIEW:-1}
export VICTORY_GUARD_HOLES_FRAME=${VICTORY_GUARD_HOLES_FRAME:-1}
export VICTORY_HEAP_WORKER=${VICTORY_HEAP_WORKER:-1}
export VICTORY_ALIAS_ONCE=${VICTORY_ALIAS_ONCE:-1}
export VICTORY_TEXTURE_NO_WAIT=${VICTORY_TEXTURE_NO_WAIT:-1}
export VICTORY_COPY_PLAIN=${VICTORY_COPY_PLAIN:-1}
export VICTORY_SKIP_WC_COMPARE=${VICTORY_SKIP_WC_COMPARE:-1}
export VICTORY_WIDE_TEXTURES=${VICTORY_WIDE_TEXTURES:-1}
export VICTORY_DISK_CORES=${VICTORY_DISK_CORES:-slow}
export VICTORY_XMEM_PERSISTENT_VIEW=${VICTORY_XMEM_PERSISTENT_VIEW:-1}
# Character head/hair are wound opposite to the world's meshes; drawing both
# faces restores them (see docs/PATCHES.md, patch 9). `0` culls as the title
# asks, and the head disappears again.
export VICTORY_CULL_NONE=${VICTORY_CULL_NONE:-1}
# vkd3d-proton keeps its shader/pipeline cache across runs here; the first
# boot fills it, later boots reuse it.
export VKD3D_SHADER_CACHE_PATH=${VKD3D_SHADER_CACHE_PATH:-$HOME/.cache/victory-vkd3d}

# Quality of life: advance the boot screens. Set VICTORY_KEYS= to disable.
export VICTORY_KEYS=${VICTORY_KEYS-12:Enter,16:Enter,20:A,25:Enter,30:A,35:Enter,40:A,50:Enter}

GAME_WIN="Z:${GAME//\//\\}"

echo "game:   $GAME"
echo "build:  $REL/victory.exe"
echo "prefix: $PREFIX"
exec "$WINE" "$REL/victory.exe" run "$GAME_WIN" --execute
