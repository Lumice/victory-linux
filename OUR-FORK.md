# Our fork

This is **Lumice's Linux/GE-Proton fork of
[`meeyao/victory-8gb-linux`](https://github.com/meeyao/victory-8gb-linux)** — a
VIctory-family D3D12 runtime that runs the **retail Xbox build of GTA VI** on
Linux/NVIDIA through Wine/GE-Proton 11-14 + vkd3d-proton. Tested on an RTX 5070
(12 GB); the 8 GB preset means RTX 3070-class cards and up are the target.

**This repository contains NO retail game files, dumps or screenshots.** The
game is read-only input at runtime: the runner mounts the game read-only inside
a network-isolated sandbox and never writes to it. Never commit any retail
binary, memory dump or screenshot — see `docs/asset-policy.md` and the
`cargo xtask policy` check (run by the pre-commit hook in `.githooks/`).

## Requirements

- **Runtime files (sidecar DLLs):** a working runtime dir contains exactly two
  files — `victory.exe` plus Microsoft's x64 `d3dcompiler_47.dll`
  (10.0.26100.9457, 4,669,440 bytes, sha256 `2e3526354dbcd9cf013f7b74...`).
  The runner mounts the whole dir read-only at `Z:\binx`
  (`xcl-trial/run.py --ro-bind <exe.parent> /binx`) and the profile sets
  `WINEDLLOVERRIDES=d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n`.
  `d3dcompiler_47.dll` is Microsoft's own DLL, needed by the game for its HLSL
  compiles; it is **not in this repo and must never be committed or
  redistributed here** — supply your own copy from a Windows install
  (`C:\Windows\System32\d3dcompiler_47.dll`).
- **No DXC:** `dxcompiler.dll` / `dxil.dll` are **not** needed next to
  `victory.exe`. The runtime translates GCN to DXIL itself (the
  `victory-shader` crate) and vkd3d-proton parses, validates and compiles DXIL
  on its own; nothing loads `dxil.dll` in any current run (zero mentions in
  the latest trial logs). No Streamline/FidelityFX DLLs, no Xalia either.
- **Game files:** the retail game is the only other input, mounted read-only
  at runtime and never committed to this repo.

## Base-and-patch policy

- We track **one upstream base** — currently `meeyao/3484a42`
  (`meeyao/victory-8gb-linux@3484a425`, remote `meeyao`, read-only/no-push).
  The choice and its evidence live in the workspace `HANDOFF.md`.
- Our changes are a **small patch stack of one-change commits** on top, on
  branches `linux/<upstream-sha8>-<slug>`; each commit could be upstreamed and
  carries its measured effect in the message. See [BRANCHES.md](BRANCHES.md) for
  the full map and which branch to build (`linux/3484a425-next8`).
- Rebasing = new branch from the new upstream head, then cherry-pick our stack;
  drop patches upstream already has. Fixes from other forks are pulled **one
  commit at a time**, each measured in the fast loop, preferring NVIDIA +
  Linux/Proton results.
- **Promotion loop** (only when a build beats the baseline): review of the diff
  → HW test suites on the GPU (`OVERALL_HW_RC=0` required) → one confirming
  retail trial → name the branch, update HANDOFF. The previous promoted branch
  stays untouched as the fallback.
- Linux/Proton fixes proven here are sent upstream as PRs — **with the owner's
  approval first**, since PRs are outward-facing.

## How to build

Offline toolchain (kept in the workspace next to this repo):

```sh
# from the workspace root that contains victory-linux/
set -x PATH "$PWD/xcl-trial/offline-toolchain-cache/toolchain/bin" $PATH
set -x CARGO_HOME "$PWD/victory-trial/build/cargo-home"

# from this repo (victory-linux/)
cargo build --offline --release --bin victory --target x86_64-pc-windows-gnu
# -> target/x86_64-pc-windows-gnu/release/victory.exe
# stage victory.exe + Microsoft d3dcompiler_47.dll 10.0.26100 (no DXC) into a bin dir
```

Unit tests for a touched crate only:
`cargo check --offline --target x86_64-pc-windows-gnu -p <crate> --tests`.
The full HW suites run only in the promotion loop (they need the GPU).

Running the game itself is done by the trial runner in the workspace
(`victory-trial/trial.sh`), not by this repo alone — see
[CONTRIBUTING.md](CONTRIBUTING.md) for the loop and the hard rules.

## License

**GPL-3.0**, same as upstream ([LICENSE](LICENSE)). Built on
[VIctory](https://github.com/Marvisak/VIctory) and the forks credited in the
upstream README below.
