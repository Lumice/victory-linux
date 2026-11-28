# Our fork

This is Lumice's Linux/GE-Proton fork of
[`meeyao/victory-8gb-linux`](https://github.com/meeyao/victory-8gb-linux), a
VIctory-family runtime that runs the retail Xbox build of GTA VI on Linux and
NVIDIA through Wine/GE-Proton and vkd3d-proton. It is unofficial and not
affiliated with or endorsed by Rockstar Games, Take-Two Interactive or
Microsoft.

This repository contains no game files, dumps or screenshots. The game is
read-only input at runtime. Never commit any game binary, memory dump or
screenshot: see [docs/asset-policy.md](docs/asset-policy.md) and the
`cargo xtask policy` check that the pre-commit hook in `.githooks/` runs.

How to build and run it: [README.md](README.md).

## Base-and-patch policy

- We track one upstream base, currently `meeyao/victory-8gb-linux@3484a425`.
- Our changes are a stack of one-change commits on top, on branches named
  `linux/<upstream-sha8>-<slug>`. Each commit could be sent upstream on its
  own and states its measured effect in the message.
  [BRANCHES.md](BRANCHES.md) lists every branch and says which one to build.
- To rebase, we make a new branch from the new upstream head and cherry-pick
  our stack, dropping patches upstream already has.
- Fixes from other forks are taken one commit at a time and measured on their
  own, preferring ones with NVIDIA and Linux/Proton results.
- Linux/Proton fixes proven here are offered upstream as pull requests.

## Maintainer process

This describes how the maintainer tests changes. The test harness it uses
(a sandboxed trial runner, its profiles and run logs) is local to the
maintainer's machine and is not part of this repository. Run ids in the docs,
such as `ge-meeyao-next8-walk-r1`, name runs of that harness.

- **Fast loop.** One change per iteration: change, build, run the game for
  8-10 minutes with a fixed scripted walk, record one line (furthest point,
  fps, how the run ended), then keep or drop the change.
- **Progress ladder.** Boot → Account Picker → intro movie → first 3D frame →
  player control → leaves the cell → first boat mission → 30 crash-free
  minutes, plus fps in a fixed scene. A change that moves neither does not
  count.
- **Promotion.** A build that beats the current base gets a review of its
  diff, the hardware test suites on the GPU, and one confirming run. Then it
  becomes the new base branch; the previous base stays unchanged as the
  fallback.

## License

GPL-3.0, the same as upstream ([LICENSE](LICENSE)). Credits for the upstream
chain are in [README.md](README.md#credits).
