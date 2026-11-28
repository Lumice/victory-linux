# Contributing

Bug reports and pull requests are welcome. Please read the
[asset policy](docs/asset-policy.md) first: nothing from the game may ever
enter this repository, its issues or its pull requests.

## Reporting a bug

Open an issue with the bug report template. Include:

- GPU model and VRAM, driver version, and kernel/distribution.
- Proton version (for example GE-Proton11-14), and whether the wineserver is
  patched.
- The branch and commit you built (`git rev-parse HEAD`).
- Your settings: which `scripts/next14-env.sh` (or `next14-env-8gb.sh`) values you changed, the
  `--console` flag, and `VICTORY_RENDER_SCALE`.
- What happened and where in the game (for example "after the intro movie,
  in the cell"), and how long into the run.
- A short excerpt of the console log around the first error, as text.

Never attach game files, executables, memory dumps, shader dumps or
screenshots of the game. A short text description of what is on screen is
enough.

## Pull requests

- One change per commit. State the measured effect in the commit message:
  fps before and after in the same scene, or which visual problem is gone,
  and on which GPU.
- Keep the change small and say how you tested it.
- Code from another fork: say which fork and commit it comes from.
- Fill in the pull request template.

## Asset policy check

The pre-commit hook in `.githooks/` runs `cargo xtask policy --staged`, which
refuses files that are binary, too large, not on the file-type allowlist, or
contain long hex/base64 runs. Install it once:

```sh
cargo xtask install-hooks
```

You can also run the check on the whole tree with `cargo xtask policy`.

## Tests

Run the checks for the crate you changed before you open a pull request:

```sh
cargo check --target x86_64-pc-windows-gnu -p <crate> --tests
cargo xtask policy
```

CI runs clippy and `cargo test --workspace` on Windows for every pull
request. Tests that need real game files read their paths from environment
variables and skip when those are unset.

## How the maintainer tests

The maintainer's fast loop and promotion steps are described in
[OUR-FORK.md](OUR-FORK.md#maintainer-process). They use a local test harness
that is not part of this repository.
