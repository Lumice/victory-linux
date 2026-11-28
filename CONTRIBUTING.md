# Contributing / how we work

Short version: **many cheap experiments, few expensive ceremonies.** One
hypothesis per iteration: change → build → stage → trial → one log line → keep
or drop. Reviews and write-ups are for builds we promote. Details of the
runtime loop live in the workspace `WORKFLOW.md`; the branch map in
[BRANCHES.md](BRANCHES.md).

## Fast loop (the default)

1. **Change.** Work in your own worktree branch `linux/<sha8>-<slug>`
   (`git worktree add victory-trial/wt/<task> -b linux/<sha8>-<slug>`), one
   change per commit. Or pick one upstream commit from another fork.
2. **Build** (offline toolchain, see [OUR-FORK.md](OUR-FORK.md)):
   `cargo build --offline --release --bin victory --target x86_64-pc-windows-gnu`.
3. **Stage** `target/x86_64-pc-windows-gnu/release/victory.exe` + the sidecar
   `d3dcompiler_47.dll` (Microsoft 10.0.26100, no DXC) into
   `victory-trial/<slug>/bin/`.
4. **Trial** — one at a time on the RTX 5070 via `gpu run`, always with a fresh
   run id:
   `victory-trial/trial.sh --bin-dir victory-trial/<slug>/bin --profile victory-trial/profiles/<line>.env --run-id ge-<slug>-<n> --timeout 480|600|900 --commit $(git -C victory-linux rev-parse HEAD)`
5. **Read the result**: `runs/<id>/result.json`, a few screenshots, the first
   fatal line in `console.log`.
6. **Log one line** in `victory-trial/LOG.md`:
   `date | run id | exe sha12 | change | furthest milestone | fps | end`.
7. **Keep or drop.** Helped or harmless → commit with the measurement;
   otherwise revert.

Progress metric: furthest milestone on the ladder
boot → Account Picker → intro movie → first 3D world frame → controllable
player → leaves the cell → first boat mission → 30 crash-free minutes, plus fps
at a fixed scene. A change that moves neither doesn't count.

## Trial rules

- **One GPU trial at a time** on the RTX 5070, launched only through
  `gpu run --no-wait` (exit 75 = busy). Check `gpu status` first.
- Every retail launch opens a **visible window** — announce it before launching.
  The runner wakes the monitors, holds an idle inhibitor, and refuses to start
  if an old window is still open.
- **No builds or CPU-heavy work while a trial runs** (parallel builds skewed
  earlier fps A/Bs). Build between trials.
- **Never edit the runner mid-run** (`trial.sh`/`run.py` are read by a running
  bash; check for a running trial first and wait).
- Trials run network-isolated in a bwrap sandbox with the game mounted
  **read-only**; never overwrite run evidence — use a new run id each time.
- Trial length: `--timeout 480` for visual checks, `600` (default) for fps A/Bs,
  `900` only when later scenes or promotion need them.

## Promotion loop (only when a build beats the baseline)

1. One review of the diff since the last promoted branch; P0/P1 findings
   (crashes, use-after-free, races, descriptor aliasing, broken visibility
   gate) are fixed and re-run in the fast loop first.
2. HW suites on the 5070 through `gpu run`; required: `OVERALL_HW_RC=0`.
3. One confirming trial with the same profile.
4. Name the branch, update HANDOFF (base, branch, exe sha12, profile, best run,
   next step). Keep the previous promoted branch as the fallback.

## Commit style

- **One change per commit**, with its measured effect in the message.
- Commit as the repo owner — the identity is configured globally
  (`Lumice <89531268+Lumice@users.noreply.github.com>`); **never override it**.

## Hard rules

- **Retail data is read-only.** The game directory is input only; never modify,
  commit, upload or copy retail binaries, dumps or screenshots outside the
  workspace — and never into this repo.
- **No uploads of workspace content.** Trials run network-isolated; upstream
  fetches are fine.
- **Pushing and upstream PRs need the owner's approval** — branches stay local
  until then.
