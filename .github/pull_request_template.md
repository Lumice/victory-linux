## Change

<!-- One change per commit. What does this change, and why? -->

## Measured effect

<!-- fps before and after in the same scene, or which visual problem is
gone. Name the GPU, driver and Proton version. -->

## Source

<!-- If the code comes from another fork: which fork and commit. -->

## Checklist

- [ ] One change per commit, with its measured effect in the message.
- [ ] `cargo xtask policy` passes.
- [ ] `cargo check --target x86_64-pc-windows-gnu -p <crate> --tests` passes for the changed crates.
- [ ] No game files, dumps, shader dumps or screenshots in the diff.
