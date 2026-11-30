# Branch map

Every branch `linux/<upstream-sha8>-<slug>` in this fork. `<sha8>` is the
upstream commit the branch is based on and `<slug>` names our patch stack.
The commit count is `git log --oneline <base>..<branch>`; integration
branches contain merge commits of the experiment lines.

"exe" is the first 12 hex digits of the sha256 of the `victory.exe` the
maintainer built and tested from that branch (`-` = not built). Run ids such
as `ge-meeyao-next8-walk-r1` and the verdicts come from the maintainer's
local test harness and run log, which are not part of this repository.

**A fresh clone should build `main`**, the default branch. It always points at
the current base, now `linux/3484a425-next16` (see below), and moves forward
when a new base is promoted.

## 1. Current base — build this

- `linux/3484a425-next16` — base meeyao/3484a425 — next15 (`f43957c8`) + `linux/f43957c8-refreshpre` @ `68c33248` (opt-in `VICTORY_REFRESH_PREFILTER` (per-4 KiB-part hash of card copies), `VICTORY_PART_NOTES`, `VICTORY_VIEW_RECHECK_ALIASED`, `VICTORY_OWN_PART_NOTES`, `VICTORY_JOURNAL_SPLIT` (journal as a read-write lock, a submission's view memory asked in one hold), the stale-copy detector `VICTORY_STALE_CHECK` and refresh timers `VICTORY_REFRESH_COMPARE_TIMES`; exact in `ge-meeyao-refreshpre-stale-r1`, `ge-meeyao-refreshpre4`/`refreshpre5` runs: 0 matches that differed) + `linux/f43957c8-streamline` @ `d08ff036` (opt-in `VICTORY_DLSS`, `VICTORY_FRAMEGEN`, Reflex with frame generation, ported from victory-nvidia 829188e9; `ge-meeyao-dlssfg-walk-r1`: DLSS on every upscale, FG 2x on every present, ~33 fps shown from 16.4 rendered; NVIDIA DLLs supplied by the user, see docs/dlss.md) — presets turn on `VICTORY_REFRESH_PREFILTER=1`, `VICTORY_OWN_PART_NOTES=1`, `VICTORY_JOURNAL_SPLIT=1`; part notes, the aliased recheck, DLSS/FG and the diagnostics stay off — **CURRENT BASE**. Measured with the same switches on the refreshpre build: `ge-meeyao-refreshpre5-q12-b1` (1080p, 420 s) **18.95 standing / 17.15 moving** vs 17.76 / 14.45 with them off (`-a0`), 0 crashes; texture read stale 6 there (one hot texture), fixed by `68c33248` (only copy refreshes take the ahead answers; texture checks ask the guards); next16 confirming runs pending.
- `linux/3484a425-next15` — base meeyao/3484a425 — next14 (+ `VICTORY_TEXTURE_BACK=1` in the presets) + `linux/3484a425-ambday` @ `4acb7a35` (opt-in `VICTORY_AMBIENT_DAY`, ported from vi-br; idle VRAM sweep driven by the texture queue under `VICTORY_SWEEP_FREE_MB`) + `linux/3484a425-wavefold` @ `55a97dd8` (opt-in `VICTORY_WAVE_FOLDED`: exact wave64 fold, hair mosaic gone in `ge-meeyao-wavefold-walk-r1`) + `linux/3484a425-stack1` @ `1c480cdc` (opt-in `VICTORY_SPLIT_WATERFALL`, `VICTORY_WIDE_COMPARE=2`, `VICTORY_CLAMP_BATCH`) — presets take the play-session fixes of `play-20261129-125650` (`VICTORY_TEXTURE_PARTIAL_MINLOD=1`, `VICTORY_TEXTURE_ROOM_PERCENT=94`, `VICTORY_CARD_WINDOWS_MB` 2048 → 1280, `VICTORY_AMBIENT_DAY=0.06:0.12:geo`, the ray-tracing resolve deny file dropped) and turn on all four new switches — exe `adda56b87b05` — previous base.
- `linux/3484a425-next14` — base meeyao/3484a425 — next13 + `linux/3484a425-vt1` @ `bfc8d484` (opt-in `VICTORY_PAGE_PARTS`, `VICTORY_SHADOW_FAST`, `VICTORY_LAZY_CLOSE` + hardening; `ge-meeyao-vt1-q12-r1`/`-r2`: picture parity, copies −9 %) + `linux/3484a425-e1` @ `69894909` (opt-in `VICTORY_PRESENT_QUEUE`, `ge-meeyao-e1b-fix-r1`/`-r2`: +11-12 % standing; diagnostics `VICTORY_TIMELINE`, `VICTORY_INJECT_DELAY`, `VICTORY_VKD3D_ENV` stay off) + `linux/3484a425-shadowfix` @ `f4428acf` (opt-in `VICTORY_SHADER_ONE_LATCH`: one latch per loop header, so `fdd56d97a806bcca` CS_Prop_BatchNoCull compiles and leaves the deny list; `ge-meeyao-shadowfix-next13-r2`) — presets also raise `VICTORY_CARD_WINDOWS_MB`/`_PLAIN_MB` 512/192 → 2048/768 (`ge-meeyao-e2-cardwin-r1`/`-r2`: +4-6 % at 720p, neutral at 1080p) + `linux/3484a425-pqfix` @ `a56fde17` (the present queue builds the frame in our own image and only the present queue writes the back buffer, so it is also valid on native D3D12; `ge-meeyao-pqfix-walk-r1` 16.58/15.19) — exe `0e790f923acb` — previous base. Confirming runs: `ge-meeyao-next14b-q12-r1` (1080p, 17.53/14.39), `ge-meeyao-pqfix-walk-r1` (720p, 16.58/15.19); 0 crashes.
- `linux/3484a425-next13` — base meeyao/3484a425 — next12 + `linux/3484a425-isagt` @ `ae90557d` (opt-in `VICTORY_DESC_TABLE`, `VICTORY_UINT_ATOMIC_VIEWS`; on in both presets) + `linux/3484a425-bootrace` (XAsync wait-race fix, remap-retry and DirectStorage-stall logs) + `linux/3484a425-nv1` @ `385bfe1e` (7 victory-nvidia fixes; the thread ticket stays off) + warm-up stall release `d4f53f32` — previous base. Confirming runs: `ge-meeyao-next13-q12-r2` (14.63/13.85), `-q12-r1`, `-walk-r1`/`-r2` (720p + pool patches, 14.32-14.41/13.61-13.69), `ge-meeyao-next13b-q12-r1` (warm-up 1.7 s, 14.02/13.54); 0 crashes in 5.
- `linux/3484a425-next12` — base meeyao/3484a425 — next11 + `linux/3484a425-fullscreen` @ `b04e360c` (opt-in `VICTORY_FULLSCREEN`, `VICTORY_MOUSE_WARP=0`, mouse let go on deactivation) + `linux/3484a425-slakport` @ `bb5d3e52` (SlaktarnVI translator fixes; its four opt-in switches stay off, `VICTORY_LIVE_QUADS` breaks 166 alpha-clip shaders) + clippy fixes — runtime code `53967c28` — exe `5fbda4030702` — previous base. Confirming runs: `ge-meeyao-next12-q12-r1` (12 GB preset, 13.92/13.31 fps, picture parity, 0 crashes) and `ge-meeyao-next12-walk-r3` (8 GB preset, 14.37/13.54, parity); `-walk-r2` crashed during boot with the unpatched Series S pool ~96 % full (see README known issues). Its parts measured on next11: fullscreen and mouse look in `ge-meeyao-fullscreen2-walk-r2` (works; fps lower in the nested test display), slakport without its switches in `ge-meeyao-slakport-walk-r1` (14.03/13.23, picture parity).
- `linux/3484a425-next11` @ `eed7f08d` — next10 + snapfix + bc7cmp + rt1 (off) + poolpatch2 (opt-in pool patches) — exe `f80d1f7fdf50` — previous base: 12 GB preset `ge-meeyao-next11-q12-r1` **13.66/13.20** at native 1920×1080, VRAM peak 9,533 MiB; `ge-meeyao-next11-walk-r1` **13.72/13.14** at 1280×720, VRAM peak 8,759 MiB; 0 crashes, walked to the Social Room (2026-11-28).
- `linux/3484a425-next8` @ `13c1bac4` — 121 commits — exe `c001b5a86310` — older base: `ge-meeyao-next8-walk-r1` static 11.25 / moving 11.17 true fps, 0 crashes (2026-11-28).

## 2. Integration candidates (next bases, in order)

- `linux/3484a425-next10` @ `4461a428` — meeyao/3484a425 — next9 + G1 VRAM placement (`linux/3484a425-vram`) — exe `6d7ca9e7c0c2` — superseded by next11: warm run 13.11 static / 12.70 moving true fps, 0 crashes.
- `linux/3484a425-next9` @ `02c738cd` — meeyao/3484a425 — 130 commits — exe `74e705b3738b` — **KEEP, next base candidate**: next8 + razda + tuxports + hairfix. `ge-meeyao-next9-walk-r3` (warm) 11.56/11.23 true fps; `ge-meeyao-next9-walk-r1` (cold) 11.48/11.25; `ge-meeyao-next9-cold-r2` (fresh cache) 11.34/10.47; 0 crashes in 3 runs (2026-11-28).
- `linux/3484a425-next7` @ `5b666b28` — meeyao/3484a425 — 110 commits — exe `957731980a4f` — keep / base candidate: `ge-meeyao-next7-walk-r1` 10.85/10.78 true fps, 0 crashes, next6 black-wall regression fixed.
- `linux/3484a425-next6` @ `e4e83717` — meeyao/3484a425 — 102 commits — exe `ed2964879eab` — **do not promote**: blotchy black corridor/Social-Room walls in `ge-meeyao-next6-walk-r1` (10.81/10.41, host-loaded).
- `linux/3484a425-next5` @ `177bcdba` — meeyao/3484a425 — 97 commits — exe `ec144e12b23c` — keep: `ge-meeyao-next5-walk-r1` 11.96 static / 11.32 moving (+12.7% static vs `ge-meeyao-base2-ref-r1`); r2 hit a title cutscene null-deref.
- `linux/3484a425-next` @ `45c43e02` — meeyao/3484a425 — 85 commits — exe `0ee3842d81ab` staged (reference builds `de72f0b9f0e2`) — reference line: `ge-meeyao-next4-walk-r1` 11.15/8.25; + patched wineserver `ge-meeyao-next4-viewtree-r1` 10.00 static / **11.96 moving**, 0 frames >250 ms.

## 3. Experiment branches (one change each, meeyao/3484a425 base)

- `linux/3484a425-s2b` @ `2efbd726` — 122 commits — exe `2c992b4a997e` — **DROP vs next8**: `ge-meeyao-s2b-walk-r2` data-exact (0 mismatches in 21k checks), WHY_READ 10.8/10.2 → 0.0 ms, but moving 10.82 vs 11.17 (−3.1%), 1% low 4.18 vs 5.08 (sawtooth, cb +18 ms w/ CHECK=64); r1 hit the known prologue race at 69 s.
- `linux/3484a425-vram` @ `5d3e6ff1` — 111 commits — exe `3feebb05a2b6` — **KEEP** (G1 VRAM windows `VICTORY_CARD_WINDOWS_MB`, with `PLAIN_MB=192`): `ge-meeyao-vram-walk-r1` 12.93/12.22 true fps on its next7 base, 0 crashes; merged into next10.
- `linux/3484a425-poolpatch` @ `80decea5` — 123 commits, on next8 code `13c1bac4` — exe `4894aa0d2490` — opt-in `VICTORY_TITLE_POOL_PATCH`: enlarges the game's Series S pool so `VICTORY_RENDER_SCALE=1.0` may fit; **NOT YET TESTED**.
- `linux/3484a425-razda` @ `d0f516a7` — 122 commits — exe `23e0080ea1f0` — RAZDA4A-XEN CPU-side ports (own-list heap sync, unlocked settle, async bury/sweep); merged into next9 (tested there).
- `linux/3484a425-tuxports` @ `276d8499` — 123 commits — exe `9dc7a5319a5a` — TuxBox ports (count-buffer barrier before counted ExecuteIndirect, deriv quads); merged into next9 (tested there).
- `linux/3484a425-hairfix` @ `96f9b52e` — 124 commits — exe `198cea776cc0` — paired LDS sync + writelane-all lowering checks; merged into next9 (tested there).
- `linux/3484a425-cfgfix` @ `02c738cd` — 130 commits — exe `-` — parked: dxil-spirv crash shader `60ab0fc40445.cs`; head == next9 merge.
- `linux/3484a425-partialfix` @ `a6c6cbe6` — 111 commits — exe `1af7b94ab680` — partial-upload churn fix; merged into next8.
- `linux/3484a425-ambient2` @ `93830a59` — 94 commits — exe `5d8ca7f4dd7a` — **KEEP, major visual win** (`ge-meeyao-ambient2-walk-r1`: Miss stand-in ran 5,118 frames, 0 missing depth; silhouette blocks/glowing eyes/floor glare gone, real SSR kept, 0 crashes); merged into next8. (`linux/3484a425-ambient` @ `efa55141`, 93 commits, exe `faa3d234fdd8`: crashed 134.6 s at image+0x4ebd74a, superseded by ambient2.)
- `linux/3484a425-blackfix2` @ `98e75c08` — 93 commits — exe `f25d71589efc` — keep (`ge-meeyao-blackfix2-walk-r1`: placement throttle 13.4× cut, 0 black faces/walls/flashes); merged into next7. (`linux/3484a425-blackfix` @ `a790decd`, 89 commits, exe `4a5c43d1bf1b`: keep all 7 switches, `ge-meeyao-blackfix-walk-r1` 0 black faces in 475 shots, flicker −55%; merged into next6+.)
- `linux/3484a425-lanefix` @ `64a2ebb3` — 87 commits — exe `4be84c5e636f` — drop `BPERMUTE_HALF` (+73–98% ShadowMask_5p cost, no visual win), keep `QUAD_READ`/`LDS_FLAGS` (neutral; hair mosaic unchanged); merged into next7.
- `linux/3484a425-upstream1` @ `ccbf0f5f` — 92 commits — exe `5834f6a64170` — keep all 8 switches visually; MESH_LAUNCH cut cascade shadows 9.1 → 1.1 ms (−88%); merged into next5.
- `linux/3484a425-cullscope` @ `6358163c` — 86 commits — exe `dbf7183f302a` — **keep** `VICTORY_CULL_NONE=rectlist` (`ge-meeyao-cullscope-walk-r1`: no missing geometry, z-fighting gone, 79% culling restored); merged into next5.
- `linux/3484a425-memstats` @ `5255034a` — 86 commits — exe `e467e5828819` — keep 0.667 scale (sharper, −7.7% static); 1.0 falsifier confirmed (title int3 +0x2219650); merged into next5.
- `linux/3484a425-watchfix` @ `2edea36e` — 81 commits — exe `bd3943462f2a` — write-watch boundary split fixed the NOT_WATCHED latch (`ge-meeyao-watchfix-r1`: 0.0 all run); merged into next.
- `linux/3484a425-coldstart2` @ `c15f776f` — 81 commits — exe `1c3b1493c248` — cold cache fully correct, longest cold frame 15.1 s (`ge-meeyao-coldstart2-cold-r1`); merged into next.
- `linux/3484a425-s2` @ `04507d73` — 67 commits — exe `85121481d8c5` — WHY_STALE −16.5 ms static but +9.8 ms prep, not a net win (`ge-meeyao-s2-gpucopy-r1`, 0 mismatches); tracking continued in s2b; default OFF in next.
- `linux/3484a425-playfix` @ `7fccae6c` — 53 commits — exe `9387f32a8abd` — kept; GUARDS re-entrant deadlock fixed, no freeze through 600 s (`ge-meeyao-playfix2-r1`); merged into next.
- `linux/3484a425-shaderopt` @ `1ec50d3e` — 49 commits — exe `218cc868a3ff` — fixed (WIDE_SBUF exact-only etc.) and merged into next (`a2b5707e`); cold-start damage was the pipeline-drop bug fixed by `13b51e39`.
- `linux/3484a425-gpucopy` @ `ac4ef397` — 42 commits — exe `b71122879283` — byte-exact (2,161 checks, 0 mismatches, `ge-meeyao-gpucopy-r1`) but 9.9 vs 11.5 fps; S1 kept opt-in, S1b/S1c in next line.
- `linux/3484a425-drawdebug` @ `0925bf7b` — 38 commits — exe `7999502d0251` — tooling kept (`VICTORY_SHOT_AT`/`VICTORY_SHOT_TARGETS`/`VICTORY_SKIP_PIPELINES`/PSO names); merged into next.
- `linux/3484a425-gpucuts-fix` @ `683fab88` — 38 commits — exe `-` — fixed the +7.6 ms prelude regression of gpucuts `c89b2a6e`; merged into next.
- `linux/3484a425-meter` @ `dc20632a` — 32 commits — exe `79d307f50851` — diagnostic card meter (gaps/preludes/ambient/clamps); on the gpucuts line.
- `linux/3484a425-combo4` @ `a95bad6c` — 30 commits — exe `5d5fcf7101eb` — kept as meter base (heaps + warmfix).
- `linux/3484a425-warmfix` @ `54b92d9e` — 27 commits — exe `-` — warm-up hardening; merged into combo4/next.
- `linux/3484a425-combo3` @ `854311cb` — 25 commits — exe `d56664f671ed` — card buffers caused corruption, dropped; CPU cuts kept (`ge-meeyao-combo3-r2-nocard` clean).
- `linux/3484a425-cpucuts` @ `c7ecb216` — 24 commits — exe `8214d95b26de` — CPU cuts kept (prep 35 → 22.6 ms in combo3 bisect).
- `linux/3484a425-visuals` @ `bc3338d1` — 14 commits — exe `-` — opt-in visual bundle; superseded by cullscope/upstream1 ports.
- `linux/3484a425-combo2` @ `93fe247b` — 20 commits — exe `554923c000a0` — `ge-meeyao-combo2-r3-mronly` kept (MERGE_RUNS=4096); r2 crash was a title allocator race, not the switches.
- `linux/3484a425-remap` @ `7dff19fb` — 10 commits — exe `-` — coalescing caused the combo1 dstorage crash; kept behind `VICTORY_REMAP_COALESCE=0` in combo2+.
- `linux/3484a425-bootwarm` @ `25da0fd9` — 9 commits — exe `4d205438be32` — froze at frame 1,794 (title livelock, `ge-meeyao-bootwarm-r1`); superseded by coldstart2.
- `linux/3484a425-movieplane` @ `bb46ef0c` — 8 commits — exe `-` — movie locked at 30 fps in combo1; merged.
- `linux/3484a425-requeue-fix` @ `b034c369` — 7 commits — exe `-` — worker recovery + deny list + warm overrides; merged into next (first next runs).
- `linux/3484a425-renderscale` @ `987485bf` — 10 commits — exe `-` — ported; Series S ≤ 0.667 (1.0 = title OOM int3).
- `linux/3484a425-combo1` @ `f3e92e5d` — 11 commits — exe `760335f4bfcc` — crashed ~31 s (zlib inflate into reserved page, `ge-meeyao-combo1-r1`); dropped.
- `linux/3484a425-lookupfix` @ `a6b2d664` — 11 commits — exe `-` — entity-lookup hook applied=1 in every later run; merged into combos.
- `linux/3484a425-heaps` @ `0173a4f2` — 28 commits — exe `8de148c3e729` — all three kept (`ge-meeyao-heaps-r1-cell`: SYNC_HEAPS_MT 9.6→3.8 ms, HEAP_PASS_MARKED 22.5→9.0 ms).
- `linux/3484a425-maskpatch` @ `4c5ed5f6` — 34 commits — exe `e6b99099061e` — dropped/parked: no fps gain + cutscene damage (`ge-meeyao-maskpatch2-r1`).
- `linux/3484a425-remapdiag` @ `14b61b23` — 103 commits — exe `5972e0458192` — no crash; title-race theory not supported (`ge-meeyao-remapdiag-walk-r2`).
- `linux/3484a425-mmdevapi` @ `fac6282f` — 2 commits — exe `b5f4dd52ecf4` — cleared the story-loading stall (`ge-meeyao-mmdevapi-r1`: 72,671 page writes); kept.
- `linux/3484a425-dstorage-hold` @ `282160a9` — 2 commits — exe `-` — ruled out for the r2 stall (`ge-meeyao-dshold-r1`, held=0); kept as opt-in.
- `linux/3484a425-nowatchdog` @ `bbbdf399` — 1 commit — exe `1496eafdb1d4` — first watchdog bypass; ported everywhere.
- `linux/3484a425-stalldump` @ `522a984f` — 3 commits — exe `-` — release stall dumper, builds; held until a freeze recurs.

## 4. Retained checkpoints — do not mutate

- `linux/3484a425-gpucuts` @ `c89b2a6e` — meeyao/3484a425 — 37 commits — exe `512952bf98a1` — deny-r1 keep (12.07 MH best at the time); `SEGMENT_SYNC=writes` r2 ~13.2 fps but cutscene damage; uav crashed once; deny+recheck switches carried into the next line.
- `linux/3484a425-blobfix` @ `dbfd3f2` — meeyao/3484a425 — 3 commits — exe `35983ccf78e3` — ID3DBlob UAF fix; `ge-meeyao-blobfix-r2-warm` reached controllable player, clamp errors gone; review 0 P0/P1 (promote); superseded by the next line.
- `linux/e4245f3c-12-gameplay-visuals` @ `d82fb10` — fxceless/e4245f3c — 5 commits — exe `3046b5e55f75` — old Phase 12 line; r3 reached the first 3D world frame then title int3; superseded by the meeyao line.

## 5. Legacy fxceless-base lines (superseded by the meeyao/3484a425 line; kept for history)

- `linux/085ee7c4-10a` @ `1d024507` — fxceless/085ee7c4 — 1 commit — exe `68b6dc402912` (staged `fxceless-085ee7c4/bin`) — Phase 10A Linux/GE-Proton overlay + watchdog hooks.
- `linux/085ee7c4-10b-pr1043-ambient` — fxceless/085ee7c4 — 5 commits — exe `68b6dc402912` — Phase 10B/10C ambient + pr-1043 ports.
- `linux/085ee7c4-10c-heap-pass-marked` — fxceless/085ee7c4 — 2 commits — exe `e5cfa9fe692c` — marked heap-pass port.
- `linux/085ee7c4-10c-nvidia-fixes` — fxceless/085ee7c4 — 9 commits — exe `d4231b13fc4c` — Phase 10C R3–R5 worker/heap fixes.
- `linux/085ee7c4-10c-sync-batch` — fxceless/085ee7c4 — 3 commits — exe `ea11554a79dd` — card sync batching.
- `linux/085ee7c4-11-visible-shaders` — fxceless/085ee7c4 — 19 commits — exe `8d81e6666c8b` — Phase 11 stale-view/partial-write fixes.
- `linux/4e17478b-9d` — fxceless/4e17478b — 9 commits — exe `30da7f306eae` (staged `fxceless-4e17478b/bin`) — Phase 9D memory-sync ports.
- `linux/4e17478b-9e` — fxceless/4e17478b — 11 commits — exe `8e84d20a50f7` — Phase 9E world/heap-sync ports.
- `linux/4e17478b-9f` — fxceless/4e17478b — 13 commits — exe `846154f9ee3c` — Phase 9F fast-world ports.
- `linux/main` @ `1d024507` — fxceless/085ee7c4 — 1 commit — same head as `linux/085ee7c4-10a` (Phase 10A overlay).

---

Notes: the `linux/3484a425-docs*` branches carry documentation only and are
merged into `linux/3484a425-next8`. Test evidence (run logs, results) stays
on the maintainer's machine and is not published.
