# DLSS, DLSS Frame Generation and Reflex

Ported from victory-nvidia (trustno1-coder/victory-nvidia @ 829188e9), which has
parts from DexNom/VIctory. Both are GPL. Everything is off by default. With the
switches off, no NVIDIA library is loaded, and the device, queues, swap chain,
present and memory are as before.

## Switches

| Switch | What it does |
|---|---|
| `VICTORY_DLSS=1` | DLSS Super Resolution records each FidelityFX upscale dispatch in place of our plain stretch. |
| `VICTORY_FRAMEGEN=1` | DLSS Frame Generation on our present. Reflex low latency is on while frame generation is on. |
| `VICTORY_FRAMEGEN_X=2..6` | Frames shown for each rendered frame (default 2). 0: ready but off. |
| `VICTORY_FRAMEGEN_UI=0` | Do not tag the Series S scene and interface planes. |
| `VICTORY_DLSS_MODE` | `quality` (default), `balanced`, `performance`, `ultraperformance`, `dlaa`. This is the scene scale for the title's FidelityFX path. On Series S, `dlaa` becomes `quality`. |
| `VICTORY_DLSS_PRESET` | `default`, `auto`, `e`, `f`, `j`, `k`, `l`, `m`. |
| `VICTORY_STREAMLINE_DIR` | The folder with `sl.interposer.dll`, its plugins and `nvngx_dlss*.dll`. |
| `VICTORY_STREAMLINE_LOG=<dir>` | Streamline writes its own verbose log there. |
| `VICTORY_DLSS_JITTER`, `VICTORY_DLSS_MV` | `x,y` multipliers, for sign or scale fixes. |
| `VICTORY_DLSS_REACTIVE=0` | Do not pass the reactive mask to DLSS. |
| `VICTORY_DLSS_RANGE=0` | Do not offer a mode at its maximum size when a driver override shrinks the optimal size. |

## How it works

- **Title path.** Our build's own patches make the title use its own temporal
  pass, which never calls FidelityFX. When Streamline offers DLSS or frame
  generation, the app leaves those patches out. It then patches the title's
  FidelityFX path in at the mode's scale (`apps/victory/src/upscaler_path.rs`).
  On this path, `VICTORY_RENDER_SCALE` is not used.
- **Upscale.** `victory_hle::modules::ffx` binds `ffxDispatch`. With the
  switches on, it also binds `ffxCreateContext` and `ffxDestroyContext`, to
  get the context flags and to free DLSS resources. DLSS records the upscale
  in the title's list (`crate::list::external`), and then the title's draw
  state is set again. If DLSS does not take the upscale, the stretch runs as
  before.
- **Frame generation inputs.** At each upscale, the depth and motion vectors
  are copied into textures of ours, four sets used in turn. When the list is
  submitted, that upscale becomes the latest one. The next present tags the
  copies in a fixed copy-destination state. On Series S, the present's own
  list also copies the scene plane and the interface plane, and tags them as
  the colour without the interface and the interface. The copies matter with
  `VICTORY_PRESENT_QUEUE=1`: the present queue reads them while the direct
  queue has already started rewriting the title's own textures.
- **Swap chain.** The swap chain is made through Streamline's factory proxy, on
  a queue made through its device proxy:
  - without the present queue, on the direct queue;
  - with `VICTORY_PRESENT_QUEUE=1`, on the swap chain's own queue.

  We use the native queues for all of our own work. With frame generation the
  swap chain has 4 back buffers instead of 2.
- **Logs.** Once a second the log shows "DLSS per frame: ..." and "DLSS Frame
  Generation: N presents with it on, M off, K frames shown by it". The log also
  shows the card's memory right before the first present with frame generation
  on, and 240 presents later.

The NVIDIA DLLs are never in this repository. They are loaded at run time,
after an Authenticode check, and nothing is downloaded.
