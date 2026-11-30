# Runtime settings for branch linux/3484a425-next16: the recommended
# 12 GB preset (native 1920x1080 internal on Series S), as used for the
# measurements in README.md. Source it from the repository root with
# exporting turned on:
#
#   set -a; . ./scripts/next16-env.sh; set +a
#
# For cards with less VRAM, source scripts/next16-env-8gb.sh instead.
# Pass `--console series-s` to victory.exe as well (see README.md, Run).
# The maintainer's diagnostics (frame logs, stall dumps, GPU meters, MangoHud)
# and test-harness keys are left out. Most VICTORY_* switches here are off by
# default in the code; the comments name what each group does.
#
# Fullscreen and mouse are off here; see README.md, Fullscreen, mouse and
# controls. To turn them on, add for example:
#   VICTORY_FULLSCREEN=1
#   VICTORY_MOUSE=1
#   VICTORY_MOUSE_WARP=0

# Wine DLLs: vkd3d-proton, DXVK and Microsoft's d3dcompiler_47.dll.
WINEDLLOVERRIDES='d3d12=n;d3d12core=n;dxgi=n;d3d11=n;d3dcompiler_47=n'
VKD3D_CONFIG='descriptor_heap,pipeline_library_app_cache'
VKD3D_DISABLE_EXTENSIONS='VK_NV_raw_access_chains'

# Internal 3D resolution: 1.0 = 1920x1080 on Series S. The game's fixed
# Series S memory pools are too small for that, so two loader patches
# enlarge them: pool[2] from 1,277 to 2,048 MiB and the transient render
# target heap from 4,752 to 11,360 pages of 64 KiB.
VICTORY_RENDER_SCALE=1.0
VICTORY_TITLE_POOL_PATCH=1
VICTORY_SERIES_S_POOL2_MB=2048
VICTORY_SERIES_S_RT_PAGES=11360

# Runtime switches from upstream's 8 GB preset, kept in both presets.
# TEXTURE_DROP_MIPS=2 drops the two largest mip levels; 0 (full-size
# textures) has not been measured yet. Leave VICTORY_RESOLUTION unset.
VICTORY_TEXTURE_DROP_MIPS=2
VICTORY_ASYNC_SUBMIT=1
VICTORY_QUEUE2=1
VICTORY_INDIRECT_WINDOW=1
VICTORY_INDIRECT_WINDOW_DRAWS=1
VICTORY_INDIRECT_GATHER=1
VICTORY_CLAMP_WAITS=0
VICTORY_JOIN_PARTS=1
VICTORY_BACK_OWN_VIEW=1
VICTORY_GUARD_HOLES_FRAME=2
VICTORY_HEAP_WORKER=1
VICTORY_ALIAS_ONCE=1
VICTORY_TEXTURE_NO_WAIT=1
VICTORY_COPY_PLAIN=1
VICTORY_SKIP_WC_COMPARE=1
VICTORY_WIDE_TEXTURES=1
VICTORY_DISK_CORES=slow
VICTORY_XMEM_PERSISTENT_VIEW=1
VICTORY_CULL_NONE=rectlist

# The game's 30-second GPU watchdog fires during slow loading; turn it off.
VICTORY_NO_WATCHDOG=1

# Shader resources typed from each shader's own descriptor table, and
# integer views for the shaders that use typed integer atomics.
VICTORY_DESC_TABLE=1
VICTORY_UINT_ATOMIC_VIEWS=1

# Loops the console's compiler closes from more than one place get one
# latch block each, so vkd3d-proton's shader compiler no longer hangs on
# them (it used to on four compute pipelines).
VICTORY_SHADER_ONE_LATCH=1

# The three ray-traced shadow pipelines stay off: this preset does not
# use ray tracing. (fdd56d97a806bcca, a prop pipeline that used to hang,
# compiles with VICTORY_SHADER_ONE_LATCH=1 and is no longer on the list.)
VICTORY_DENY_PIPELINES='a1b20bc47e3c9597,e8c962358d862e3f,559d9f0184e15fe3'
# Skip the 1,000 CS_RaytracingResolve pipelines of
# scripts/deny-raytracing-resolve.txt. Running them cost about 3.5 fps at
# 1080p (13.2 against 16.8 fps in the cell, mostly in our sync work); skipped,
# their tiles keep old contents, which shows as white blotches on boat hulls.
VICTORY_DENY_PIPELINES_FILE="$PWD/scripts/deny-raytracing-resolve.txt"

# Map the title's remapped pages one by one instead of merging neighbours
# into one view: merged views remapped pages under the title's reads (VEH
# retries) and went with early boot crashes; per-page mapping costs no
# measurable frame rate at 1080p.
VICTORY_REMAP_COALESCE=0

# Copy the water height and displacement maps that shaders write back into
# the title's memory: the boat physics reads them on the CPU, and without
# this copy boats sink through the water (first boat mission fails).
VICTORY_TEXTURE_BACK=1

# Draws, views and video planes.
VICTORY_PIPELINE_WAIT_MS=0
VICTORY_VIEW_GUARD=0
VICTORY_VIEW_KNOWN=1
VICTORY_MOVIE_PLANE=1
VICTORY_VIDEO_PLANES=1
VICTORY_WARM_BLOCK_SECS=120
VICTORY_PAGE_WRITES=1

# Lighting stand-ins and dispatch packing.
VICTORY_DISPATCH_SPREAD=0
VICTORY_BVH_NO_HIT=1
VICTORY_AMBIENT='estimate:0.8:0.08'
VICTORY_AMBIENT_AIR=1.5
VICTORY_AMBIENT_MOST=1
VICTORY_AMBIENT_ONCE=1
VICTORY_AMBIENT_SCRUB_VIOLET=1
VICTORY_AMBIENT_CLEAN=1
VICTORY_AMBIENT_SHOULDER=4.0
VICTORY_AMBIENT_TRUE_DEPTH=1
VICTORY_AMBIENT_CELLS=full
VICTORY_AMBIENT_KEY='0.18:6:room:air:geo'
VICTORY_AMBIENT_OUTSIDE='0.8:0.04'
VICTORY_AMBIENT_ROOM_HOLD=0.1
VICTORY_AMBIENT_SPECULAR='1,0,room'
VICTORY_AMBIENT_REFLECT='2.5,room'
# Outside rooms by day, the game's own diffuse light instead of the
# estimate (no milky washout); the estimate stays indoors and at night.
VICTORY_AMBIENT_DAY='0.06:0.12:geo'
VICTORY_SYNC_BARRIER=1

# Fewer copies and views per frame; a fix for a lookup loop in the game.
VICTORY_MERGE_RUNS=4096
VICTORY_WINE_WRITES=1
VICTORY_FILLS_PLAIN=1
VICTORY_KNOWN_VIEWS=1
VICTORY_FIX_ENTITY_LOOKUP=1

# Descriptor heaps.
VICTORY_DYNAMIC_SLOTS=524288
VICTORY_SYNC_HEAPS_MT=1
VICTORY_HEAP_PASS_MARKED=1

# Pipeline warm-up after boot.
VICTORY_WARM_AFTER_WORKERS=2
VICTORY_WARM_AFTER_SECS=20

# Stale views on walls and photos.
VICTORY_VIEW_RECHECK=16
VICTORY_REFRESH_COMPARE=1

# Audio: XMA voice refill fix.
VICTORY_XMA_REFILL=1

# Shader translator optimizations.
VICTORY_SHADER_IDIOM=1
VICTORY_SHADER_FAST_BITS=24
VICTORY_SHADER_BOUNDED_LOOPS=1
VICTORY_SHADER_WIDE_SBUF=1
VICTORY_SHADER_SCOPED_BARRIER=1
VICTORY_SHADER_CODE_TABLE=1
VICTORY_SHADER_WAVE64=barrier
VICTORY_SHADER_QUAD_READ=1
VICTORY_LDS_FLAGS=1

# Cold start: how long a frame may wait for pipelines.
VICTORY_PIPELINE_WAIT_COMPUTE=16000
VICTORY_PIPELINE_WAIT_FRAME_MS=14000
VICTORY_PIPELINE_EARLY_COMPUTE=4096
VICTORY_PIPELINE_URGENT_WORKERS=10

# Ports from other forks (mesh launch, skipped dead passes, depth and 16-bit fixes).
VICTORY_MESH_LAUNCH=1
VICTORY_SKIP_RT_SKIN=1
VICTORY_LEAVE_OUT='02384a60fda6f2d0,731a39171b568298'
VICTORY_EARLY_DEPTH=1
VICTORY_SDWA_SEXT=1
VICTORY_HALF_VIEWS=1
VICTORY_SAMPLER_ORDER=1
VICTORY_RAW_VIEW_CLAMP=1

# Black textures and flicker.
VICTORY_KEEP_SHOWN=2
VICTORY_SHOW_NEW_LATER=1
VICTORY_TEXTURE_NO_WAIT_MAPPED=1
VICTORY_TEXTURE_PARTIAL_RETRY=8
# Partly loaded textures are drawn from the mip levels that are loaded
# instead of as black tiles (distant ground in the open world).
VICTORY_TEXTURE_PARTIAL_MINLOD=1
VICTORY_PLACE_RETRY_FRAMES=60
VICTORY_BAKE_SOURCES=1
# The idle VRAM sweep runs only while the texture queue refuses slots and
# less than 1 GiB is free; it then evicts what was idle for 30 s.
VICTORY_SWEEP_FREE_MB=1024
VICTORY_VRAM_IDLE_MS=30000
# The texture queue may fill VRAM up to 94 % of the budget (the rest stays
# for buffers and windows), so open-world textures find room.
VICTORY_TEXTURE_ROOM_PERCENT=94

# CPU-side submission cuts, more shader translator fixes, and windows of
# game memory kept in VRAM (1280 MB cap, at most 768 MB for plain buffers;
# next14's 2048 MB left too little room for textures in the open world).
VICTORY_OWN_SKIP_HEAP_SYNC=1
VICTORY_BURY_ASYNC=1
VICTORY_SWEEP_ASYNC=1
VICTORY_SHADER_DERIV_QUADS=1
VICTORY_PAIRED_LDS_SYNC=1
VICTORY_WRITELANE_ALL=1
VICTORY_CARD_WINDOWS_MB=1280
VICTORY_CARD_WINDOWS_PLAIN_MB=768

# The swap chain presents from a queue of its own, so the game's own
# submissions no longer wait behind each Present.
VICTORY_PRESENT_QUEUE=1

# Less copying of game memory each frame: a refresh takes again only the
# 4 KiB parts of a page that were written, a copy's refresh looks only at
# pages written since it took them, and empty command lists are closed
# later on the game's own thread instead of on the submitting thread.
VICTORY_PAGE_PARTS=1
VICTORY_SHADOW_FAST=1
VICTORY_LAZY_CLOSE=1

# Console wave64 compute programs folded exactly onto 32-lane host waves
# (two console lanes per host lane) when no cheaper exact form takes them,
# and always before an approximate or paired form (82 of the game's
# programs, among them the hair and shadow masks: no more mosaic on hair).
# CS_HairTileClassify is folded first, as in the run that cleared the
# hair mosaic. Folding everything first cost card time and spills.
VICTORY_WAVE_FOLDED=late
VICTORY_WAVE_FOLDED_FIRST=CS_HairTileClassify

# Fewer per-frame costs: the console's waterfall loops over per-lane
# descriptors become one pass with each lane's own descriptor, refresh
# compares are spread across threads, and indirect-argument clamp passes
# are batched, also across waits.
VICTORY_SPLIT_WATERFALL=1
VICTORY_WIDE_COMPARE=2
VICTORY_CLAMP_BATCH=across

# Refreshes of game memory kept on the card: a written 4 KiB part whose
# hash matches the copy's is left without reading the copy
# (VICTORY_REFRESH_PREFILTER=1); our own landing writes are noted by the
# 4 KiB parts they write instead of whole 64 KiB pages
# (VICTORY_OWN_PART_NOTES=1); and a submission asks about its view memory
# once, in one hold, after which the refreshes are answered under a shared
# lock instead of all waiting on one journal lock (VICTORY_JOURNAL_SPLIT=1).
# Together +6.7 % standing and +18.7 % walking at 1080p (README.md).
VICTORY_REFRESH_PREFILTER=1
VICTORY_OWN_PART_NOTES=1
VICTORY_JOURNAL_SPLIT=1

# DLSS, DLSS Frame Generation and Reflex are off here. To try them, see
# README.md (DLSS and Frame Generation) and docs/dlss.md: you supply
# NVIDIA's Streamline DLLs yourself; none are in this repository.
