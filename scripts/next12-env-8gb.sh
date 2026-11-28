# The 8 GB preset for branch linux/3484a425-next12: everything in
# scripts/next12-env.sh, but internal 1280x720 on Series S and no pool
# patches. Use it on cards with less than 12 GB of VRAM. Source it from the
# repository root with exporting turned on:
#
#   set -a; . ./scripts/next12-env-8gb.sh; set +a
#
# Measured peak VRAM with these settings was about 8.8 GiB on a 12 GB card,
# so a real 8 GB card is not guaranteed to fit.

. ./scripts/next12-env.sh

# 0.667 = 1280x720 on Series S. That fits the game's own memory pools, so
# the pool patches stay off.
VICTORY_RENDER_SCALE=0.667
unset VICTORY_TITLE_POOL_PATCH VICTORY_SERIES_S_POOL2_MB VICTORY_SERIES_S_RT_PAGES
