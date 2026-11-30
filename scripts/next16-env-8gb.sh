# The 8 GB preset for branch linux/3484a425-next16: everything in
# scripts/next16-env.sh, but internal 1280x720 on Series S. Use it on cards with less than 12 GB of VRAM. Source it from the
# repository root with exporting turned on:
#
#   set -a; . ./scripts/next16-env-8gb.sh; set +a
#
# Measured peak VRAM with these settings was about 8.5 GiB on a 12 GB card,
# so a real 8 GB card is not guaranteed to fit.

. ./scripts/next16-env.sh

# 0.667 = 1280x720 on Series S. The pool patches stay on: without them the
# game's Series S GPU pool is about 96 % full at this scale, and some boots
# crashed that full. They did not raise measured VRAM.
VICTORY_RENDER_SCALE=0.667
