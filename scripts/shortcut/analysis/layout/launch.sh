#!/usr/bin/env bash
# T044 stage 2: all 16 layouts (L00 first), 2 runs at once on GPU 0, stopped at 20 h (GPU-h cap).
#   launch.sh  → detached; log at <exp>/run.log
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=/outputs/VLA-shortcut-exps/experiments/libero_goal_layout
ACT=/data0/woosung/datasets/VLA-shortcut-exps/layout_acts
mkdir -p "$ACT"
ARGS=()
for L in L00 P01 P02 P03 P04 P05 P06 P07 P08 P09 N1 N2 N3 N4 N5 N6; do
  ARGS+=("$E/batteries/layout-$L.yaml:bench-pi05lib-layout-$L")
done
setsid nohup timeout 20h "$HERE/run.sh" /outputs/VLA-shortcut-exps 2 "$ACT" "${ARGS[@]}" > "$E/run.log" 2>&1 < /dev/null &
echo "launched pid $!"
