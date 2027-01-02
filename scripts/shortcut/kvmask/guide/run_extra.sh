#!/usr/bin/env bash
# LIBERO-PRO Object / Semantic / Environment (pro) or LIBERO-Plus camera / robot / language / light / texture / noise
# (plus) blocks from gen_psg_blocks_extra.py, PSG rollout protocol (5 actions per query):
#   run_extra.sh <gpu> <clients> <pro|plus> <config> [<config> ...]      env: EXTRA_BLOCKS=PO-S,PX-CAM (default: all)
# One sc-bench run per config (configs.json; base = no guidance), run id <pro|plus>x-<config>, in $SC_GUIDE_OUT.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2 which=$3; shift 3
case $which in pro) bat=$HERE/psg_protocol_pro_extra.yaml ;; plus) bat=$HERE/psg_protocol_plus_extra.yaml ;; *) echo "pro|plus"; exit 2 ;; esac
only=()
[ -n "${EXTRA_BLOCKS:-}" ] && only=(--suites "$EXTRA_BLOCKS")
mkdir -p "$OUT/logs"
for c in "$@"; do
  rid=${which}x-$c
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start $rid gpu$gpu k$k ${EXTRA_BLOCKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$bat" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "$rid" "${only[@]}" ) >>"$OUT/logs/$rid.log" 2>&1
  echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
done
