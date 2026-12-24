#!/usr/bin/env bash
# PSG-protocol evaluation (psg_protocol.yaml, PSG's blocks; 5 actions executed per query as openpi's LIBERO client):
#   run_psg.sh <gpu> <clients> <config> [<config> ...]        env: PSG_BLOCKS=PP-O,PP-G (default: all of the battery)
# One sc-bench run per config (configs.json), run id psg3-<config> (blocks split off a running psg-<config> queue: reach.py lets its blocks replace psg-<config>'s), in $SC_GUIDE_OUT (default .../kvmask/guide/pro).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2; shift 2
only=()
[ -n "${PSG_BLOCKS:-}" ] && only=(--suites "$PSG_BLOCKS")
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start psg3-$c gpu$gpu k$k ${PSG_BLOCKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/psg3-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/psg_protocol.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "psg3-$c" "${only[@]}" ) >>"$OUT/logs/psg3-$c.log" 2>&1
  echo "[$(date +%T)] end psg3-$c rc=$? $(tail -n 1 "$OUT/logs/psg3-$c.log")"
done
