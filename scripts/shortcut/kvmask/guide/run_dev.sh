#!/usr/bin/env bash
# Method-selection dev set (dev_protocol.yaml: every PSG block but PL, start states 0-4; 5 actions executed per query as openpi's LIBERO client):
#   run_dev.sh <gpu> <clients> <config> [<config> ...]        env: PSG_BLOCKS=PP-O,CF-S (default: all of the battery)
# One sc-bench run per config (configs.json), run id dev-<config>, in $SC_GUIDE_OUT (default .../kvmask/guide/pro).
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
  echo "[$(date +%T)] start dev-$c gpu$gpu k$k ${PSG_BLOCKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/dev-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/dev_protocol.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "dev-$c" "${only[@]}" ) >>"$OUT/logs/dev-$c.log" 2>&1
  echo "[$(date +%T)] end dev-$c rc=$? $(tail -n 1 "$OUT/logs/dev-$c.log")"
done
