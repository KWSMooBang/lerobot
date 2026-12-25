#!/usr/bin/env bash
# Flip-set PoC (flip_set.yaml: dev-set episodes base failed and PSG / th05_p2_all solved, + all-fail and base-success controls):
#   run_flip.sh <gpu> <clients> <config> [<config> ...]     one sc-bench run per config (configs.json), run id flip-<config>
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
  echo "[$(date +%T)] start flip-$c gpu$gpu k$k ${PSG_BLOCKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/flip-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/flip_set.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "flip-$c" "${only[@]}" ) >>"$OUT/logs/flip-$c.log" 2>&1
  echo "[$(date +%T)] end flip-$c rc=$? $(tail -n 1 "$OUT/logs/flip-$c.log")"
done
