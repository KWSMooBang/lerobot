#!/usr/bin/env bash
# LIBERO-PRO Object position subset of pro_position.yaml (250 ep: swap, x/y 0.2-0.3 x 10 tasks x 5), same runner
# settings as the pos-* runs (default action steps), paired with pos-base / pos-ko_wall:
#   run_posobj.sh <gpu> <clients> <config> [<config> ...]      run id pos-<config>
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2; shift 2
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start pos-$c gpu$gpu k$k spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/pos-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/pro_position.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock \
      --clients-per-gpu "$k" --run-id "pos-$c" --suites libero_object ) >>"$OUT/logs/pos-$c.log" 2>&1
  echo "[$(date +%T)] end pos-$c rc=$? $(tail -n 1 "$OUT/logs/pos-$c.log")"
done
