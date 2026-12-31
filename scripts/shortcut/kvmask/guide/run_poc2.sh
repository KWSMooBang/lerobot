#!/usr/bin/env bash
# PoC v2 comp set (poc2/poc2.yaml from poc2/manifest.json; even start states of the formal PSG runs, seed 7,
# 5 actions per query): run_poc2.sh <gpu> <clients> <config> [<config> ...]   env: POC2_BATTERY (default poc2/poc2.yaml)
# One sc-bench run per config (configs.json), run id poc2-<config>, in $SC_GUIDE_OUT. Judge with poc2/judge.py.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
BAT=${POC2_BATTERY:-$HERE/poc2/poc2.yaml}
gpu=$1 k=$2; shift 2
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  rid="poc2-$c"
  echo "[$(date +%T)] start $rid gpu$gpu k$k spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$BAT" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "$rid" ) >>"$OUT/logs/$rid.log" 2>&1
  echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
done
