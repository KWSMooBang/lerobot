#!/usr/bin/env bash
# Model-agnostic KV-masking guidance (kvmask/guide_any) on LIBERO-PRO position, models with per-suite weights.
#   run_agnostic.sh <model ckpt_id> <gpu> <clients> <config> [<config> ...]   (configs from configs_agnostic.json)
# One sc-bench run per (config, suite): run id <model>-<config>-<suite short>, out-root .../guide/agnostic.
# The policy server loads the suite's weights (SC_SERVE_SUITE); single-row server (--server-batch 1).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/agnostic}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
model=$1 gpu=$2 k=$3; shift 3
SUITES=${SC_AGN_SUITES:-libero_object libero_goal}
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs_agnostic.json'))['$c']; print('' if s is None else json.dumps(s))")
  for suite in $SUITES; do
    rid="$model-$c-${suite#libero_}"
    echo "[$(date +%T)] start $rid gpu$gpu k$k spec=$spec"
    ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
      export SC_SERVE_SUITE=$suite
      "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt "$model" \
        --battery "$HERE/agnostic_position.yaml" --suites "$suite" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock \
        --clients-per-gpu "$k" --server-batch 1 --run-id "$rid" ) >"$OUT/logs/$rid.log" 2>&1
    echo "[$(date +%T)] end $rid rc=$? $(tail -1 "$OUT/logs/$rid.log")"
  done
done
