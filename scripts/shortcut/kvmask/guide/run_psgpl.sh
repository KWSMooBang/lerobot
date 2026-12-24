#!/usr/bin/env bash
# PSG-protocol LIBERO-Plus Layout (PL) evaluation (psg_protocol_pl.yaml; LIBERO-Plus at $SC_LIBERO_PLUS_ROOT run by the LIBERO-PRO venv via plus_worker.py; 5 actions per query):
#   run_psgpl.sh <gpu> <clients> <config> [<config> ...]        env: PSG_TASKS=0-99 (default: all 1,525)
# One sc-bench run per config (configs.json), run id psgpl-<config>, in $SC_GUIDE_OUT (default .../kvmask/guide/pro).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2; shift 2
only=()
[ -n "${PSG_TASKS:-}" ] && only=(--tasks "$PSG_TASKS")
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start psgpl-$c gpu$gpu k$k tasks=${PSG_TASKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/psgpl-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/psg_protocol_pl.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "psgpl-$c" "${only[@]}" ) >>"$OUT/logs/psgpl-$c.log" 2>&1
  echo "[$(date +%T)] end psgpl-$c rc=$? $(tail -n 1 "$OUT/logs/psgpl-$c.log")"
done
