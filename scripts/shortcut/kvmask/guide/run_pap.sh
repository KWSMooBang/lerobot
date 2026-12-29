#!/usr/bin/env bash
# PSG-protocol formal runs for the paper-figure experiments (psg_protocol.yaml, 5 actions per query):
#   run_pap.sh <gpus> <clients> <blocks> <config> [<config> ...]     e.g. run_pap.sh 1,6 4 PP-O,PT-O,L-O kow_noinstr
# One sc-bench run per config, run id pap-<config> (pap-<config>-<tag> with PAP_TAG), in $SC_GUIDE_OUT.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpus=$1 k=$2 blocks=$3; shift 3
mkdir -p "$OUT/logs"
for c in "$@"; do
  rid="pap-$c${PAP_TAG:+-$PAP_TAG}"
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start $rid gpus$gpus k$k $blocks spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/psg_protocol.yaml" --out-root "$OUT" --gpus "$gpus" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "$rid" --suites "$blocks" ) >>"$OUT/logs/$rid.log" 2>&1
  echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
done
