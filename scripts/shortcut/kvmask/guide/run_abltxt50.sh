#!/usr/bin/env bash
# ko_cam1 text-split ablation (abl_text50.yaml: PP-O tasks 0,6,7,8,9 and PP-S tasks 1,4, start states 0-49, seed 7,
# 5 actions per query as the PSG protocol): run_abltxt50.sh <gpu> <clients> <config> [<config> ...]
# Two sc-bench runs per config: abltxt50-<config>-O (PP-O) and abltxt50-<config>-S (PP-S), in $SC_GUIDE_OUT.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2; shift 2
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  for part in "O PP-O 0,6,7,8,9" "S PP-S 1,4"; do
    set -- $part; tag=$1 blk=$2 tasks=$3
    rid="abltxt50-$c-$tag"
    echo "[$(date +%T)] start $rid gpu$gpu k$k spec=$spec"
    ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
      "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
        --battery "$HERE/abl_text50.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
        --clients-per-gpu "$k" --run-id "$rid" --suites "$blk" --tasks "$tasks" ) >>"$OUT/logs/$rid.log" 2>&1
    echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
  done
done
