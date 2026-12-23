#!/usr/bin/env bash
# KV-masking guidance on LIBERO-PRO position (object relocation): one sc-bench run per config in configs.json.
#   run_pro.sh <gpu> <clients> <config> [<config> ...]     (configs run one after another on that GPU)
# Runs bench/core/runner.py with the worktree venv's python directly: the sc-bench wrapper's
# `uv run --extra shortcut-bench` re-syncs .venv to that extra only (drops transformers etc.).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2; shift 2
mkdir -p "$OUT/logs"
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json,sys; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start $c gpu$gpu k$k spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/pro_position.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock \
      --clients-per-gpu "$k" --run-id "pos-$c" ) >"$OUT/logs/$c.log" 2>&1
  echo "[$(date +%T)] end $c rc=$? $(tail -1 "$OUT/logs/$c.log")"
done
