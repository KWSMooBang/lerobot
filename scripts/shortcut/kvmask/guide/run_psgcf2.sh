#!/usr/bin/env bash
# PSG-protocol LIBERO-CF evaluation (psg_protocol_cf.yaml, LIBERO-CF venv at $LIBERO_CF_DIR, PSG's blocks; 5 actions executed per query as openpi's LIBERO client):
#   run_psgcf.sh <gpu> <clients> <config> [<config> ...]        env: PSG_BLOCKS=CF-S,CF-O (default: all of the battery)
# One sc-bench run per config (configs.json), run id psgcf2-<config> (split off a running psgcf- queue; reach.py: its blocks replace psgcf-<config>'s), in $SC_GUIDE_OUT (default .../kvmask/guide/pro).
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
  echo "[$(date +%T)] start psgcf2-$c gpu$gpu k$k ${PSG_BLOCKS:-all} spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/psgcf2-$c.guide.json"; else unset SC_GUIDE; fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
      --battery "$HERE/psg_protocol_cf.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
      --clients-per-gpu "$k" --run-id "psgcf2-$c" "${only[@]}" ) >>"$OUT/logs/psgcf2-$c.log" 2>&1
  echo "[$(date +%T)] end psgcf2-$c rc=$? $(tail -n 1 "$OUT/logs/psgcf2-$c.log")"
done
