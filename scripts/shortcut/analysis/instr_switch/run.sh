#!/usr/bin/env bash
# T043: sc-bench runs on VGI-102 GPU 4 (RTX 4090) under one flock of its queue lock, up to P runs at once
# (each run = its own single-mode policy server + 1 env worker; servers share the GPU).
#   run.sh <out-root> <P> <battery.yaml>:<run_id> [...]
# Env as the earlier VGI-102 LIBERO runs: OPENBLAS_CORETYPE=ZEN, LIBERO env fix (default), n_action_steps 10,
# 300 steps, seed 7, all videos, --record-activations (<run_dir>/activations).
set -uo pipefail
ROOT=$1 P=$2
shift 2
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
LOCK=/queue/locks/GPU-d19c8ade-23eb-a3ae-66fc-e81bd1b1d651.lock
export OPENBLAS_CORETYPE=ZEN HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 UV_PYTHON=3.12
cd "$WT" || exit 1
exec 9>>"$LOCK"
echo "== $(date -Is) waiting for $LOCK"
flock 9
echo "== $(date -Is) GPU 4 lock held; repo $(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
one() {
  local bat=${1%%:*} run=${1##*:}
  echo "== $(date -Is) start $run"
  scripts/shortcut/bench/sc-bench --ckpt pi05lib --battery "$bat" --run-id "$run" --gpus 4 --no-gpu-lock \
    --record-activations --out-root "$ROOT" > "$ROOT/runs/$run.log" 2>&1
  echo "== $(date -Is) end $run exit=$?"
}
mkdir -p "$ROOT/runs"
for spec in "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do wait -n; done
  one "$spec" &
  sleep 20  # stagger model loads
done
wait
echo "== $(date -Is) all done"
