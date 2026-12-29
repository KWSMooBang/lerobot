#!/usr/bin/env bash
# VLABench evaluation tracks, official evaluator protocol + metrics (vlabench/vlabench_track.py):
#   run_vlabench_track.sh <gpu> <workers> <method> <track> [<track> ...]
#   method: base | a configs.json name (SC_GUIDE spec)     tracks: track_1_in_distribution ... track_6_unseen_texture
#   env SC_VLB_TASKS=a,b / SC_VLB_EPISODES=0-9: a subset
# Output: $SC_VLABENCH_OUT (default .../paper_eval/vlabench_tracks)/<track>/<method>/<task>__eNN.json
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_VLABENCH_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/paper_eval/vlabench_tracks}
PY=${SC_VLABENCH_PY:-/data3/woosung/envs/vlabench_overlay/bin/python}
gpu=$1 w=$2 m=$3; shift 3
mkdir -p "$OUT/logs"
export CUDA_VISIBLE_DEVICES=$gpu SC_GPU_LOCK_DIR=/nonexistent OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
if [ "$m" != base ]; then
  spec=$("$REPO/.venv/bin/python" -c "import json; print(json.dumps(json.load(open('$HERE/configs.json'))['$m']))")
  export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$m.guide.json"
else
  unset SC_GUIDE
fi
cd "$REPO"
for t in "$@"; do
  echo "[$(date +%T)] start $m $t gpu$gpu w$w"
  "$PY" scripts/shortcut/vlabench/vlabench_track.py run --root "$OUT" --tag "$m" --track "$t" --gpu "$gpu" \
    --workers "$w" --episodes "${SC_VLB_EPISODES:-0-49}" ${SC_VLB_TASKS:+--tasks "$SC_VLB_TASKS"} \
    >>"$OUT/logs/$m.$t.log" 2>&1
  echo "[$(date +%T)] end $m $t rc=$?"
done
