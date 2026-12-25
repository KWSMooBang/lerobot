#!/usr/bin/env bash
# KV-masking guidance on VLABench (official π0.5 VLABench/pi05-primitive-10task, track 1 in-distribution,
# 10 tasks x 50 fixed episodes, trial 0 = the official benchmark procedure; vlabench/vlabench_single.py).
#   run_vlabench.sh <gpu> <workers> <tag> ['<SC_GUIDE json>']   (no spec = unguided base)
#   SC_VLB_TASKS=a,b SC_VLB_EPISODES=0-19: a subset (default: all 10 tasks, episodes 0-49)
# venv: /data3/woosung/envs/vlabench_overlay (VLABench's mujoco 3.2.2 / dm_control on top of this repo's .venv).
# VLABench has three real cameras (cam1 front, cam2 side, cam3 wrist): thresh terms should list cam3 in
# thresh_regions (the default leaves it out, LIBERO's third camera is padding).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_VLABENCH_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/vlabench}
PY=${SC_VLABENCH_PY:-/data3/woosung/envs/vlabench_overlay/bin/python}
gpu=$1 w=$2 tag=$3 spec=${4:-}
mkdir -p "$OUT/logs"
export CUDA_VISIBLE_DEVICES=$gpu SC_GPU_LOCK_DIR=/nonexistent
if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$tag.guide.json"; else unset SC_GUIDE; fi
echo "[$(date +%T)] start $tag gpu$gpu w$w spec=$spec"
cd "$REPO"
"$PY" scripts/shortcut/vlabench/vlabench_single.py run --root "$OUT" --tag "$tag" --gpu "$gpu" --workers "$w" \
  --episodes "${SC_VLB_EPISODES:-0-49}" ${SC_VLB_TASKS:+--tasks "$SC_VLB_TASKS"} >"$OUT/logs/$tag.log" 2>&1
"$PY" scripts/shortcut/vlabench/vlabench_single.py summarize --root "$OUT" --tag "$tag" >"$OUT/logs/$tag.summary.log" 2>&1
echo "[$(date +%T)] end $tag"
