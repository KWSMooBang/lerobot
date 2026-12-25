#!/usr/bin/env bash
# Guidance baselines on CALVIN ABC->D (RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT; calvin/calvin_eval.py): the standard 1000
# 5-task chains, scene D, validation instructions, 5 actions per query, at most 480 steps per subtask (RLinf eval).
#   run_calvin.sh <gpu> <workers> <config> [<config> ...]     env: CALVIN_N (default 1000), CALVIN_START (0)
# <config> = a key of configs.json (base / cag / psg / ...); output $SC_CALVIN_OUT/<config>/ (resumable).
# venv: /data0/woosung/calvin/venv (overlay; pybullet). pybullet's EGL renderer takes EGL_VISIBLE_DEVICES = an EGL
# index, whose order differs from the CUDA order on this server: it is set to <gpu>'s EGL index (egl_device.py).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_CALVIN_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/paper_eval/calvin}
PY=${SC_CALVIN_PY:-/data0/woosung/calvin/venv/bin/python}
gpu=$1 w=$2; shift 2
mkdir -p "$OUT/logs"
export CUDA_VISIBLE_DEVICES=$gpu SC_GPU_LOCK_DIR=/nonexistent MUJOCO_GL=egl HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${SC_THREADS:-4} MKL_NUM_THREADS=${SC_THREADS:-4} OPENBLAS_NUM_THREADS=${SC_THREADS:-4}  # torch would start 128 threads per worker
export PYTHONPATH=$REPO/src:$REPO/scripts/shortcut/calvin:$REPO/scripts/shortcut  # the overlay venv has no lerobot (as phase27)
egl=$(cd "$REPO/scripts/shortcut" && "$REPO/.venv/bin/python" -c 'import egl_device; egl_device.use_nvidia_egl(); print(egl_device.visible_gpu_egl_index())')
[ "$egl" = "None" ] && { echo "no EGL device for gpu $gpu"; exit 1; }
export EGL_VISIBLE_DEVICES=$egl
for c in "$@"; do
  spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$c']; print('' if s is None else json.dumps(s))")
  echo "[$(date +%T)] start calvin-$c gpu$gpu (egl $egl) w$w spec=$spec"
  ( if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$c.guide.json"; else unset SC_GUIDE; fi
    cd "$REPO" && "$PY" scripts/shortcut/calvin/calvin_eval.py --out "$OUT/$c" --gpu "$gpu" --workers "$w" \
      --n "${CALVIN_N:-1000}" --start "${CALVIN_START:-0}" --videos 2 ) >>"$OUT/logs/$c.log" 2>&1
  echo "[$(date +%T)] end calvin-$c rc=$? $(tail -n 1 "$OUT/logs/$c.log")"
done
