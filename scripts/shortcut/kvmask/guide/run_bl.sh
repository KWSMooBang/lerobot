#!/usr/bin/env bash
# PSG-protocol evaluation of the re-implemented training-free baselines on the official π0.5 LIBERO checkpoint
# (kvmask/baseline_hooks.py): ContrastFlow (arXiv 2612.27445; ω 2, ρ 15 % per camera, layer 12, step 0 unguided,
# attention-sink positions = majority of the released LIBERO-PRO register masks) and instruction write-back
# (arXiv 2612.14234; r 0.45, rule-based neutral prompt). Run ids psg-<m> (LIBERO / PRO), psgpl-<m> (LIBERO-Plus
# Layout), psgcf-<m> (LIBERO-CF), so reach.py / tables.py list them as methods next to base / cag / psg.
#   run_bl.sh <gpu> <clients> <cflow|wback> <pro|pl|cf>      env: PSG_BLOCKS=PP-S,PP-O (pro / cf only)
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
gpu=$1 k=$2 m=$3 which=$4
case $m in
  cflow) spec='{"contrastflow": {"omega": 2.0, "rho": 0.15, "layer": 12, "cameras": [0, 1], "zero_init_k": 1, "register": "/data3/woosung/ext/cf_register_libero_majority.pt"}}' ;;
  wback) spec='{"writeback": {"r": 0.45}}' ;;
  *) echo "method = cflow | wback"; exit 2 ;;
esac
case $which in
  pro) bat=psg_protocol.yaml; rid=psg-$m ;;
  pl)  bat=psg_protocol_pl.yaml; rid=psgpl-$m ;;
  cf)  bat=psg_protocol_cf.yaml; rid=psgcf-$m ;;
  *) echo "which = pro | pl | cf"; exit 2 ;;
esac
only=()
[ -n "${PSG_BLOCKS:-}" ] && only=(--suites "$PSG_BLOCKS")
mkdir -p "$OUT/logs"
export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"
echo "[$(date +%T)] start $rid gpu$gpu k$k ${PSG_BLOCKS:-all} spec=$spec"
"$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi05off \
  --battery "$HERE/$bat" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
  --clients-per-gpu "$k" --run-id "$rid" "${only[@]}" >>"$OUT/logs/$rid.log" 2>&1
echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
