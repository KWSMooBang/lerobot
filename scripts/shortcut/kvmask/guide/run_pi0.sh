#!/usr/bin/env bash
# PSG-protocol evaluation of openpi's official π0 LIBERO checkpoint (registry id pi0off = openpi:pi0_libero,
# libero_ckpt/openpi_pi0_libero.py), no guidance: run ids psg-pi0 (LIBERO / PRO), psgpl-pi0 (LIBERO-Plus Layout),
# psgcf-pi0 (LIBERO-CF), so reach.py / tables.py list it as method "pi0" next to base / cag / psg.
#   run_pi0.sh <gpu> <clients> <which>      which = pro | pl | cf      env: PSG_BLOCKS=... (pro / cf only)
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
unset SC_GUIDE
gpu=$1 k=$2 which=$3
case $which in
  pro) bat=psg_protocol.yaml; rid=psg-pi0 ;;
  pl)  bat=psg_protocol_pl.yaml; rid=psgpl-pi0 ;;
  cf)  bat=psg_protocol_cf.yaml; rid=psgcf-pi0 ;;
  *) echo "which = pro | pl | cf"; exit 2 ;;
esac
only=()
[ -n "${PSG_BLOCKS:-}" ] && only=(--suites "$PSG_BLOCKS")
mkdir -p "$OUT/logs"
echo "[$(date +%T)] start $rid gpu$gpu k$k ${PSG_BLOCKS:-all}"
"$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt pi0off \
  --battery "$HERE/$bat" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
  --clients-per-gpu "$k" --run-id "$rid" "${only[@]}" >>"$OUT/logs/$rid.log" 2>&1
echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
