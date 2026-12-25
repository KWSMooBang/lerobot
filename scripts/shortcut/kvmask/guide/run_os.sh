#!/usr/bin/env bash
# PSG Table 2 (performance by target displacement): block OS-G (psg_protocol_os.yaml; the requested object is moved
# to the block's place by sim.ProEnv._relocate, every episode records reloc_dist_m), run id psgos-<method>;
# displacement.py bins the scenes by distance.
#   run_os.sh <gpu> <clients> <method>     method = a configs.json name (base / cag / psg), cflow, wback, or pi0
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
gpu=$1 k=$2 m=$3
ckpt=pi05off
case $m in
  cflow) spec='{"contrastflow": {"omega": 2.0, "rho": 0.15, "layer": 12, "cameras": [0, 1], "zero_init_k": 1, "register": "/data3/woosung/ext/cf_register_libero_majority.pt"}}' ;;
  wback) spec='{"writeback": {"r": 0.45}}' ;;
  pi0) spec=''; ckpt=pi0off ;;
  *) spec=$("$REPO/.venv/bin/python" -c "import json; s=json.load(open('$HERE/configs.json'))['$m']; print('' if s is None else json.dumps(s))") || exit 2 ;;
esac
rid=psgos-$m
mkdir -p "$OUT/logs"
if [ -n "$spec" ]; then export SC_GUIDE="$spec" SC_GUIDE_LOG="$OUT/logs/$rid.guide.json"; else unset SC_GUIDE; fi
echo "[$(date +%T)] start $rid gpu$gpu k$k ckpt=$ckpt spec=$spec"
"$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt "$ckpt" \
  --battery "$HERE/psg_protocol_os.yaml" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock --n-action-steps 5 \
  --clients-per-gpu "$k" --run-id "$rid" >>"$OUT/logs/$rid.log" 2>&1
echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
