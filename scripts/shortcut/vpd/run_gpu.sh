#!/usr/bin/env bash
# T040: run one command on GPU 1 under the queue lock and log its wall time (GPU-h ledger).
#   scripts/shortcut/vpd/run_gpu.sh <tag> <command ...>
# Human approval 2026-12-01: VGI-102 GPU 1 for the smoke, <= 0.5 GPU-h. GPU 0 is not used.
set -uo pipefail
TAG=$1; shift
LOCK=/queue/locks/GPU-464336e4-7e13-f6c4-5951-2221e727ef58.lock  # GPU 1
LEDGER=${T040_LEDGER:-/outputs/VLA-shortcut-exps/vpd/gpu_time.tsv}
mkdir -p "$(dirname "$LEDGER")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OPENBLAS_CORETYPE=SkylakeX HF_HUB_OFFLINE=1
export HF_DATASETS_CACHE=/data0/woosung/datasets/VLA-shortcut-exps/libero/hf_cache
COMMIT=$(git -C "$(dirname "$0")" rev-parse --short HEAD)
exec 9>"$LOCK"
echo "[run_gpu] $TAG waiting for the GPU 1 lock" >&2
flock 9
t0=$(date +%s)
echo "[run_gpu] $TAG start $(date '+%F %T') commit $COMMIT" >&2
"$@"
rc=$?
t1=$(date +%s)
printf '%s\t%s\t%s\t%d\t%d\t%s\n' "$TAG" "$(date -d @$t0 '+%F %T')" "$(date -d @$t1 '+%F %T')" $((t1 - t0)) $rc "$COMMIT" >> "$LEDGER"
awk -F'\t' '{s+=$4} END {printf "[run_gpu] T040 GPU-h so far: %.3f\n", s/3600}' "$LEDGER" >&2
exit $rc
