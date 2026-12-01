#!/usr/bin/env bash
# T040 stage 2 (config A, ≤ 15 GPU-h on GPU 1, approved 2026-12-01). Each piece via run_gpu.sh (lock + ledger
# /outputs/VLA-shortcut-exps/vpd/gpu_time_stage2.tsv).
#   scripts/shortcut/vpd/stage2.sh stores | sweep | main <coeff>
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=$PWD/.venv312/bin/python
V=scripts/shortcut/vpd
export T040_LEDGER=/outputs/VLA-shortcut-exps/vpd/gpu_time_stage2.tsv
BIG=/data0/woosung/datasets/VLA-shortcut-exps/vpd/stage2
LOG=/outputs/VLA-shortcut-exps/vpd/stage2/logs
mkdir -p $BIG $LOG
what=${1:?stores|sweep|main}
case $what in
  stores)
    for s in heldout train goal_train cand31_new cand31_fallback basket l90_lscene; do
      $V/run_gpu.sh store_$s $PY $V/build_store.py --set $s > $LOG/store_$s.log 2>&1 || { echo "store $s failed"; exit 1; }
    done ;;
  sweep)
    for c in ${SWEEP:-2e-6 6e-6 2e-5 6e-5 2e-4}; do
      $V/run_gpu.sh sweep_$c $PY $V/train_store.py --coeff-imp $c --steps 5000 --batch 16 --eval-every 500 \
        --final-eval-sets heldout --out $BIG/sweep/imp$c > $LOG/sweep_$c.log 2>&1 || echo "sweep $c failed"
    done ;;
  main)
    c=${2:?coeff}
    $V/run_gpu.sh main_$c $PY $V/train_store.py --coeff-imp $c --steps 50000 --batch 16 --eval-every 1000 \
      --save-every 5000 --final-eval-sets heldout,goal_train,cand31_new,cand31_fallback,basket,l90_lscene \
      --max-hours ${MAX_H:-9} --out $BIG/main/imp$c > $LOG/main_$c.log 2>&1 ;;
esac
