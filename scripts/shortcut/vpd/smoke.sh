#!/usr/bin/env bash
# T040 stage-1 smoke on GPU 1 (≤ 0.5 GPU-h total, approved 2026-12-01). Each piece goes through run_gpu.sh
# (queue lock + ledger). Schedules use the real run's length (--schedule-steps 50000), so the smoke sees the
# first steps of the real lr / p schedule.
#   scripts/shortcut/vpd/smoke.sh [stage0|A|B|Bci|all]
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=$PWD/.venv312/bin/python
V=scripts/shortcut/vpd
BIG=/data0/woosung/datasets/VLA-shortcut-exps/vpd/smoke
SMALL=/outputs/VLA-shortcut-exps/vpd
mkdir -p $BIG $SMALL/stage0 $SMALL/smoke
what=${1:-all}
run() { $V/run_gpu.sh "$@"; }
if [[ $what == stage0 || $what == all ]]; then
  run stage0_gpu $PY $V/stage0_exactness.py --device cuda --out $SMALL/stage0/gpu > $SMALL/stage0/gpu.log 2>&1
fi
if [[ $what == A || $what == all ]]; then
  run smoke_A $PY $V/train.py --config A --batch 8 --steps 300 --schedule-steps 50000 --eval-every 100 \
    --max-minutes 9 --out $BIG/A > $SMALL/smoke/A.log 2>&1
fi
if [[ $what == B || $what == all ]]; then
  run smoke_B $PY $V/train.py --config B --batch ${B_BATCH:-4} --steps ${B_STEPS:-150} --schedule-steps 50000 \
    --eval-every 1000 --max-minutes ${B_MIN:-10} --out $BIG/B > $SMALL/smoke/B.log 2>&1
fi
if [[ $what == Bci ]]; then  # memory probe: paper-size CI transformer on B
  run smoke_B_paperci $PY $V/train.py --config B --batch ${B_BATCH:-4} --steps 6 --schedule-steps 50000 \
    --ci-d-model 2048 --ci-blocks 8 --ci-heads 16 --ci-mlp 8192 --warmup-steps 50 --pgd-steps 0 --eval-every 1000 \
    --out $BIG/B_paperci > $SMALL/smoke/B_paperci.log 2>&1
fi
