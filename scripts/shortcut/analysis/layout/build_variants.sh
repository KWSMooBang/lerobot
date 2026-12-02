#!/usr/bin/env bash
# T044: sc-variants build (one process per layout, ≤ P at once) and the scripted feasibility check.
#   build_variants.sh <variants-dir> [P=8] [build|check|both]
set -uo pipefail
VD=$1 P=${2:-8} WHAT=${3:-both}
WT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
export OPENBLAS_CORETYPE=ZEN OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$WT" || exit 1
LAYS="L00 P01 P02 P03 P04 P05 P06 P07 P08 P09 N1 N2 N3 N4 N5 N6"
ids_of() { ls "$VD/libero_goal" | sed -n "s/^\($1_[tg][0-9]*\)\.yaml$/\1/p" | paste -sd,; }
if [ "$WHAT" != check ]; then
  for L in $LAYS; do
    while [ "$(jobs -rp | wc -l)" -ge "$P" ]; do wait -n; done
    scripts/shortcut/variants/sc-variants build --suite libero_goal --variants-dir "$VD" --ids "$(ids_of $L)" \
      > "$VD/build_$L.log" 2>&1 &
  done
  wait
  grep -h "FAIL" "$VD"/build_*.log
  echo "== build done: $(grep -h '^\[build\] libero_goal' "$VD"/build_*.log | wc -l) ok"
fi
if [ "$WHAT" != build ]; then
  scripts/shortcut/variants/sc-variants check --suite libero_goal --variants-dir "$VD" --workers "$P" --inits 3 \
    > "$VD/check.log" 2>&1
  tail -2 "$VD/check.log"
fi
