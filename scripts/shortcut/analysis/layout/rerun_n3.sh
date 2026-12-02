#!/usr/bin/env bash
# T044: re-run N3 after the main stage-2 runs (its first run had 1 init state per variant: the variants were built
# by the aborted first build that still applied LIBERO's 1 cm :init check; rebuilt with --force, 10 states).
# Starts when the main run.sh has exited; capped so the whole stage stays within 20 GPU-h (deadline below).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=/outputs/VLA-shortcut-exps/experiments/libero_goal_layout
DEADLINE=$(date -d "2026-12-03 14:42:00" +%s)  # stage-2 start 2026-12-02 18:42 + 20 h
while pgrep -f "layout/run.sh /outputs/VLA-shortcut-exps 2 " >/dev/null; do sleep 60; done
LEFT=$((DEADLINE - $(date +%s)))
echo "== $(date -Is) main runs done; ${LEFT}s of the GPU-h cap left"
[ "$LEFT" -gt 600 ] || { echo "no time left"; exit 1; }
timeout "$LEFT" "$HERE/run.sh" /outputs/VLA-shortcut-exps 1 /data0/woosung/datasets/VLA-shortcut-exps/layout_acts \
  "$E/batteries/layout-N3.yaml:bench-pi05lib-layout-N3"
echo "== $(date -Is) rerun exit=$?"
