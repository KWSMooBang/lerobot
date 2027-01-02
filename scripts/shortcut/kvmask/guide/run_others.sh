#!/usr/bin/env bash
# MolmoAct2 / GR00T N1.7 (official LIBERO weights, other_models/loaders.py; T110 chunking: n_action_steps 10 / 16 from
# the registry notes) on PSG blocks, base (no guidance):
#   run_others.sh <gpu> <clients> <molmoact2lib|groot17lib> <block> [<block> ...]    env: OTH_STARTS=0-4 (default: block's)
# One sc-bench run per block (GR00T has weights per suite: the policy server loads the block's base suite via
# SC_SERVE_SUITE), run id oth-<ckpt>-<block> (+ -<OTH_TAG>), in $SC_GUIDE_OUT.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
OUT=${SC_GUIDE_OUT:-/outputs/VLA-activation-masking-train/kvmask/guide/pro}
export SC_BENCH_VENVS=${SC_BENCH_VENVS:-/data3/woosung/envs/libero_pro}
gpu=$1 k=$2 ck=$3; shift 3
unset SC_GUIDE
mkdir -p "$OUT/logs"
for b in "$@"; do
  case ${b#*-} in S) su=libero_spatial ;; O) su=libero_object ;; G) su=libero_goal ;; L) su=libero_10 ;; *) echo "block $b?"; exit 2 ;; esac
  rid=oth-$ck-$b${OTH_TAG:+-$OTH_TAG}
  echo "[$(date +%T)] start $rid gpu$gpu k$k suite $su starts ${OTH_STARTS:-block}"
  ( export SC_SERVE_SUITE=$su
    bat=$HERE/psg_protocol.yaml
    if [ -n "${OTH_STARTS:-}" ]; then
      bat=$OUT/logs/$rid.yaml
      printf 'description: %s subset (start states %s)\ndefaults:\n  seed: 7\n  video: first:1\njobs:\n  - {benchmark: psg_block, suite: %s, perturbation: psg, start_states: "%s"}\n' "$b" "$OTH_STARTS" "$b" "$OTH_STARTS" > "$bat"
    fi
    "$REPO/.venv/bin/python" "$REPO/scripts/shortcut/bench/core/runner.py" --ckpt "$ck" \
      --battery "$bat" --suites "$b" --out-root "$OUT" --gpus "$gpu" --no-gpu-lock \
      --clients-per-gpu "$k" --run-id "$rid" ) >>"$OUT/logs/$rid.log" 2>&1
  echo "[$(date +%T)] end $rid rc=$? $(tail -n 1 "$OUT/logs/$rid.log")"
done
