"""Closed-loop success with π0.5 MLPs replaced by transcoders (phase 2, reported — not a gate).

Locks one GPU and runs run_eval.py (single env, Goal train10 = libero_goal C0 tasks 0–9 × first N inits)
with SC_TC_REPLACE="<tc root>:<scope>" so common.load_policy swaps the MLPs (no error term).

    python scripts/shortcut/circuit/closed_loop.py --scope ae --gpu 1 --out <dir>
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sae"))

from collect import gpu_lock  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=("none", "ae", "vlm", "all"), required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--tc-root", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    if a.scope != "none":
        env["SC_TC_REPLACE"] = f"{a.tc_root}:{a.scope}"
    cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", "libero_goal",
           "--condition", "C0", "--instr-set", str(HERE.parent / "instructions" / "libero_goal.json"), "--tasks", a.tasks, "--episodes", str(a.episodes), "--video", "first:2",
           "--out", a.out]
    with ExitStack() as stack:
        gpu_lock(stack, [a.gpu], allow_any=True)  # GPUs 1, 2: explicit instruction
        sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
