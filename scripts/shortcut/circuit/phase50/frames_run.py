"""T112 stage 0 frames: PSG-protocol rollouts with ko_wall / ko_img whose policy inputs are dumped at every query.

VLA-paper request (user-approved in this session 2027-01-02): agentview (cam1) KV layer windows. The rollouts are
VLA-eval's own PSG runs (bench/core/runner.py, psg_block / psg_block_cf adapters, seed 7, 5 actions per query,
server batch 6) started from here without changing VLA-eval's files: the runner's policy-server command is pointed
at serve_dumpall.py (the same server with SC_OBS_DUMP widened to every query).

Tasks (VLA-paper's selection from the formal PSG runs, ko_img vs ko_wall per task, n 50), start states 0-4:
  help  CF-S t12 · L-L t9 · L-L t8 · PP-G t9 · PT-G t2 · PT-G t7 · PP-G t8
  hurt  PP-O t0 · PP-O t7 · CF-O t8 · CF-O t6 · PP-O t8
Usage (VLA-eval's venv python):
  /workspace/VLA-eval/.venv/bin/python frames_run.py --guide ko_wall --gpu 1
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VE = Path("/workspace/VLA-eval/scripts/shortcut")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win")
REGISTRY_SRC = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro/ckpt_registry.tsv")
STARTS = "0-4"
HELP = {"CF-S": [12], "L-L": [8, 9], "PP-G": [8, 9], "PT-G": [2, 7]}
HURT = {"PP-O": [0, 7, 8], "CF-O": [6, 8]}
CF = ("CF-S", "CF-O")


def battery(path: Path) -> None:
    lines = ["description: T112 stage 0 frames (VLA-paper cam1 layer windows), PSG blocks, start states 0-4, seed 7",
             "defaults:", "  seed: 7", "  video: first:1", "jobs:"]
    for blk, tasks in {**HELP, **HURT}.items():
        bench = "psg_block_cf" if blk in CF else "psg_block"
        lines.append(f"  - {{benchmark: {bench}, suite: {blk}, perturbation: psg, tasks: \"{','.join(map(str, tasks))}\", "
                     f"start_states: \"{STARTS}\"}}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--guide", required=True, choices=["ko_wall", "ko_img"])
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--clients", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    reg = OUT / "frames" / "ckpt_registry.tsv"
    if not reg.exists():
        shutil.copy(REGISTRY_SRC, reg)
    bat = OUT / "frames" / "battery.yaml"
    battery(bat)
    cfg = json.loads((VE / "kvmask" / "guide" / "configs.json").read_text())
    os.environ["SC_GUIDE"] = json.dumps(cfg[a.guide])  # VLA-eval configs.json, verbatim
    os.environ["SC_OBS_DUMP"] = str(OUT / "frames" / "dump" / a.guide)
    (OUT / "frames" / "logs").mkdir(parents=True, exist_ok=True)
    os.environ["SC_GUIDE_LOG"] = str(OUT / "frames" / "logs" / f"{a.guide}.guide.json")
    os.environ.setdefault("TMPDIR", "/data3/woosung/tmp")
    os.environ.setdefault("SC_BENCH_VENVS", "/data3/woosung/envs/libero_pro")  # libero_pro_src + libero_pro venv
    wrap = str(HERE / "serve_dumpall.py")
    orig = subprocess.Popen

    class Popen(orig):  # the runner's policy-server command → serve_dumpall.py (same arguments)
        def __init__(self, cmd, *args, **kw):  # noqa: ANN001
            if isinstance(cmd, list):
                cmd = [wrap if str(c).endswith("serve/policy_server.py") else c for c in cmd]
            super().__init__(cmd, *args, **kw)

    subprocess.Popen = Popen  # type: ignore[misc]
    sys.path[:0] = [str(VE)]
    from bench.core import runner

    argv = ["--ckpt", "pi05off", "--battery", str(bat), "--out-root", str(OUT / "frames"), "--registry", str(reg),
            "--gpus", a.gpu, "--no-gpu-lock", "--n-action-steps", "5", "--clients-per-gpu", str(a.clients),
            "--run-id", f"f-{a.guide}"]
    if a.dry_run:
        argv.append("--dry-run")
    runner.main(argv)


if __name__ == "__main__":
    main()
