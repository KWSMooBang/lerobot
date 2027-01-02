"""T112 stage 1: closed-loop PSG rollouts with cam1 read only at some expert layers (PROTOCOL.md, stage 1).

VLA-paper request; approved in this session 2027-01-02 ("start 0–24, 4조건"). The rollouts are VLA-eval's own PSG
runs (bench/core/runner.py, psg_block / psg_block_cf, seed 7, 5 actions per query, 6 clients, server batch 6),
started from here without changing VLA-eval's files. The guide is a keep_only spec passed in SC_GUIDE: the expert
reads cam2 at every layer, cam1 at the condition's layers, never the text.

Usage (VLA-eval's venv python):
  /workspace/VLA-eval/.venv/bin/python stage1_run.py --cond c1_L12-13 --gpu 1 [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

VE = Path("/workspace/VLA-eval/scripts/shortcut")
OUT = Path("/outputs/VLA-MI/circuit_tracing/phase50_cam1win/stage1")
REGISTRY_SRC = Path("/outputs/VLA-activation-masking-train/kvmask/guide/pro/ckpt_registry.tsv")
STARTS = "0-24"
HELP = {"CF-S": [12], "L-L": [8, 9], "PP-G": [8, 9], "PT-G": [2, 7]}
HURT = {"PP-O": [0, 7, 8], "CF-O": [6, 8]}
CF = ("CF-S", "CF-O")
ALL = list(range(18))
COND = {
    "c1_L12-13": [12, 13],
    "c2_minus12-13": [L for L in ALL if L not in (12, 13)],
    "c3_L14": [14],
    "c4_L12-14": [12, 13, 14],
}


def spec(cond: str) -> dict:
    return {"keep_only": [{"region": "cam2", "layers": ALL}, {"region": "cam1", "layers": COND[cond]}]}


def battery(path: Path) -> None:
    lines = [f"description: T112 stage 1 (VLA-paper cam1 layer windows, closed-loop), PSG blocks, start states "
             f"{STARTS}, seed 7", "defaults:", "  seed: 7", "  video: first:1", "jobs:"]
    for blk, tasks in {**HELP, **HURT}.items():
        bench = "psg_block_cf" if blk in CF else "psg_block"
        lines.append(f"  - {{benchmark: {bench}, suite: {blk}, perturbation: psg, tasks: \"{','.join(map(str, tasks))}\", "
                     f"start_states: \"{STARTS}\"}}")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cond", required=True, choices=list(COND))
    ap.add_argument("--gpu", default="1")
    ap.add_argument("--clients", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reg = OUT / "ckpt_registry.tsv"
    if not reg.exists():
        shutil.copy(REGISTRY_SRC, reg)
    bat = OUT / "battery.yaml"
    battery(bat)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "specs").mkdir(parents=True, exist_ok=True)
    (OUT / "specs" / f"{a.cond}.json").write_text(json.dumps(spec(a.cond)))
    os.environ["SC_GUIDE"] = json.dumps(spec(a.cond))
    os.environ.pop("SC_OBS_DUMP", None)
    os.environ["SC_GUIDE_LOG"] = str(OUT / "logs" / f"{a.cond}.guide.json")
    os.environ.setdefault("TMPDIR", "/data3/woosung/tmp")
    os.environ.setdefault("SC_BENCH_VENVS", "/data3/woosung/envs/libero_pro")  # libero_pro_src + libero_pro venv
    sys.path[:0] = [str(VE)]
    from bench.core import runner

    argv = ["--ckpt", "pi05off", "--battery", str(bat), "--out-root", str(OUT), "--registry", str(reg),
            "--gpus", a.gpu, "--no-gpu-lock", "--n-action-steps", "5", "--clients-per-gpu", str(a.clients),
            "--run-id", f"s1-{a.cond}"]
    if a.dry_run:
        argv.append("--dry-run")
    runner.main(argv)


if __name__ == "__main__":
    main()
