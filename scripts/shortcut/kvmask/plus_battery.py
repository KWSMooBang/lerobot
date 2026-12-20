"""LIBERO-Plus battery for the KV-masking pilot (lerobot in-process, SC_LIBERO_PLUS=1; libero_plus_inproc.py).

  run        suites × 7 axes × original tasks 0–9 × N variants (stratified over difficulty levels, registry.select,
             seed 0; motion blur left out: no libMagickWand), init 0 of each variant (Plus protocol), C0 with the
             clean instruction. One job (= run_eval out dir) per (suite, axis); --jobs in parallel on one GPU.
  summarize  success per suite × axis (× level), joined with the variant records → <out>/{episodes,by_axis,by_level}.csv

Max steps = openpi's LIBERO client (220 / 280 / 300 / 520). Same selection for every checkpoint (--ckpt), so trained
models pair with the official baseline variant by variant. Output <OUT>/<tag>/ (tag defaults to the checkpoint name).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
sys.path[:0] = [str(SHORTCUT), str(SHORTCUT / "circuit"), str(SHORTCUT / "sae")]

OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/plus")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DIMS = ("language", "layout", "camera", "robot", "lighting", "texture", "noise")
MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def ids_for(suite: str, dim: str, n: int, seed: int) -> list[int]:
    import libero_plus_inproc as lp

    return lp.select_ids(suite, [dim], n, list(range(10)), seed, wand=False)


def run(a: argparse.Namespace) -> None:
    from collect import gpu_lock
    from phase26_pairs import ckpt_args

    root = OUT / a.tag
    jobs = []
    for s in a.suites.split(","):
        for d in a.dims.split(","):
            jd = root / s / d
            ids = ids_for(s, d, a.n, a.seed)
            cmd = [str(SHORTCUT / "run_eval.py"), "--policy", "pi05", "--suite", s, "--condition", "C0",
                   "--instr-set", str(SHORTCUT / "instructions" / f"{s}.json"), "--tasks", ",".join(map(str, ids)),
                   "--episodes", "1", "--max-steps", str(MAX_STEPS[s]), "--video", a.video, "--out", str(jd),
                   *ckpt_args(a.ckpt)]
            jobs.append((jd, cmd, len(ids)))
    print(f"{len(jobs)} jobs, {sum(j[2] for j in jobs)} episodes", flush=True)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu), SC_LIBERO_PLUS="1")
    base.setdefault("OMP_NUM_THREADS", "4")

    def one(job: tuple) -> None:
        jd, cmd, _n = job
        if (jd / "DONE").exists():
            return
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps({"cmd": cmd}, indent=1))
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run([sys.executable, *cmd], env=base, stdout=f, stderr=subprocess.STDOUT,
                                check=False).returncode
        if rc == 0:
            (jd / "DONE").touch()
        print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {jd.relative_to(OUT)} {time.time() - t0:.0f}s "
              f"{time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        if not a.no_lock:
            gpu_lock(stack, [a.gpu], allow_any=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, jobs))


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    import libero_plus_inproc as lp

    root = OUT / a.tag
    rows = []
    for s in SUITES:
        recs = {v.index: v for v in lp.variants(s)}
        for f in sorted((root / s).glob("*/episodes.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                v = recs[r["task_id"]]
                rows.append({"suite": s, "dim": v.dimension, "level": v.level, "detail": v.detail,
                             "orig_task": v.task_id, "plus_index": v.index, "success": bool(r["success_orig"]),
                             "n_steps": r["n_steps"]})
    if not rows:
        raise SystemExit(f"no episodes under {root}")
    df = pd.DataFrame(rows)
    df.to_csv(root / "episodes.csv", index=False)
    by_axis = df.pivot_table(index="dim", columns="suite", values="success", aggfunc="mean").reindex(DIMS)
    by_axis["mean"] = df.groupby("dim")["success"].mean()
    by_axis.loc["all"] = [*(df.groupby("suite")["success"].mean().reindex(by_axis.columns[:-1])), df["success"].mean()]
    by_axis.round(3).to_csv(root / "by_axis.csv")
    by_level = df.pivot_table(index="dim", columns="level", values="success", aggfunc="mean").reindex(DIMS)
    by_level.round(3).to_csv(root / "by_level.csv")
    n = df.groupby(["suite", "dim"]).size().unstack(0)
    pd.set_option("display.width", 200)
    print(f"{a.tag}: {len(df)} episodes\n\nsuccess by axis × suite\n{by_axis.round(3)}\n\nepisodes\n{n}\n\n"
          f"success by axis × difficulty level (all suites)\n{by_level.round(3)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument("--ckpt", default="openpi:pi05_libero")
    ap.add_argument("--tag", default=None, help="output subdir (default: checkpoint name)")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--dims", default=",".join(DIMS))
    ap.add_argument("--n", type=int, default=6, help="variants per (original task, axis)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default="first:0")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--no-lock", action="store_true")
    a = ap.parse_args()
    a.tag = a.tag or a.ckpt.replace(":", "_").replace("/", "_")
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
