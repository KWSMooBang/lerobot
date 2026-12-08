"""Closed-loop interventions: run run_eval.py jobs with SC_FEAT_EDIT (phase 5, T055: feature edits) or
SC_PATCH (phase 6, T056: activation patching, see patch_hooks.py) set.

A plan is a JSON list of jobs:
    {"name": "rack_abl_t9", "edits": [{"site": "pre15", "feature": 27711, "op": "ablate"}],
     "condition": "custom", "variants": "ctl_t09_train", "tasks": "9", "episodes": 10}
("edits": [] = baseline; "condition": "C0" uses instructions/libero_goal.json; "patch": {...} = a patch_hooks
spec instead of / besides "edits"). Locks the given GPUs once and
runs --per-gpu jobs at a time on each. Each job writes <out>/<name>/ (episodes.jsonl, feat_edit_stats.json).
Finished jobs (run_meta.json + episodes for every task) are skipped, so a plan can be re-run to resume.

    python scripts/shortcut/circuit/feat_edit.py --plan plan.json --gpus 1,2 --per-gpu 2 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sae"))

from collect import gpu_lock  # noqa: E402

TC_ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"


def n_expected(job: dict[str, Any]) -> int:
    tasks = 0
    for part in str(job["tasks"]).split(","):
        a, _, b = part.partition("-")
        tasks += int(b or a) - int(a) + 1
    nv = len(job["variants"].split(",")) if job.get("condition") == "custom" else 1
    return tasks * nv * int(job["episodes"])


def done(job: dict[str, Any], out: Path) -> bool:
    ep = out / "episodes.jsonl"
    return ep.exists() and sum(1 for _ in ep.open()) >= n_expected(job)


def cmd_of(job: dict[str, Any], out: Path) -> list[str]:
    suite = job.get("suite", "libero_goal")
    c = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", suite,
         "--tasks", str(job["tasks"]), "--episodes", str(job["episodes"]), "--video", job.get("video", "first:1"),
         "--out", str(out)]
    if job.get("condition", "C0") == "custom":
        c += ["--condition", "custom", "--variants", job["variants"]]
    else:
        c += ["--condition", "C0", "--instr-set", str(HERE.parent / "instructions" / f"{suite}.json")]
    return c


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma list of job names")
    a = ap.parse_args()
    jobs = json.loads(Path(a.plan).read_text())
    if a.only:
        keep = set(a.only.split(","))
        jobs = [j for j in jobs if j["name"] in keep]
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    gpus = [int(g) for g in a.gpus.split(",")]
    q: Queue = Queue()
    for j in jobs:
        if done(j, root / j["name"]):
            print(f"[skip] {j['name']}", flush=True)
        else:
            q.put(j)
    lock = threading.Lock()

    def worker(gpu: int) -> None:
        while not q.empty():
            try:
                job = q.get_nowait()
            except Exception:
                return
            out = root / job["name"]
            out.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
            if job.get("edits"):
                env["SC_FEAT_EDIT"] = json.dumps({"tc_root": a.tc_root, "edits": job["edits"]})
                env["SC_FEAT_EDIT_LOG"] = str(out / "feat_edit_stats.json")
            if job.get("patch"):
                env["SC_PATCH"] = json.dumps(job["patch"])
                env["SC_PATCH_LOG"] = str(out / "patch_stats.json")
            (out / "job.json").write_text(json.dumps(job, indent=1))
            t0 = time.time()
            with open(out / "run.log", "a") as log:
                rc = subprocess.call(cmd_of(job, out), env=env, stdout=log, stderr=subprocess.STDOUT)
            with lock:
                print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {job['name']} gpu{gpu} {time.time() - t0:.0f}s",
                      flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, gpus, allow_any=True)  # GPUs named by the user (waits while another job holds one)
        ts = [threading.Thread(target=worker, args=(g,)) for g in gpus for _ in range(a.per_gpu)]
        for t in ts:
            t.start()
            time.sleep(20)  # stagger model loads
        for t in ts:
            t.join()
    print("all done", flush=True)


if __name__ == "__main__":
    main()
