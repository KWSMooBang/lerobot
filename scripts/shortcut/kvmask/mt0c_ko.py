"""KV-masking stage 0-c (closed-loop): which (layer band × region) cells of the cache the action expert depends on.

Each condition removes, at inference, one region's prefix positions from the action expert's attention at a band of
layers (ko_hooks: additive mask = the openpi mask value; the VLM pass is untouched) and runs the suite's own tasks
with their own instruction (C0). Outcome = success rate; drop vs the unmasked run = dependence of that cell. This is
the dependence map the training mask is built from (targets, mask strength p) and the redundancy baseline that a
masked-trained model is compared with.

Conditions: none · ko_<r>_<band> for r ∈ cam1 (agentview) · cam2 (wrist) · instr and band ∈ L0-7 · L8-11 · L12-15 ·
L16-17 · plus wider cells ko_img_L8-15 · ko_img_L8-17 · ko_img_all · ko_cam1_all · ko_cam2_all · ko_text_all ·
ko_instr_all · ko_textrest_all (<bos> and the final "\n": attention-sink control).

Usage:
  python mt0c_ko.py run --gpu 1 [--suites libero_goal,libero_object] [--episodes 5] [--jobs 2] [--conds ...]
  python mt0c_ko.py summarize
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "circuit"))
sys.path.insert(0, str(HERE.parent / "sae"))

OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt0/c_ko")
CKPT = "openpi:pi05_libero"
BANDS = {"L0-7": range(0, 8), "L8-11": range(8, 12), "L12-15": range(12, 16), "L16-17": range(16, 18),
         "L8-15": range(8, 16), "L8-17": range(8, 18), "all": range(18)}
# official pi05_libero prompts are "{instr}\n" with no state, so no state cells (ko_hooks' state region is empty)
CELLS = [f"ko_{r}_{b}" for r in ("cam1", "cam2", "instr") for b in ("L0-7", "L8-11", "L12-15", "L16-17")]
WIDE = ["ko_img_L8-15", "ko_img_L8-17", "ko_img_all", "ko_cam1_all", "ko_cam2_all", "ko_text_all", "ko_instr_all",
        "ko_textrest_all"]
DEFAULT = ["none", *CELLS, *WIDE]


def ko_spec(cond: str) -> dict | None:
    if cond == "none":
        return None
    entries = []
    for part in cond.split("+"):
        m = re.fullmatch(r"ko_(cam1|cam2|cam3|img|instr|state|textrest|text)_(L\d+-\d+|all)", part)
        if not m:
            raise ValueError(f"unknown condition {cond!r}")
        lay = BANDS.get(m[2])
        if lay is None:
            a, b = map(int, m[2][1:].split("-"))
            lay = range(a, b + 1)
        entries.append({"region": m[1], "layers": list(lay)})
    return {"ko": entries}


def run(a: argparse.Namespace) -> None:
    from collect import gpu_lock
    from phase26_pairs import ckpt_args

    conds = a.conds.split(",") if a.conds else DEFAULT
    jobs = [(s, c, ko_spec(c)) for c in conds for s in a.suites.split(",")]
    print(f"{len(jobs)} jobs", flush=True)
    base = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), MUJOCO_EGL_DEVICE_ID=str(a.gpu))
    base.setdefault("OMP_NUM_THREADS", "4")
    n_tasks = len(range(*map(int, (a.tasks.split("-")[0], int(a.tasks.split("-")[1]) + 1))))

    def one(job: tuple) -> None:
        suite, c, spec = job
        jd = OUT / suite / c
        ep = jd / "episodes.jsonl"
        if ep.exists() and len(ep.read_text().splitlines()) >= a.episodes * n_tasks:
            return
        jd.mkdir(parents=True, exist_ok=True)
        (jd / "job.json").write_text(json.dumps(dict(suite=suite, cond=c, spec=spec), indent=1))
        env = dict(base)
        if spec is not None:
            env.update(SC_KO=json.dumps(spec), SC_KO_LOG=str(jd / "ko_log.json"))
        cmd = [sys.executable, str(HERE.parent / "run_eval.py"), "--policy", "pi05", "--suite", suite,
               "--condition", "C0", "--instr-set", str(HERE.parent / "instructions" / f"{suite}.json"),
               "--tasks", a.tasks, "--episodes", str(a.episodes), "--video", a.video, "--out", str(jd),
               *ckpt_args(CKPT)]
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        tag = "ok" if rc == 0 else f"FAIL rc={rc}"
        print(f"[{tag}] {suite} {c} gpu{a.gpu} {time.time() - t0:.0f}s {time.strftime('%H:%M:%S')}", flush=True)

    with ExitStack() as stack:
        if not a.no_lock:  # 2026-12-19: the user chose to share GPU 1 with another session's locked job
            gpu_lock(stack, [a.gpu], allow_any=True)
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(one, jobs))
    summarize(a)


def summarize(_a: argparse.Namespace) -> None:
    import pandas as pd

    rows = []
    for jf in sorted(OUT.glob("*/*/job.json")):
        job = json.loads(jf.read_text())
        ep = jf.parent / "episodes.jsonl"
        if not ep.exists():
            continue
        for line in ep.read_text().splitlines():
            e = json.loads(line)
            rows.append(dict(suite=job["suite"], cond=job["cond"], task=e["task_id"], init=e["init_idx"],
                             success=bool(e["success_orig"]), n_steps=e["n_steps"]))
    if not rows:
        print("no episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "episodes.csv", index=False)
    t = df.groupby(["suite", "cond"]).agg(sr=("success", "mean"), n=("success", "size")).unstack("suite")
    for s in df.suite.unique():
        base = t.loc["none", ("sr", s)] if "none" in t.index else float("nan")
        t[("drop", s)] = base - t[("sr", s)]
    t.to_csv(OUT / "by_cond.csv")
    print(t.round(3).to_string())
    # cell grid (region × band) of the success drop, per suite
    for s in df.suite.unique():
        g = {}
        for c in CELLS:
            r, b = c.split("_")[1:]
            if c in t.index:
                g.setdefault(r, {})[b] = round(float(t.loc[c, ("drop", s)]), 3)
        if g:
            grid = pd.DataFrame(g).T.reindex(columns=["L0-7", "L8-11", "L12-15", "L16-17"])
            grid.to_csv(OUT / f"grid_{s}.csv")
            print(f"\n{s}: success drop per cell\n{grid.to_string()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "summarize", "specs"])
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--suites", default="libero_goal,libero_object")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--episodes", type=int, default=5, help="first N init states per task")
    ap.add_argument("--conds", default=None)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--video", default="first:1")
    ap.add_argument("--no-lock", action="store_true", help="do not take the GPU lock (share the GPU)")
    a = ap.parse_args()
    if a.cmd == "specs":
        for c in a.conds.split(",") if a.conds else DEFAULT:
            print(c, json.dumps(ko_spec(c)))
        return
    {"run": run, "summarize": summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
