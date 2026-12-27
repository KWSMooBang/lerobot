"""Single-instruction closed-loop episodes from fixed CALVIN initial states (T088 step 2: baseline).

A job = (initial condition, given instruction, tracked tasks, optional SC_PATCH-style patch spec) × trials.
An episode starts from the deterministic CALVIN scene of the condition (calvin_agent
get_env_state_for_initial_condition, scene D), gives the validation instruction of `task` (or `text`), and runs
until a tracked task is solved or --max-steps env steps. Every step the oracle checks all 34 tasks against the
start; each task's first completion step is recorded, so "other" outcomes are named.
Trial t of condition c uses the same chunk noises whatever the instruction (seed c·10^6 + t·10^3 + chunk).

  python calvin_single.py run --root DIR --tag base --gpu 0 --workers 3 [--conds c1,c2] [--tasks ...]
  python calvin_single.py summarize --root DIR --tag base
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402

CONDS: dict[str, dict[str, Any]] = {  # key order = calvin_agent's possible_conditions (it seeds the scene)
    "c1": dict(led=0, lightbulb=0, slider="right", drawer="closed", red_block="table", blue_block="table",
               pink_block="slider_left", grasped=0),
    "c2": dict(led=1, lightbulb=1, slider="left", drawer="open", red_block="slider_right", blue_block="table",
               pink_block="table", grasped=0),
    "c3": dict(led=0, lightbulb=1, slider="left", drawer="closed", red_block="table", blue_block="slider_right",
               pink_block="table", grasped=0),
    "c4": dict(led=1, lightbulb=0, slider="right", drawer="open", red_block="table", blue_block="slider_left",
               pink_block="table", grasped=0),
}
COND_SEED = {k: i + 1 for i, k in enumerate(CONDS)}


def feasible(cond: dict[str, Any]) -> list[str]:
    from calvin_vendor import tasks, valid_task

    return [t for t in tasks if valid_task(cond, tasks[t])]


def run_episode(pol: Any, env: Any, oracle: Any, cond_name: str, text: str, track: list[str], trial: int,
                max_steps: int, frames: list | None = None) -> dict[str, Any]:
    from calvin_policy import CHUNK

    robot_obs, scene_obs = cc.initial_state(CONDS[cond_name])
    obs = env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    start = env.get_info()
    first: dict[str, int] = {}
    plan: list = []
    n_chunk = 0
    hit = None
    for step in range(max_steps):
        static, wrist = cc.obs_images(obs)
        if frames is not None:
            frames.append(static)
        if not plan:
            if (ph := sys.modules.get("patch_hooks")) is not None:  # T105: per-episode resample choice, "when"
                ph.CALL_STATE.update(step=step, init=trial, grasped=bool(cc.grasped(env)) if hasattr(cc, "grasped")
                                     else False)
            g = torch.Generator().manual_seed(COND_SEED[cond_name] * 10**6 + trial * 10**3 + n_chunk)
            noise = torch.randn(1, CHUNK, 32, generator=g)
            plan = list(pol.act(static, wrist, text, noise=noise)[0])
            n_chunk += 1
        obs, _, _, info = env.step(plan.pop(0))
        for t in cc.solved_any(oracle, start, info):
            first.setdefault(t, step + 1)
        done = [t for t in track if t in first]
        if done:
            hit = min(done, key=lambda t: (first[t], track.index(t)))
            break
    return {"hit": hit, "steps": step + 1, "first": first, "chunks": n_chunk}


def outcome(row: dict[str, Any], a: str, b: str | None) -> str:
    if b is not None and row["hit"] == b:
        return "B"
    if row["hit"] == a:
        return "A"
    return "other" if row["first"] else "none"


def jobs_for(a: argparse.Namespace) -> list[dict[str, Any]]:
    ann = cc.annotations("validation")
    jobs = []
    for c in a.conds.split(","):
        for t in (a.tasks.split(",") if a.tasks else feasible(CONDS[c])):
            jobs.append({"id": f"{c}__{t}", "cond": c, "task": t, "text": ann[t][0], "track": [t], "patch": None})
    return jobs


def run(a: argparse.Namespace) -> None:
    out = Path(a.root) / "single" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(a) if not a.jobs else [json.loads(x) for x in Path(a.jobs).read_text().splitlines() if x]
    if a.workers > 1 and a.worker < 0:
        import subprocess  # nosec

        with ExitStack() as stack:
            if not a.no_lock:
                cc.gpu_lock(stack, a.gpu)
            procs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker", str(w)])  # nosec
                     for w in range(a.workers)]
            codes = [p.wait() for p in procs]
        print(f"[single] workers exit {codes}", flush=True)
        return
    with ExitStack() as stack:
        if a.worker < 0 and not a.no_lock:
            cc.gpu_lock(stack, a.gpu)
        from calvin_policy import CalvinPi05

        pol = CalvinPi05(a.ckpt, a.device)
        env = cc.make_env("D")
        oracle = cc.task_oracle()
        patched = None
        for k, job in enumerate(jobs):
            if a.worker >= 0 and k % a.workers != a.worker:
                continue
            path = out / f"{job['id']}.jsonl"
            have = {json.loads(x)["trial"] for x in path.open()} if path.exists() else set()
            want = set(range(a.trial_start, a.trial_start + a.trials))  # T105: held-out trials 10–19
            if want <= have:
                continue
            if job.get("patch") or job.get("patch") != patched:  # SC_PATCH-style spec, attached afresh per job
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "circuit"))
                import patch_hooks

                if patched:
                    patch_hooks.detach_patch(pol.policy)
                if job.get("patch"):
                    patch_hooks.attach_patch(pol.policy, job["patch"])
                patched = job.get("patch")
            t0 = time.time()
            for trial in sorted(want):
                if trial in have:
                    continue
                frames = [] if (a.videos and trial - a.trial_start < a.videos) else None
                r = run_episode(pol, env, oracle, job["cond"], job["text"], job["track"], trial, a.max_steps, frames)
                row = {"job": job["id"], "trial": trial, **r}
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if frames:
                    import imageio

                    imageio.mimwrite(out / f"{job['id']}_t{trial}_{r['hit']}.mp4", frames[::2], fps=15,
                                     macro_block_size=8)
            print(f"[ok] {job['id']} w{a.worker} {time.time() - t0:.0f}s", flush=True)
            if patched:  # T105: what the patch did in this job (counts since attach, so per job here)
                st = sys.modules["patch_hooks"]._ACTIVE.get(id(pol.policy), {})
                job = {**job, "patch_stats": {k: dict(v) for k, v in st.get("stats", {}).items()}}
            (out / f"{job['id']}.job.json").write_text(json.dumps(job))


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    out = Path(a.root) / "single" / a.tag
    recs = []
    for jf in sorted(out.glob("*.job.json")):
        job = json.loads(jf.read_text())
        rows = [json.loads(x) for x in (out / f"{job['id']}.jsonl").open()]
        A = job["task"]
        B = job.get("b_task")
        oc = [outcome(r, A, B) for r in rows]
        others: dict[str, int] = {}
        for r in rows:
            for t in r["first"]:
                if t not in job["track"]:
                    others[t] = others.get(t, 0) + 1
        recs.append({
            "id": job["id"], "cond": job["cond"], "task": A, "n": len(rows),
            "A": oc.count("A") / len(rows), "B": oc.count("B") / len(rows) if B else np.nan,
            "other": oc.count("other") / len(rows), "none": oc.count("none") / len(rows),
            "steps_A": float(np.mean([r["steps"] for r, o in zip(rows, oc, strict=True) if o == "A"] or [np.nan])),
            "others": ";".join(f"{t}:{n}" for t, n in sorted(others.items(), key=lambda x: -x[1])[:4]),
        })
    df = pd.DataFrame(recs)
    df.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 70):
        print(df.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--ckpt", default="sft")
    r.add_argument("--gpu", type=int, default=0)
    r.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    r.add_argument("--conds", default=",".join(CONDS))
    r.add_argument("--tasks", default="")
    r.add_argument("--jobs", default="", help="jsonl of jobs (overrides --conds/--tasks)")
    r.add_argument("--trials", type=int, default=10)
    r.add_argument("--trial-start", type=int, default=0, help="T105: trials trial_start .. trial_start + trials - 1")
    r.add_argument("--no-lock", action="store_true", help="T105: this session's main run holds the GPU lock")
    r.add_argument("--max-steps", type=int, default=480)
    r.add_argument("--videos", type=int, default=1)
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--tag", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
