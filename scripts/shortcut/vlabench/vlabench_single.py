"""Closed-loop VLABench episodes for T089 (benchmark, single-instruction baseline, patched runs).

A job = (task, episode index of a track's fixed episode configs, given instruction, optional SC_PATCH-style patch
spec) x trials. The scene always comes from the episode config (the configured target only fixes the env's own
termination); the instruction can name any candidate object of the scene. Every step the condition set of every
candidate is evaluated (vlabench_common.Oracle); the episode stops at the first step where one is met, when the
env reports last() (= configured target met), or after the task's max_episode_length policy steps.
Trial t of (task, episode) uses the same chunk noises whatever the instruction
(seed (100·task_index + episode)·10^6 + t·10^3 + chunk).

  python vlabench_single.py run --root DIR --tag bench --gpu 1 --workers 4 [--tasks ...] [--episodes 0-49]
  python vlabench_single.py run --root DIR --tag base --jobs jobs.jsonl --trials 5
  python vlabench_single.py summarize --root DIR --tag bench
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
import vlabench_common as vc  # noqa: E402


def ep_seed(task: str, ep: int) -> int:
    return 100 * vc.TASKS.index(task) + ep


def run_episode(pol: Any, task: str, cfg: dict, text: str, trial: int, seed: int, max_steps: int,
                frames: list | None = None) -> dict[str, Any]:
    from vlabench_policy import CHUNK, REPLAN, model_state

    from dm_control.rl.control import PhysicsError

    cands = vc.candidates(task, cfg)
    try:
        env = vc.make_env(task, cfg)
    except PhysicsError as e:  # T105: a saved scene can already be unstable when loaded (reset steps the physics)
        return {"met": [], "last": False, "steps": 0, "chunks": 0, "error": f"physics at reset: {str(e)[:80]}"}
    error = None
    try:
        oracle = vc.Oracle(env, cands)
        robot_frame = np.asarray(env.get_robot_frame_position(), dtype=np.float64)
        plan: list = []
        n_chunk = 0
        met: list[str] = []
        last = False
        i = 0
        for i in range(max_steps):
            imgs, ee = vc.observe(env)
            if frames is not None:
                frames.append(imgs[0])
            if not plan:
                if (ph := sys.modules.get("patch_hooks")) is not None:  # T105: per-episode resample choice
                    ph.CALL_STATE.update(step=i, init=trial, grasped=False)
                g = torch.Generator().manual_seed(seed * 10**6 + trial * 10**3 + n_chunk)
                noise = torch.randn(1, CHUNK, 32, generator=g)
                plan = list(pol.act(imgs, model_state(ee), text, noise=noise)[0][:REPLAN])
                n_chunk += 1
            try:
                last = vc.step(env, plan.pop(0), robot_frame)
            except PhysicsError as e:  # the evaluator skips such episodes ("some episodes are unstable")
                error, met, last = f"physics: {str(e)[:80]}", [], False
                break
            met = oracle.met(env.physics)
            if met or last:
                break
        steps = i + 1
    finally:
        env.close()
    out = {"met": met, "last": last, "steps": steps, "chunks": n_chunk}
    if error:
        out["error"] = error
    return out


def hit_of(row: dict[str, Any], target: str) -> str | None:
    if target in row["met"]:
        return target
    return row["met"][0] if row["met"] else None


def parse_eps(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def jobs_for(a: argparse.Namespace) -> list[dict[str, Any]]:
    """benchmark jobs: each episode with its own instruction."""
    cfgs = vc.track_configs(a.track)
    jobs = []
    for task in a.tasks.split(",") if a.tasks else vc.TASKS:
        for ep in parse_eps(a.episodes):
            cfg = cfgs[task][ep]
            target = next(iter(vc.candidates(task, cfg)))
            jobs.append({"id": f"{task}__e{ep:02d}", "task": task, "track": a.track, "ep": ep, "a": target,
                         "b": None, "target": target, "text": vc.instruction(cfg), "patch": None})
    return jobs


def run(a: argparse.Namespace) -> None:
    out = Path(a.root) / "single" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(a) if not a.jobs else [json.loads(x) for x in Path(a.jobs).read_text().splitlines() if x]
    if a.workers > 1 and a.worker < 0:
        import subprocess  # nosec

        with ExitStack() as stack:
            if not a.no_lock:
                vc.gpu_lock(stack, a.gpu)
            procs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker", str(w)])  # nosec
                     for w in range(a.workers)]
            codes = [p.wait() for p in procs]
        print(f"[single] workers exit {codes}", flush=True)
        return
    with ExitStack() as stack:
        if a.worker < 0 and not a.no_lock:
            vc.gpu_lock(stack, a.gpu)
        from vlabench_policy import VLABenchPi05

        pol = VLABenchPi05(a.ckpt, a.device)
        cfgs: dict[str, Any] = {}
        patched = None
        for k, job in enumerate(jobs):
            if a.worker >= 0 and k % a.workers != a.worker:
                continue
            path = out / f"{job['id']}.jsonl"
            have = {json.loads(x)["trial"] for x in path.open()} if path.exists() else set()
            want = set(range(a.trial_start, a.trial_start + a.trials))  # T105: held-out trials 10–19
            if want <= have:
                continue
            if job["track"] not in cfgs:
                cfgs[job["track"]] = vc.track_configs(job["track"])
            cfg = cfgs[job["track"]][job["task"]][job["ep"]]
            if job.get("patch") or job.get("patch") != patched:  # SC_PATCH-style spec, attached afresh per job
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "circuit"))
                import patch_hooks

                if patched:
                    patch_hooks.detach_patch(pol.policy)
                if job.get("patch"):
                    patch_hooks.attach_patch(pol.policy, job["patch"])
                patched = job.get("patch")
            max_steps = a.max_steps or vc.MAX_STEPS.get(job["task"], 200)
            t0 = time.time()
            for trial in sorted(want):
                if trial in have:
                    continue
                frames = [] if (a.videos and trial - a.trial_start < a.videos) else None
                seed = ep_seed(job["task"], job["ep"]) + job.get("seed_offset", 0)  # T105 new scenes: own seeds
                r = run_episode(pol, job["task"], cfg, job["text"], trial, seed, max_steps, frames)
                row = {"job": job["id"], "trial": trial, **r}
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if frames:
                    import imageio

                    hit = hit_of(r, job["target"])
                    imageio.mimwrite(out / f"{job['id']}_t{trial}_{hit}.mp4", frames[::2], fps=15,
                                     macro_block_size=8)
            print(f"[ok] {job['id']} w{a.worker} {time.time() - t0:.0f}s", flush=True)
            if patched:  # T105: what the patch did in this job
                st = sys.modules["patch_hooks"]._ACTIVE.get(id(pol.policy), {})
                job = {**job, "patch_stats": {k: dict(v) for k, v in st.get("stats", {}).items()}}
            (out / f"{job['id']}.job.json").write_text(json.dumps(job))


def outcome(row: dict[str, Any], a: str, b: str | None) -> str:
    hit = hit_of(row, b if b is not None else a)
    if b is not None and hit == b:
        return "B"
    if hit == a:
        return "A"
    return "other" if hit else "none"


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    out = Path(a.root) / "single" / a.tag
    recs = []
    for jf in sorted(out.glob("*.job.json")):
        job = json.loads(jf.read_text())
        allrows = [json.loads(x) for x in (out / f"{job['id']}.jsonl").open()]
        rows = [r for r in allrows if not r.get("error")]  # unstable-physics episodes excluded, as the evaluator
        n_err = len(allrows) - len(rows)
        if not rows:
            recs.append({"id": job["id"], "task": job["task"], "ep": job["ep"], "a": job["a"], "b": job.get("b"),
                         "target": job["target"], "configured": job.get("configured", job.get("b") is None),
                         "n": 0, "n_err": n_err})
            continue
        oc = [outcome(r, job["a"], job.get("b")) for r in rows]
        tgt = job["target"]
        recs.append({
            "id": job["id"], "task": job["task"], "ep": job["ep"], "a": job["a"], "b": job.get("b"),
            "target": tgt, "configured": job.get("configured", job.get("b") is None), "n": len(rows),
            "n_err": n_err,
            "first_trial": float(hit_of(next(r for r in rows if r["trial"] == 0), tgt) == tgt)
            if any(r["trial"] == 0 for r in rows) else np.nan,
            "target_rate": float(np.mean([hit_of(r, tgt) == tgt for r in rows])),
            "env_last": float(np.mean([r["last"] for r in rows])),
            "A": oc.count("A") / len(rows), "B": oc.count("B") / len(rows) if job.get("b") else np.nan,
            "other": oc.count("other") / len(rows), "none": oc.count("none") / len(rows),
            "steps": float(np.mean([r["steps"] for r in rows])),
            "others": ";".join(sorted({m for r in rows for m in r["met"] if m != tgt})),
        })
    df = pd.DataFrame(recs)
    df.to_csv(out / "summary.csv", index=False)
    by = df.groupby("task").agg(n=("id", "size"), n_err=("n_err", "sum"), target_rate=("target_rate", "mean"),
                                env_last=("env_last", "mean"),
                                other=("other", "mean"), none=("none", "mean"), steps=("steps", "mean"))
    by.loc["mean"] = by.mean(numeric_only=True)
    by.to_csv(out / "by_task.csv")
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(by.round(3).to_string())
        conf = df[df["configured"]]
        if len(conf) and len(conf) < len(df):  # the official episodes: trial 0 of the configured instruction
            bench = conf.groupby("task").agg(n=("first_trial", "count"), success=("first_trial", "mean"))
            bench.loc["mean"] = bench.mean(numeric_only=True)
            bench.to_csv(out / "bench_configured.csv")
            print("\nconfigured instruction, trial 0 (= track benchmark protocol)")
            print(bench.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--ckpt", default="primitive")
    r.add_argument("--gpu", type=int, default=1)
    r.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    r.add_argument("--track", default="track_1_in_distribution")
    r.add_argument("--tasks", default="")
    r.add_argument("--episodes", default="0-49")
    r.add_argument("--jobs", default="", help="jsonl of jobs (overrides --tasks/--episodes)")
    r.add_argument("--trials", type=int, default=1)
    r.add_argument("--trial-start", type=int, default=0, help="T105: trials trial_start .. trial_start + trials - 1")
    r.add_argument("--no-lock", action="store_true", help="T105: this session's main run holds the GPU lock")
    r.add_argument("--max-steps", type=int, default=0, help="0 = task's max_episode_length (100/200/300)")
    r.add_argument("--videos", type=int, default=0)
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--tag", required=True)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
