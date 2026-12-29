"""VLABench evaluation tracks with the official evaluator's protocol and metrics (success, intention, progress).

Follows VLABench.evaluation.evaluator.Evaluator (scripts/evaluate_policy.py --eval-track <track> --metrics
success_rate intention_score progress_score), episode by episode:
  * the scene comes from the track's fixed episode config (load_env(..., random_init=False, eval=False,
    run_mode="eval"); the official script does not pass eval_unseen, so it is False on every track);
  * max_episode_length from task_config.json "evaluation" of the task's series (name2config), default 200;
  * the episode stops only when the env reports last() (= the configured target's condition set met) or at
    max_episode_length (max_substeps 1);
  * at the end: success = last(), intention_score = env.get_intention_score(threshold=0.1) (Evaluator default
    intention_score_threshold, discrete), progress_score = env.get_task_progress();
  * per task the three metrics are averaged over its episodes; a track's score is the mean over its tasks.
Episodes that crash with a physics error are skipped, as the evaluator's try/except does (recorded as errors).
The policy side is the same as vlabench_single (official π0.5 VLABench checkpoint, 10-step chunk, replan 5,
SC_GUIDE spec attached by VLABenchPi05). Besides the official metrics, the candidate oracle of vlabench_single
records which candidate object's condition set was met first (no early stop on it).

  python vlabench_track.py run --root DIR --tag base --track track_2_cross_category --gpu 6 --workers 3
  python vlabench_track.py summarize --root DIR [--tags base,cag]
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

TRACKS = ("track_1_in_distribution", "track_2_cross_category", "track_3_common_sense",
          "track_4_semantic_instruction", "track_6_unseen_texture")
SHORT = {"track_1_in_distribution": "T1", "track_2_cross_category": "T2", "track_3_common_sense": "T3",
         "track_4_semantic_instruction": "T4", "track_6_unseen_texture": "T6"}
INTENTION_THRESHOLD = 0.1  # Evaluator kwargs default


def max_steps(task: str) -> int:
    """Evaluator.evaluate: task_config[find_key_by_value(name2config, task)]["evaluation"]["max_episode_length"]."""
    from VLABench.configs import name2config
    from VLABench.utils.utils import find_key_by_value

    cfg = json.loads((vc.VLABENCH / "VLABench/configs/task_config.json").read_text())
    return int(cfg.get(find_key_by_value(name2config, task), {}).get("evaluation", {}).get("max_episode_length", 200))


def ep_seed(track: str, tasks: list[str], task: str, ep: int) -> int:
    """Chunk-noise seed of (track, task, episode); track 1 = vlabench_single's seed (same noises)."""
    base = 100 * (vc.TASKS.index(task) if task in vc.TASKS else 10 + tasks.index(task)) + ep
    return base if track == TRACKS[0] else base + 10_000 * (TRACKS.index(track) + 1)


def run_episode(pol: Any, task: str, cfg: dict, seed: int, limit: int) -> dict[str, Any]:
    from vlabench_policy import CHUNK, REPLAN, model_state

    from dm_control.rl.control import PhysicsError

    env = vc.make_env(task, cfg)
    out: dict[str, Any] = {}
    try:
        try:
            oracle = vc.Oracle(env, vc.candidates(task, cfg))
        except Exception as e:  # candidate mapping not defined for this task: official metrics only
            oracle, out["oracle"] = None, f"n/a: {str(e)[:60]}"
        text = vc.instruction(cfg)
        robot_frame = np.asarray(env.get_robot_frame_position(), dtype=np.float64)
        plan: list = []
        n_chunk = 0
        last = False
        first_met, first_met_step = None, None
        i = 0
        while i < limit:
            imgs, ee = vc.observe(env)
            if not plan:
                g = torch.Generator().manual_seed(seed * 10**6 + n_chunk)
                noise = torch.randn(1, CHUNK, 32, generator=g)
                plan = list(pol.act(imgs, model_state(ee), text, noise=noise)[0][:REPLAN])
                n_chunk += 1
            try:
                last = vc.step(env, plan.pop(0), robot_frame)
            except PhysicsError as e:
                out["error"] = f"physics: {str(e)[:80]}"
                return out
            if oracle is not None and first_met is None:
                met = oracle.met(env.physics)
                if met:
                    first_met, first_met_step = met[0], i
            if last:
                break
            i += 1
        out.update({
            "success": bool(last), "consumed_step": i, "chunks": n_chunk, "instruction": text,
            "intention_score": float(env.get_intention_score(threshold=INTENTION_THRESHOLD)),
            "progress_score": float(env.get_task_progress()),
            "target": cfg["task"]["target_entity"][0] if cfg["task"].get("target_entity") else None,
            "first_met": first_met, "first_met_step": first_met_step,
        })
    finally:
        env.close()
    return out


def parse_eps(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def run(a: argparse.Namespace) -> None:
    out = Path(a.root) / a.track / a.tag
    out.mkdir(parents=True, exist_ok=True)
    cfgs = vc.track_configs(a.track)
    tasks = list(cfgs)
    sel = a.tasks.split(",") if a.tasks else tasks
    jobs = [(t, e) for t in sel for e in parse_eps(a.episodes) if e < len(cfgs[t])]
    if a.workers > 1 and a.worker < 0:
        import subprocess  # nosec

        procs = [subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker", str(w)])  # nosec
                 for w in range(a.workers)]
        print(f"[track] workers exit {[p.wait() for p in procs]}", flush=True)
        return
    with ExitStack():
        from vlabench_policy import VLABenchPi05

        pol = VLABenchPi05(a.ckpt, a.device)
        for k, (task, ep) in enumerate(jobs):
            if a.worker >= 0 and k % a.workers != a.worker:
                continue
            path = out / f"{task}__e{ep:02d}.json"
            if path.exists():
                continue
            t0 = time.time()
            r = run_episode(pol, task, cfgs[task][ep], ep_seed(a.track, tasks, task, ep), max_steps(task))
            path.write_text(json.dumps({"track": a.track, "task": task, "episode": ep, **r}))
            print(f"[ok] {a.track} {task} e{ep} {r.get('success')} {time.time() - t0:.0f}s", flush=True)


def summarize(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.root)
    rows = []
    for f in sorted(root.glob("track_*/*/*.json")):
        r = json.loads(f.read_text())
        r["tag"] = f.parent.name
        rows.append(r)
    if not rows:
        print("no episodes")
        return
    df = pd.DataFrame(rows)
    if a.tags:
        df = df[df["tag"].isin(a.tags.split(","))]
    ok = df[df.get("error").isna()] if "error" in df else df
    by_task = ok.groupby(["tag", "track", "task"]).agg(
        n=("episode", "size"), success_rate=("success", "mean"), intention_score=("intention_score", "mean"),
        progress_score=("progress_score", "mean")).reset_index()
    if "error" in df:
        err = df[df["error"].notna()].groupby(["tag", "track", "task"]).size().rename("n_err").reset_index()
        by_task = by_task.merge(err, how="left", on=["tag", "track", "task"]).fillna({"n_err": 0})
    by_task.to_csv(root / "by_task.csv", index=False)
    track = by_task.groupby(["tag", "track"]).agg(
        tasks=("task", "size"), n=("n", "sum"), success_rate=("success_rate", "mean"),
        intention_score=("intention_score", "mean"), progress_score=("progress_score", "mean")).reset_index()
    track["T"] = track["track"].map(SHORT)
    track.to_csv(root / "by_track.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print(track.round(4).to_string(index=False))
        for metric in ("success_rate", "intention_score", "progress_score"):
            p = track.pivot(index="tag", columns="T", values=metric)
            p["Avg"] = p.mean(axis=1)
            print(f"\n{metric} (%)")
            print((100 * p).round(1).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--track", required=True, choices=TRACKS)
    r.add_argument("--ckpt", default="primitive")
    r.add_argument("--gpu", type=int, default=1)
    r.add_argument("--device", default="cuda", help=argparse.SUPPRESS)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    r.add_argument("--tasks", default="")
    r.add_argument("--episodes", default="0-49")
    s = sub.add_parser("summarize")
    s.add_argument("--root", required=True)
    s.add_argument("--tags", default="")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
