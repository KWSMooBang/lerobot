"""CALVIN ABC->D benchmark check of an RLinf π0.5 checkpoint in our lerobot port (T088 step 1).

Standard 5-task chains (calvin_agent get_sequences, seed 0), scene D, validation instructions, a new chunk of 5
actions every 5 steps, at most --max-steps steps per subtask (RLinf standalone eval: 480), chain stops at the
first failed subtask. Noise for each chunk: torch.Generator seeded by (sequence index, chunk index).

  python calvin_eval.py --out DIR --gpu 0 --n 100
Writes DIR/episodes.jsonl (one line per chain, resumable) and DIR/summary.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    solved = np.array([r["solved"] for r in rows])
    per = collections.defaultdict(list)
    for r in rows:
        for t, ok in zip(r["tasks"], r["subtask_ok"], strict=False):
            per[t].append(ok)
    return {
        "n": n,
        "avg_len": float(solved.mean()) if n else None,
        "success_at": {i: float((solved >= i).mean()) for i in range(1, 6)} if n else {},
        "per_task": {t: [float(np.mean(v)), len(v)] for t, v in sorted(per.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="sft")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n", type=int, default=100, help="chains (of the standard 1000)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=480)
    ap.add_argument("--videos", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1, help="processes on the one GPU (the parent holds the lock)")
    ap.add_argument("--worker", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--no-lock", action="store_true", help="T105: this session's main run holds the GPU lock")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.workers > 1 and a.worker < 0:
        import subprocess  # nosec

        with ExitStack() as stack:
            if not a.no_lock:
                cc.gpu_lock(stack, a.gpu)
            procs = [
                subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker", str(w)])  # nosec
                for w in range(a.workers)
            ]
            codes = [p.wait() for p in procs]
        rows = [json.loads(line) for f in sorted(out.glob("episodes*.jsonl")) for line in f.open()]
        s = summarize(rows)
        (out / "summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps({"exit": codes, **{k: s[k] for k in ("n", "avg_len", "success_at")}}), flush=True)
        return
    ep_path = out / ("episodes.jsonl" if a.worker < 0 else f"episodes_w{a.worker}.jsonl")
    done = {json.loads(line)["idx"] for f in out.glob("episodes*.jsonl") for line in f.open()}

    with ExitStack() as stack:
        if a.worker < 0 and not a.no_lock:
            cc.gpu_lock(stack, a.gpu)
        from calvin_policy import CHUNK, CalvinPi05

        pol = CalvinPi05(a.ckpt, "cuda")
        env = cc.make_env("D")
        oracle = cc.task_oracle()
        ann = cc.annotations("validation")
        seqs = cc.eval_sequences(1000)
        (out / "meta.json").write_text(json.dumps({**vars(a), **pol.meta}, indent=1))
        for idx in range(a.start, a.start + a.n):
            if idx in done or (a.worker >= 0 and (idx - a.start) % a.workers != a.worker):
                continue
            cond, tasks = seqs[idx]
            robot_obs, scene_obs = cc.initial_state(cond)
            obs = env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
            frames = []
            oks, steps = [], []
            t0 = time.time()
            n_chunk = 0
            for task in tasks:
                start_info = env.get_info()
                obs = env.get_obs()
                plan: list = []
                ok = False
                for step in range(a.max_steps):
                    static, wrist = cc.obs_images(obs)
                    if len(frames) < 4000 and idx - a.start < a.videos:
                        frames.append(static)
                    if not plan:
                        g = torch.Generator().manual_seed(idx * 100_000 + n_chunk)
                        noise = torch.randn(1, CHUNK, 32, generator=g)
                        plan = list(pol.act(static, wrist, ann[task][0], noise=noise)[0])
                        n_chunk += 1
                    obs, _, _, info = env.step(plan.pop(0))
                    if cc.solved(oracle, start_info, info, task):
                        ok = True
                        break
                oks.append(ok)
                steps.append(step + 1)
                if not ok:
                    break
            row = {
                "idx": idx,
                "cond": cond,
                "tasks": list(tasks),
                "solved": int(sum(oks)),
                "subtask_ok": oks,
                "steps": steps,
                "sec": round(time.time() - t0, 1),
            }
            with ep_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"[calvin] {idx} solved {row['solved']}/5 {row['tasks'][: row['solved'] + 1]} {row['sec']}s", flush=True)
            if frames:
                import imageio

                imageio.mimwrite(out / f"video_{idx:04d}_{row['solved']}.mp4", frames[::2], fps=15)
    if a.worker >= 0:
        return
    rows = [json.loads(line) for line in ep_path.open()]
    s = summarize(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: s[k] for k in ("n", "avg_len", "success_at")}), flush=True)


if __name__ == "__main__":
    main()
