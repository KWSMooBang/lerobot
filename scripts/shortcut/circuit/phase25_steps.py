"""Circuit tracing T085: attribution graphs at every denoising step and on the final action, one rollout per task.

Question (human, 2026-12-14): T053 drew its graphs on 4 dataset frames (one per suite) with J = one velocity dim
averaged over the whole 50-step chunk at steps 0 and 9. Here: one rollout per task (4 suites × 10 tasks, the
original instruction, init 0), one frame each, J = the executed part of the chunk (the first 10 of 50 positions,
run_eval --n-action-steps 10) of x / y / z / gripper. Graphs with edges at every denoising step k = 0–9
(J = −mean v_k[:10, d] with x_k held at the recorded trajectory: + = the action grows) and on the final action
chunk (J = mean x_N[:10, d], gradients through all ten steps: graph_a.py --steps f).

Steps:
  rollout    run_eval C0, tasks 0–9, init 0, SC_WIRE=1 (the observation of every policy call), one job per suite
  frames     one call per episode, halfway between the start and the first grasp (the approach); 20% of the calls
             when nothing is grasped. Writes frames.csv (the graph_a.py --wire table).
  graphs     graph_a.py per observation (steps f,0–9 × 4 targets, --tc-device cpu), a queue over --gpus
Extension (human, 2026-12-14: "분석프레임을 테스크 완료할때까지에 대해서 확장"):
  frames-all every policy call of the 40 episodes up to the end (success = task completion), with a phase label
             from the executed gripper command and the grasp state (reach / close / carry / release), the
             position in the episode, and a level for coarse-to-fine order (0: call % 4 == 0, 1: call % 2 == 0,
             2: odd). The noise is the episode's (noise_key 85000 + episode index), so the frames.csv calls get
             the same noise as in run1. Writes <out>/frames_all.csv; --run1 marks the calls run1 already did.
  graphs --frames frames_all.csv --levels 0 --level-order --skip-run1 --batch 4
             same queue (steps f,0–9), only the given levels, several observations per graph_a process
             (--out-per-obs). Human: every 4th call first (level 0).
Analysis: phase25_summary.py.
Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase25_steps.py {rollout,frames,graphs} --out <dir>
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

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
TARGETS = "x@exec,y@exec,z@exec,grip@exec"


def rollout(a: argparse.Namespace) -> None:
    from collect import gpu_lock

    gpus = [int(g) for g in a.gpus.split(",")]
    root = Path(a.out) / "rollouts"
    jobs = [(s, gpus[i % len(gpus)]) for i, s in enumerate(a.suites.split(","))]

    def run(suite: str, gpu: int) -> None:
        jd = root / suite
        jd.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(SHORTCUT / "run_eval.py"), "--policy", "pi05", "--suite", suite, "--condition", "C0",
               "--instr-set", str(SHORTCUT / "instructions" / f"{suite}.json"), "--tasks", a.tasks, "--episodes", "1",
               "--video", "all", "--out", str(jd)]
        if a.max_steps:
            cmd += ["--max-steps", str(a.max_steps)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), SC_WIRE="1")
        t0 = time.time()
        with open(jd / "run.log", "a") as f:
            rc = subprocess.call(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] {suite} gpu{gpu} {time.time() - t0:.0f}s", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, sorted(set(gpus)), allow_any=True)  # GPUs 0, 1, 2: explicit instruction for this task
        ts = [threading.Thread(target=run, args=j) for j in jobs]
        for t in ts:
            t.start()
            time.sleep(20)
        for t in ts:
            t.join()


def frames(a: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd

    root = Path(a.out)
    rows = []
    for suite in SUITES:
        ep_file = root / "rollouts" / suite / "episodes.jsonl"
        if not ep_file.exists():
            continue
        for line in ep_file.read_text().splitlines():
            e = json.loads(line)
            wf = root / "rollouts" / suite / "wire" / Path(e["steps_file"]).relative_to("steps")
            z = np.load(wf)
            t = z["t"]
            g = e.get("first_grasp_t")
            if g is not None:
                call = int(np.argmin(np.abs(t - g / 2)))
                rule = "half_to_grasp"
            else:
                call = int(round(0.2 * (len(t) - 1)))
                rule = "20pct"
            call = max(call, 1)
            rows.append(dict(suite=suite, task_id=e["task_id"], instr=e["instruction"], file=str(wf), call=call,
                             env_step=int(t[call]), n_calls=len(t), first_grasp_t=g, rule=rule,
                             first_grasp_object=e.get("first_grasp_object"), success=e["success_orig"],
                             n_steps=e["n_steps"]))
    df = pd.DataFrame(rows).sort_values(["suite", "task_id"]).reset_index(drop=True)
    df.insert(0, "obs", np.arange(len(df)))
    df["label"] = df.suite
    df["noise_key"] = 85000 + df.obs  # graph_a.py: noise_for(noise_key, call)
    df.to_csv(root / "frames.csv", index=False)
    print(df[["obs", "suite", "task_id", "call", "n_calls", "first_grasp_t", "success", "instr"]].to_string())


def frames_all(a: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd

    root = Path(a.out)
    src = Path(a.rollouts) if a.rollouts else root
    r1 = pd.read_csv(Path(a.run1) / "frames.csv") if a.run1 else None
    rows = []
    for suite in SUITES:
        ep_file = src / "rollouts" / suite / "episodes.jsonl"
        if not ep_file.exists():
            continue
        for line in ep_file.read_text().splitlines():
            e = json.loads(line)
            rel = Path(e["steps_file"]).relative_to("steps")
            z = np.load(src / "rollouts" / suite / "wire" / rel)
            st = np.load(src / "rollouts" / suite / "steps" / rel)
            cmd_, held_ = st["gripper_cmd"], st["grasped"]
            n_env = len(cmd_)
            n_grasp, prev_held = 0, False
            for c, t in enumerate(z["t"].tolist()):
                held = bool(held_[t]) if t < n_env else prev_held
                if held and not prev_held:
                    n_grasp += 1
                prev_held = held
                cm = float(cmd_[t:min(t + 10, n_env)].mean()) if t < n_env else float("nan")
                phase = ("carry" if cm > 0 else "release") if held else ("close" if cm > 0 else "reach")
                rows.append(dict(suite=suite, task_id=e["task_id"], instr=e["instruction"],
                                 file=str(src / "rollouts" / suite / "wire" / rel), call=c, env_step=int(t),
                                 n_calls=len(z["t"]), rel=c / max(len(z["t"]) - 1, 1), phase=phase, cmd=cm,
                                 held=held, held_obj=str(held_[t]) if t < n_env else "", n_grasp=n_grasp,
                                 first_grasp_t=e.get("first_grasp_t"), success=e["success_orig"],
                                 n_steps=e["n_steps"], level=0 if c % 4 == 0 else (1 if c % 2 == 0 else 2)))
    df = pd.DataFrame(rows).sort_values(["suite", "task_id", "call"]).reset_index(drop=True)
    eps = df[["suite", "task_id"]].drop_duplicates().reset_index(drop=True)
    eps["ep_idx"] = np.arange(len(eps))  # = run1 obs (frames.csv is sorted by suite, task_id too)
    df = df.merge(eps, on=["suite", "task_id"], how="left")
    df.insert(0, "obs", np.arange(len(df)))
    df["label"] = df.suite
    df["noise_key"] = 85000 + df.ep_idx  # graph_a.py: noise_for(noise_key, call) — the run1 noise for the same call
    df["run1_obs"] = -1
    if r1 is not None:
        m = df.reset_index().merge(r1[["obs", "suite", "task_id", "call"]].rename(columns={"obs": "r1"}),
                                   on=["suite", "task_id", "call"])
        df.loc[m["index"], "run1_obs"] = m.r1.to_numpy()
        assert (df.loc[df.run1_obs >= 0, "ep_idx"] == df.loc[df.run1_obs >= 0, "run1_obs"]).all()
    df.to_csv(root / "frames_all.csv", index=False)
    print(df.groupby("suite").agg(n=("obs", "size"), episodes=("ep_idx", "nunique")).to_string())
    print(df.groupby(["level"]).size().to_string(), "\n", df.phase.value_counts().to_string())
    print(f"run1 calls marked: {(df.run1_obs >= 0).sum()}")


def graphs(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.out)
    ftab = root / a.frames
    tab = pd.read_csv(ftab)
    if a.skip_run1 and "run1_obs" in tab:
        tab = tab[tab.run1_obs < 0]
    if a.obs:
        tab = tab[tab.obs.isin([int(o) for o in a.obs.split(",")])]
    if a.levels:
        tab = tab[tab.level.isin([int(v) for v in a.levels.split(",")])]
    if a.level_order:  # coarse-to-fine: every 4th call of every episode, then every 2nd, then the rest
        tab = tab.assign(_o=tab.groupby(["level", "ep_idx"]).cumcount()).sort_values(["level", "_o", "ep_idx"])
    obs = tab.obs.astype(int).tolist()
    q: Queue = Queue()
    for i in range(0, len(obs), a.batch):
        q.put(obs[i:i + a.batch])
    lock = threading.Lock()
    per_obs = a.batch > 1 or a.frames != "frames.csv"

    def worker(gpu: int) -> None:
        while True:
            try:
                ob = q.get_nowait()
            except Exception:
                return
            if per_obs:  # <root>/graphs/o<obs:03d>/ per observation (graph_a --out-per-obs)
                od = root / "graphs"
                logf = od / f"run_o{ob[0]:03d}.log"
            else:
                od = root / "graphs" / f"o{ob[0]:02d}"
                logf = od / "run.log"
            od.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(HERE / "graph_a.py"), "--out", str(od), "--wire", str(ftab),
                   "--obs", ",".join(map(str, ob)), "--steps", a.steps, "--targets", a.targets, "--tc-device", "cpu",
                   "--gpu", str(gpu), "--save-te", str(a.save_te), "--n-check", str(a.n_check)]
            if per_obs:
                cmd.append("--out-per-obs")
            t0 = time.time()
            with open(logf, "a") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ))
            with lock:
                print(f"[{'ok' if rc == 0 else f'FAIL rc={rc}'}] o{','.join(map(str, ob))} gpu{gpu} "
                      f"{time.time() - t0:.0f}s {time.strftime('%H:%M:%S')}", flush=True)

    ts = [threading.Thread(target=worker, args=(int(g),)) for g in a.gpus.split(",")]
    for t in ts:
        t.start()
        time.sleep(60)  # stagger model / transcoder loads
    for t in ts:
        t.join()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("rollout", "frames", "frames-all", "graphs"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke")
    ap.add_argument("--obs", default="", help="graphs: comma list (default all)")
    ap.add_argument("--steps", default="f,0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--targets", default=TARGETS)
    ap.add_argument("--save-te", type=int, default=10000)
    ap.add_argument("--n-check", type=int, default=40)
    ap.add_argument("--rollouts", default="", help="frames-all: the run whose rollouts/ to read (default --out)")
    ap.add_argument("--run1", default="", help="frames-all: mark the calls this run's frames.csv already has")
    ap.add_argument("--frames", default="frames.csv", help="graphs: the table under --out (frames_all.csv)")
    ap.add_argument("--skip-run1", action="store_true", help="graphs: leave out run1_obs >= 0")
    ap.add_argument("--level-order", action="store_true", help="graphs: level 0 calls of all episodes first")
    ap.add_argument("--batch", type=int, default=1, help="graphs: observations per graph_a process")
    ap.add_argument("--levels", default="", help="graphs: only these levels (0 = every 4th call)")
    a = ap.parse_args()
    {"rollout": rollout, "frames": frames, "frames-all": frames_all, "graphs": graphs}[a.cmd](a)


if __name__ == "__main__":
    main()
