"""T105: new VLABench primitive scenes with the benchmark's own generator (in-distribution = seen assets).

Each scene: python `random` and numpy seeded with 105000 + 1000·task_index + k, then
load_env(task, random_init=True, eval=False, run_mode="eval") (the same constructor the evaluator uses, with random
layout instead of an episode config), env.reset(), env.save() → the episode-config format of the track files
(the "robot" entry dropped and target_entity as a one-element list, as in track_1_in_distribution.json). Written per task as <out>/<task>.json (a list), then
merged with --merge into one track-format file {task: [cfg, ...]} that vlabench_single.py reads as --track <path>.

  python vlabench_scenes.py gen --tasks select_poker,select_fruit --n 100 --out DIR
  python vlabench_scenes.py merge --out DIR            # DIR/scenes_t105.json
  python vlabench_scenes.py check --out DIR --task select_poker --k 0    # rebuild twice: same images
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

SHORTCUT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SHORTCUT / "vlabench"))
sys.path.insert(0, str(SHORTCUT))
import vlabench_common as vc  # noqa: E402

SEED0 = 105000


def scene_seed(task: str, k: int) -> int:
    return SEED0 + 1000 * vc.TASKS.index(task) + k


def generate(task: str, k: int) -> dict:
    import importlib

    import VLABench.envs as E

    importlib.import_module("VLABench.robots")
    importlib.import_module("VLABench.tasks")
    if not vc._PRISTINE:
        vc._PRISTINE["task"] = copy.deepcopy(E.TASK_CONFIG)
        vc._PRISTINE["robot"] = copy.deepcopy(E.ROBOT_CONFIG)
    E.TASK_CONFIG.clear()
    E.TASK_CONFIG.update(copy.deepcopy(vc._PRISTINE["task"]))
    E.ROBOT_CONFIG.clear()
    E.ROBOT_CONFIG.update(copy.deepcopy(vc._PRISTINE["robot"]))
    s = scene_seed(task, k)
    random.seed(s)
    np.random.seed(s)
    env = E.load_env(task, random_init=True, eval=False, run_mode="eval")
    try:
        env.reset()
        cfg = env.save()
    finally:
        env.close()
    cfg.pop("robot", None)
    if isinstance(cfg["task"].get("target_entity"), str):  # the track files hold it as a one-element list
        cfg["task"]["target_entity"] = [cfg["task"]["target_entity"]]
    return json.loads(json.dumps(cfg, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def gen(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for task in a.tasks.split(","):
        f = out / f"{task}.json"
        fs = out / f"{task}_skipped.json"
        cfgs = json.loads(f.read_text()) if f.exists() else []
        skipped = json.loads(fs.read_text()) if fs.exists() else []
        t0 = time.time()
        k = max([c["t105"]["k"] for c in cfgs] + [s["k"] for s in skipped], default=-1) + 1
        while len(cfgs) < a.n:  # seeds whose scene is physically unstable at reset are skipped (recorded)
            try:
                cfg = generate(task, k)
            except Exception as e:  # dm_control PhysicsError (mjWARN_BADQACC) during the reset settle
                skipped.append({"k": k, "seed": scene_seed(task, k), "error": f"{type(e).__name__}: {str(e)[:120]}"})
                fs.write_text(json.dumps(skipped, indent=1))
                k += 1
                continue
            cands = vc.candidates(task, cfg)  # raises if the scene's candidate mapping is not understood
            cfg["t105"] = {"seed": scene_seed(task, k), "k": k, "n_cands": len(cands)}
            cfgs.append(cfg)
            f.write_text(json.dumps(cfgs))
            k += 1
        print(f"[ok] {task} {len(cfgs)} scenes {time.time() - t0:.0f}s", flush=True)


def merge(a: argparse.Namespace) -> None:
    out = Path(a.out)
    track = {t: json.loads((out / f"{t}.json").read_text()) for t in vc.TASKS if (out / f"{t}.json").exists()}
    old = vc.track_configs("track_1_in_distribution")

    def sig(c: dict) -> tuple:
        return tuple(sorted((x["name"], tuple(np.round(x.get("position", [0, 0, 0]), 3))) for x in
                            c["task"]["components"]))

    for t, cfgs in track.items():
        dup = len({sig(c) for c in cfgs} & {sig(c) for c in old[t]})
        same = len(cfgs) - len({sig(c) for c in cfgs})
        print(f"{t}: {len(cfgs)} scenes, {dup} equal to a track-1 scene, {same} repeated, "
              f"candidates {np.mean([c['t105']['n_cands'] for c in cfgs]):.1f}")
    (out / "scenes_t105.json").write_text(json.dumps(track))
    print(f"-> {out / 'scenes_t105.json'}")


def check(a: argparse.Namespace) -> None:
    cfg = json.loads((Path(a.out) / f"{a.task}.json").read_text())[a.k]
    imgs = []
    for _ in range(2):
        env = vc.make_env(a.task, cfg)
        try:
            imgs.append(vc.observe(env)[0])
        finally:
            env.close()
    d = max(int(np.abs(x.astype(int) - y.astype(int)).max()) for x, y in zip(*imgs))
    print(f"{a.task} scene {a.k}: rebuilt twice, max pixel difference {d}; candidates {list(vc.candidates(a.task, cfg))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gen", "merge", "check"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(vc.TASKS))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--task", default="select_poker")
    ap.add_argument("--k", type=int, default=0)
    a = ap.parse_args()
    {"gen": gen, "merge": merge, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
