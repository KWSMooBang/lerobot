"""T039: object masks at the 16 × 16 patch level for the first policy call (CPU, LIBERO sim).

The 36 episodes are `ctl_tKK_train` variants with init mode "keep" (= the base LIBERO task KK and its stored init
state i, same BDDL). For each (suite, task, init) the scene is rebuilt exactly as LiberoEnv.reset does (fixed init
files of the env tag in LIBERO_CONFIG_PATH, set_init_state, 10 no-op settle steps), then MuJoCo segmentation is
rendered for agentview and the wrist camera at 360 × 360 and rotated 180° like the policy input frames.

Per object (objects + fixtures of the BDDL, plus cabinet drawers and stove burner as parts, robot, table) the
fraction of each 22.5 × 22.5 px patch covered by it → masks (n_obj, 2, 256) f32. Check: the rendered RGB frame vs the
stored call-0 frame (mean |diff| per pixel; the orientation is the one with the smallest diff).

  python vlm_instr_objmask.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path("/outputs/VLA-shortcut-exps/experiments/libero_vlm_instr_patch")
CACHE = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t039_vlm_instr_patch/objmask")
SUITE = {"goal": "libero_goal", "spatial": "libero_spatial", "object": "libero_object"}
CAMS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
HW = 360
PARTS = ("cabinet_top", "cabinet_middle", "cabinet_bottom", "burner")


def _patch_read_pixels() -> None:
    """robosuite's read_pixels overflows uint8 under NumPy 2 when segmentation=True; same logic with int64."""
    import mujoco
    from robosuite.utils import binding_utils as bu

    def read_pixels(self: Any, width: int, height: int, depth: bool = False, segmentation: bool = False) -> Any:
        viewport = mujoco.MjrRect(0, 0, width, height)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        dep = np.empty((height, width), dtype=np.float32) if depth else None
        mujoco.mjr_readPixels(rgb=rgb, depth=dep, viewport=viewport, con=self.con)
        if not segmentation:
            return (rgb, dep) if depth else rgb
        r = rgb.astype(np.int64)
        seg = r[..., 0] + r[..., 1] * 256 + r[..., 2] * 65536
        seg[seg >= self.scn.ngeom + 1] = 0
        ids = np.full((self.scn.ngeom + 1, 2), -1, np.int32)
        for i in range(self.scn.ngeom):
            g = self.scn.geoms[i]
            if g.segid != -1:
                ids[g.segid + 1] = (g.objtype, g.objid)
        return ids[seg]

    bu.MjRenderContext.read_pixels = read_pixels


def task_id_of(r: dict[str, str]) -> int:
    return int(r["episode"].split("_")[1][1:])  # ctl_tKK_train_iNN → KK


def render(args: tuple[dict[str, str], Path]) -> dict[str, Any]:
    r, cache = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    _patch_read_pixels()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = SUITE[r["suite"]]
    k, init = task_id_of(r), int(r["init"])
    b = benchmark.get_benchmark_dict()[suite]()
    t = b.get_task(k)
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=HW, camera_widths=HW, control_freq=20)
    env.reset()
    obs = env.set_init_state(b.get_task_init_states(k)[init])
    for _ in range(10):
        obs, *_ = env.step([0, 0, 0, 0, 0, 0, -1])
    sim, m = env.sim, env.sim.model
    bodies = [m.body_id2name(i) or "" for i in range(m.nbody)]
    objs = sorted(env.env.objects_dict) + sorted(env.env.fixtures_dict)
    with np.load(r["obs_path"]) as z:
        ref = {"agentview": z["image"][0], "wrist": z["image2"][0]}
    names = [*objs, *[f"{o}:{p}" for o in objs for p in PARTS if f"{o}_{p}" in bodies], "robot", "table"]
    masks = np.zeros((len(names), 2, 256), np.float32)
    check = {}
    for ci, (cam, cname) in enumerate(CAMS.items()):
        seg = sim.render(camera_name=cname, width=HW, height=HW, segmentation=True)[::-1, ::-1]
        rgb = obs[f"{cname}_image"]
        diffs = {o: float(np.abs(f.astype(float) - ref[cam].astype(float)).mean())
                 for o, f in (("rot180", rgb[::-1, ::-1]), ("none", rgb), ("vflip", rgb[::-1]), ("hflip", rgb[:, ::-1]))}  # fmt: skip
        check[cam] = diffs
        geom = np.where(seg[..., 0] == 5, seg[..., 1], -1)  # mjOBJ_GEOM
        body = np.full(geom.shape, "", dtype=object)
        ok = geom >= 0
        body[ok] = np.asarray(bodies, dtype=object)[m.geom_bodyid[geom[ok]]]
        for j, n in enumerate(names):
            if n == "robot":
                pix = np.vectorize(lambda s: s.startswith(("robot0", "gripper0", "mount0")))(body)
            elif n == "table":
                pix = body == "table"
            elif ":" in n:
                o, p = n.split(":")
                pix = body == f"{o}_{p}"
            else:
                pix = np.vectorize(lambda s, o=n: s.startswith(o + "_") or s == o)(body)
            # 360 px → 16 patches of 22.5 px: fraction covered per patch
            edges = np.round(np.linspace(0, HW, 17)).astype(int)
            frac = np.array([[pix[edges[a] : edges[a + 1], edges[c] : edges[c + 1]].mean() for c in range(16)]
                             for a in range(16)])  # fmt: skip
            masks[j, ci] = frac.ravel()
    goal = [list(map(str, g)) for g in env.env.parsed_problem["goal_state"]]
    env.close()
    d = cache / f"{r['suite']}_{r['task']}_i{init:02d}.npz"
    d.parent.mkdir(parents=True, exist_ok=True)
    meta = {"suite": suite, "task_id": k, "init": init, "bddl": bddl, "goal": goal, "check": check,
            "language": t.language}  # fmt: skip
    np.savez_compressed(d, masks=masks, names=np.asarray(names), meta=np.asarray(json.dumps(meta)))
    return {"dir": r["dir"], "path": str(d), "check": check, "goal": goal, "n_obj": len(names)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with open(Path(a.out) / "episodes.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    with Pool(min(a.workers, 8)) as pool:
        res = list(pool.imap(render, [(r, Path(a.cache)) for r in rows]))
    best = [min(x["check"][c], key=x["check"][c].get) for x in res for c in CAMS]
    diff = [x["check"][c]["rot180"] for x in res for c in CAMS]
    s = {"episodes": len(res), "orientation_best": {o: best.count(o) for o in set(best)},
         "rot180_mean_abs_diff": {"min": min(diff), "max": max(diff), "median": float(np.median(diff))},
         "per_episode": res}  # fmt: skip
    (Path(a.out) / "objmask_check.json").write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != "per_episode"}, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
