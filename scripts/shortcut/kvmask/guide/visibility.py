"""Target visibility at the first policy observation of every PSG-block episode (no policy).

For each (block, task, start state): build the same env as the eval worker (block_entry → sim.ProEnv, 256 px,
episode seed of the runner), reset (start state + OS-G relocation + 10 settle steps), render a MuJoCo segmentation
of the wrist (robot0_eye_in_hand) and agentview cameras, and count the pixels of the Reach target object
(every body of the object; part targets such as wooden_cabinet_1:middle use the whole object).

Run with the LIBERO-PRO venv python, MUJOCO_GL=egl:
    PYTHONPATH=scripts/shortcut:scripts/shortcut/bench $PRO_PY scripts/shortcut/kvmask/guide/visibility.py \
        --blocks PP-O PP-G PP-S OS-G --out <dir>/visibility.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[2]), str(HERE.parents[2] / "bench")]

import common  # noqa: E402,F401  (EGL vendor + MUJOCO_EGL_DEVICE_ID pinning, before robosuite)
from bench.libero_pro import catalog, sim  # noqa: E402
from bench.libero_pro.block_adapter import block_entry, load_block  # noqa: E402
from common import episode_seed  # noqa: E402

CAMS = {"wrist": "robot0_eye_in_hand", "agent": "agentview"}


def parse_range(s: str) -> list[int]:
    a, _, b = str(s).partition("-")
    return list(range(int(a), int(b or a) + 1))


def target_bodies(model, obj: str) -> set[int]:
    """Body ids of the object: the root body named like the object and every body below it."""
    names = [model.body_id2name(i) or "" for i in range(model.nbody)]
    roots = [i for i, n in enumerate(names) if n == obj or n.startswith(obj + "_")]
    ids = set(roots)
    for i in range(model.nbody):
        p = i
        while p > 0:
            if p in roots:
                ids.add(i)
                break
            p = int(model.body_parentid[p])
    return ids


_RENDERER: dict = {}


def seg_map(env, cam: str, hw: int):
    """(H, W) body id per pixel (-1 = not a geom)."""
    import mujoco

    s = env.sim
    m, d = s.model._model, s.data._data
    key = (id(m), hw)
    if key not in _RENDERER:
        for r in _RENDERER.values():
            r.close()
        _RENDERER.clear()
        _RENDERER[key] = mujoco.Renderer(m, hw, hw)
    r = _RENDERER[key]
    r.disable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    # own segmentation decode: mujoco.Renderer sizes its segid table by scene.ngeom, which some LIBERO scenes exceed
    sc = r._scene
    flags = sc.flags.copy()
    sc.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
    sc.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
    r._gl_context.make_current()
    mujoco.mjr_render(r._rect, sc, r._mjr_context)
    buf = np.empty((hw, hw, 3), np.uint8)
    mujoco.mjr_readPixels(buf, None, r._rect, r._mjr_context)
    np.copyto(sc.flags, flags)
    buf = np.flipud(buf).astype(np.int64)
    segid = buf[..., 0] + buf[..., 1] * 256 + buf[..., 2] * 65536  # 0 = background, else geom segid + 1
    geoms = [sc.geoms[i] for i in range(sc.ngeom)]
    table = np.full(max([g.segid for g in geoms] + [0]) + 2, -1, np.int64)
    for g in geoms:
        if g.segid >= 0 and g.objtype == int(mujoco.mjtObj.mjOBJ_GEOM):
            table[g.segid + 1] = s.model.geom_bodyid[g.objid]
    segid = np.clip(segid, 0, len(table) - 1)
    out = table[segid]
    return out


def rgb_render(env, cam: str, hw: int) -> np.ndarray:
    seg_map(env, cam, hw)  # makes the renderer
    r = next(iter(_RENDERER.values()))
    r.disable_segmentation_rendering()
    r.update_scene(env.sim.data._data, camera=cam)
    return r.render()


def seg_pixels(env, cam: str, hw: int, bodies: set[int]) -> tuple[int, float]:
    """mujoco.Renderer segmentation (robosuite's segmentation path overflows uint8 under numpy 2)."""
    import mujoco

    s = env.sim
    m, d = s.model._model, s.data._data
    key = (id(m), hw)
    if key not in _RENDERER:
        for r in _RENDERER.values():
            r.close()
        _RENDERER.clear()
        _RENDERER[key] = mujoco.Renderer(m, hw, hw)
    r = _RENDERER[key]
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=cam)
    seg = r.render()
    objid, objtype = seg[..., 0], seg[..., 1]
    geom = objtype == int(mujoco.mjtObj.mjOBJ_GEOM)
    gb = s.model.geom_bodyid
    mask = np.zeros(objid.shape, bool)
    gid = objid[geom]
    mask[geom] = np.isin(gb[gid], list(bodies))
    n = int(mask.sum())
    return n, n / mask.size


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", required=True)
    ap.add_argument("--starts", default=None, help="default: the block's own")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tasks", default=None, help="only these block task indices, e.g. 3-5")
    ap.add_argument("--hw", type=int, default=256)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default=None, help="dir: save an rgb | target-overlay png of the first start state")
    args = ap.parse_args()
    root = catalog.pro_root()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.dump:
        Path(args.dump).mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done.add((r["block"], r["task_id"], r["init_idx"]))
    f = out.open("a")
    for bname in args.blocks:
        blk = load_block(bname)
        starts = parse_range(args.starts or blk["start_states"])
        for task in blk["tasks"]:
            if args.tasks and int(task["index"]) not in parse_range(args.tasks):
                continue
            entry = block_entry(root, blk, task)
            todo = [i for i in starts if (bname, entry["task_id"], i) not in done]
            if not todo:
                continue
            env = sim.ProEnv(entry, hw=args.hw)
            tgt = [t.split(":")[0] for t in (entry["reach_target"] or [])]
            e = env.env.env
            bodies = set().union(*(target_bodies(e.sim.model, t) for t in tgt)) if tgt else set()
            objb = {o: target_bodies(e.sim.model, o) for o in e.objects_dict}
            for i in todo:
                env.reset(i, episode_seed(args.seed, 0, entry["task_id"], i))
                rec = {"block": bname, "task_id": entry["task_id"], "task": entry["task_name"], "init_idx": i,
                       "reach_rule": entry["reach_rule"], "reach_target": entry["reach_target"],
                       "place": entry.get("place"), "n_target_bodies": len(bodies),
                       **{k: v for k, v in getattr(env, "reloc_info", {}).items() if k == "reloc_dist_m"}}
                for k, cam in CAMS.items():
                    bm = seg_map(e, cam, args.hw)
                    n = int(np.isin(bm, list(bodies)).sum())
                    rec[f"{k}_px"], rec[f"{k}_frac"] = n, round(n / bm.size, 6)
                    rec[f"{k}_objects"] = {o: int(np.isin(bm, list(b)).sum()) for o, b in objb.items()}
                    if args.dump and i == todo[0]:
                        img = rgb_render(e, cam, args.hw)  # same orientation as the segmentation
                        ov = img.copy()
                        ov[np.isin(bm, list(bodies))] = (255, 0, 255)
                        from PIL import Image

                        Image.fromarray(np.concatenate([img, ov], 1)).save(
                            Path(args.dump) / f"{bname}_t{entry['task_id']:02d}_{k}.png")
                f.write(json.dumps(rec) + "\n")
                f.flush()
            env.close()
            print(bname, entry["task_id"], entry["task_name"], flush=True)
    f.close()


if __name__ == "__main__":
    main()
