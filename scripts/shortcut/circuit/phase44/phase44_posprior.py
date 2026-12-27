"""T106 position prior (VLA-paper session request): does the agentview K/V carry where the pick object sat in training?

LIBERO-Object (openpi's official pi05_libero, 10-step chunk replanned every 5 steps). Every task's pick object sits in
one of two fixed training slots (init-to-init jitter ≤ 1.1 cm). A scene pair is
  ID  = the task's clean init state (object at its training position),
  OOD = the same init state with only the pick object moved in xy by `dxy` (|dxy| 0.14 or 0.21 m = LIBERO-PRO
        x/y0.2 · 0.3 shifts), a physics move: run_eval SC_MOVE adds dxy to the object's free-joint xy in the init
        state before LIBERO's settle steps.
The ID scene's images at the OOD rollout's robot pose come from run_eval's twin (SC_TWIN "move": the twin env takes
the real state and draws the object's body subtree shifted back by −dxy in the render-time kinematics; z, rotation,
robot, other objects and lights as rendered). C (control) = the object drawn at a third position, the same distance
from the OOD position as ID (dxy turned ±90°).

  select   per task: candidate moves (4 directions × 2 sizes) with a centre gap ≥ MIN_GAP to every other object and
           ≥ BASKET_GAP to the basket; each kept move is checked on every init (INITS): physics move lands within
           SETTLE_TOL, the object keeps its height, no other object moves, the object is visible in the agentview
           (segmentation pixels ≥ VIS_MIN × ID's), the twin of the OOD state with no move = the real observation
           (bit for bit), and the twin drawn back to ID ≈ the real ID scene's observation (pixels; segmentation
           centroid). → OUT/scenes.json, OUT/select/*.png
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parents[1]
for p in (str(SHORTCUT), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)
if os.environ.get("T106_RE_DIR"):  # testing: a scratch copy of run_eval.py ahead of the repo's
    sys.path.insert(0, os.environ["T106_RE_DIR"])

OUT = Path(os.environ.get("T106_OUT", "/outputs/VLA-MI/circuit_tracing/phase44_posprior"))
CKPT = "openpi:pi05_libero"
N_ACT = 5  # phase26_pairs.ckpt_args: openpi's own setting
SEED = 7  # run_eval default
SUITE = "libero_object"
INITS = tuple(range(10, 20))  # phase43's main init split
MAGS = (0.14, 0.21)  # m: LIBERO-PRO x/y0.2 (13–15 cm) and x/y0.3 (20–22 cm) target shifts
DIRS = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
MIN_GAP = 0.10  # m, centre distance to every other object (LIBERO-PRO x/y layouts: ≥ 10.9 cm)
BASKET_GAP = 0.15
SETTLE_TOL = 0.01  # m, moved object's xy after the settle steps vs init xy + dxy
Z_TOL = 0.005  # m, its height vs the clean scene's
OTHER_TOL = 0.002  # m, any other object's xyz vs the clean scene's
VIS_MIN = 0.5  # agentview pixels of the moved object / the ID scene's
HW = (256, 256)
CAMS = {"agentview": "agentview_image", "robot0_eye_in_hand": "robot0_eye_in_hand_image"}


def re_mod() -> Any:
    import run_eval

    return run_eval


def make_env(task: int, hw: tuple[int, int] = HW) -> Any:
    re_ = re_mod()
    lib = re_.libero()
    suite = lib.get_suite(SUITE)
    return lib.LiberoEnv(suite, task, SUITE, obs_type="pixels_agent_pos", observation_height=hw[0],
                         observation_width=hw[1], control_mode="relative",
                         episode_length=lib.TASK_SUITE_MAX_STEPS[SUITE])


def ep_seed(task: int, init: int) -> int:
    from common import episode_seed

    return episode_seed(SEED, 0, task, init)


def reset(env: Any, task: int, init: int, obj: str | None, dxy: tuple[float, float] | None) -> Any:
    """run_eval's reset (EpisodeStepper.reset) with or without the SC_MOVE physics move."""
    re_ = re_mod()
    if "_t106_orig" not in env.__dict__:
        env._ensure_env()
        env._t106_orig = np.array(env._init_states, copy=True)
    env._init_states = np.array(env._t106_orig, copy=True)
    re_._MOVE.clear()
    if dxy is not None:
        re_._MOVE.update(obj=obj, dxy=list(dxy))
        re_.move_init_state(env, init)
    s = ep_seed(task, init)
    np.random.seed(s % 2**32)
    env.init_state_id = init
    obs, _ = env.reset(seed=s)
    return obs


def twin_reset(tw: Any, task: int, init: int) -> None:
    s = ep_seed(task, init)
    rng = np.random.get_state()
    np.random.seed(s % 2**32)
    tw.init_state_id = init
    tw.reset(seed=s)
    np.random.set_state(rng)


def objects_xyz(env: Any) -> dict[str, np.ndarray]:
    e = re_mod().inner(env)
    return {n: e.sim.data.body_xpos[e.obj_body_id[n]].copy() for n in e.objects_dict}


def geom_owner(sim: Any, obj_root_body: str) -> np.ndarray:
    """Geom ids of one object's body subtree."""
    m = sim.model
    root = m.body_name2id(obj_root_body)
    bodies = np.where(np.asarray(m.body_rootid) == root)[0]
    return np.where(np.isin(np.asarray(m.geom_bodyid), bodies))[0]


def seg_stats(seg: np.ndarray, geoms: np.ndarray) -> tuple[int, list[float] | None]:
    mask = (seg[..., 0] == 5) & np.isin(seg[..., 1], geoms)  # objtype 5 = geom
    n = int(mask.sum())
    if not n:
        return 0, None
    ys, xs = np.nonzero(mask)
    return n, [float(xs.mean()), float(ys.mean())]


def rot90(v: tuple[float, float], sign: int) -> tuple[float, float]:
    return (-sign * v[1], sign * v[0])


def candidates(pos: dict[str, np.ndarray], tgt: str) -> list[dict]:
    """Moves of the pick object (and their C controls) that keep the centre gaps."""
    others = {n: p[:2] for n, p in pos.items() if n != tgt}
    t0 = pos[tgt][:2]

    def gap(xy: np.ndarray) -> float:
        return min(np.linalg.norm(xy - p) - (BASKET_GAP - MIN_GAP if n.startswith("basket") else 0.0)
                   for n, p in others.items())

    out = []
    for dname, u in DIRS.items():
        for mag in MAGS:
            dxy = (round(u[0] * mag, 4), round(u[1] * mag, 4))
            ood = t0 + np.array(dxy)
            g = gap(ood)
            cands_c = []
            for sgn in (1, -1):  # C: the object drawn at OOD + rot±90(ID − OOD)
                cd = rot90((-dxy[0], -dxy[1]), sgn)
                gc = gap(ood + np.array(cd))
                if gc >= MIN_GAP:
                    cands_c.append(dict(c_delta=[round(cd[0], 4), round(cd[1], 4)], c_gap=round(float(gc), 4)))
            out.append(dict(move=f"{dname}{mag:.2f}", dir=dname, mag=mag, dxy=list(dxy), gap=round(float(g), 4),
                            ok_geom=bool(g >= MIN_GAP), c=cands_c[0] if cands_c else None))
    return out


def pix_diff(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a.astype(int) - b.astype(int)).max(-1)
    return dict(max=int(d.max()), mean=round(float(d.mean()), 4), frac_gt8=round(float((d > 8).mean()), 5))


def select(a: argparse.Namespace) -> None:
    import imageio.v2 as imageio

    re_ = re_mod()
    out = OUT / "select"
    out.mkdir(parents=True, exist_ok=True)
    tasks = range(10) if not a.tasks else [int(x) for x in a.tasks.split(",")]
    inits = INITS if not a.inits else tuple(int(x) for x in a.inits.split(","))
    for task in tasks:
        tic = time.time()
        env, tw = make_env(task), make_env(task)
        re_._TWIN.clear()
        re_._TWIN.update(env=tw, cams=["cam1", "cam2"])
        reset(env, task, inits[0], None, None)
        e = re_.inner(env)
        tgt = list(e.obj_of_interest)[0]
        lang = re_.libero().get_suite(SUITE).tasks[task].language
        pos0 = objects_xyz(env)
        moves = candidates(pos0, tgt)
        trow = dict(task=task, obj=tgt, lang=lang, xy_clean=[round(float(v), 4) for v in pos0[tgt][:2]],
                    others={n: [round(float(v), 4) for v in p[:2]] for n, p in pos0.items() if n != tgt},
                    moves=moves)
        for mv in moves:
            if not mv["ok_geom"]:
                continue
            checks = []
            for init in inits:
                # ID: the clean scene; its real observation and segmentation
                re_.install_render_capture(env)
                obs_id = reset(env, task, init, None, None)
                pos_id = objects_xyz(env)
                geoms = geom_owner(e_sim(env), re_.inner(env).objects_dict[tgt].root_body)
                seg_id = {c: re_.seg_render(e_sim(env), c, HW)
                          for c in CAMS}
                # OOD: the physics move
                re_.install_render_capture(env)
                obs_ood = reset(env, task, init, tgt, tuple(mv["dxy"]))
                rec = re_.move_record(env, init)
                pos_ood = objects_xyz(env)
                seg_ood = {c: re_.seg_render(e_sim(env), c, HW)
                           for c in CAMS}
                g_ood = geom_owner(e_sim(env), re_.inner(env).objects_dict[tgt].root_body)
                twin_reset(tw, task, init)
                re_._TWIN["move"] = []
                same, _ = re_.twin_render(obs_ood)  # twin, nothing moved = the real observation
                re_._TWIN["move"] = [[tgt, -mv["dxy"][0], -mv["dxy"][1]]]
                back, seg_back = re_.twin_render(obs_ood, seg_cams=tuple(CAMS), seg_hw=HW)
                g_tw = geom_owner(tw._env.sim, re_.inner(tw).objects_dict[tgt].root_body)
                ck: dict[str, Any] = dict(init=init)
                land = np.array(pos_ood[tgt][:2]) - np.array(rec["xy_target"])
                ck["land_err"] = round(float(np.linalg.norm(land)), 5)
                ck["dz"] = round(float(pos_ood[tgt][2] - pos_id[tgt][2]), 5)
                ck["other_max"] = round(float(max(np.linalg.norm(pos_ood[n] - pos_id[n]) for n in pos_id if n != tgt)),
                                        5)
                for c, key in CAMS.items():
                    n_id, cen_id = seg_stats(seg_id[c], geoms)
                    n_ood, _ = seg_stats(seg_ood[c], g_ood)
                    n_bk, cen_bk = seg_stats(seg_back[c], g_tw)
                    ck[c] = dict(px_id=n_id, px_ood=n_ood, px_twin_id=n_bk,
                                 cen_err=(round(float(np.hypot(cen_bk[0] - cen_id[0], cen_bk[1] - cen_id[1])), 3)
                                          if cen_id and cen_bk else None),
                                 twin_same=pix_diff(same["pixels"][key_of(same, key)], obs_ood["pixels"][key_of(obs_ood, key)]),
                                 twin_vs_id=pix_diff(back["pixels"][key_of(back, key)], obs_id["pixels"][key_of(obs_id, key)]),
                                 ood_vs_id=pix_diff(obs_ood["pixels"][key_of(obs_ood, key)],
                                                    obs_id["pixels"][key_of(obs_id, key)]))
                av = ck["agentview"]
                ck["ok"] = bool(ck["land_err"] <= SETTLE_TOL and abs(ck["dz"]) <= Z_TOL and ck["other_max"] <= OTHER_TOL
                                and av["px_id"] > 0 and av["px_ood"] >= VIS_MIN * av["px_id"]
                                and av["twin_same"]["max"] == 0 and ck["robot0_eye_in_hand"]["twin_same"]["max"] == 0)
                checks.append(ck)
                if init == inits[0]:
                    k1, k2 = key_of(obs_id, "agentview_image"), key_of(obs_id, "robot0_eye_in_hand_image")
                    row1 = np.concatenate([obs_id["pixels"][k1], obs_ood["pixels"][k1], back["pixels"][k1]], 1)
                    row2 = np.concatenate([obs_id["pixels"][k2], obs_ood["pixels"][k2], back["pixels"][k2]], 1)
                    imageio.imwrite(out / f"t{task}_{mv['move']}.png", np.concatenate([row1, row2], 0)[::-1, ::-1])
            mv["checks"] = checks
            mv["ok"] = all(c["ok"] for c in checks)
            print(f"[task {task}] {tgt} {mv['move']} gap {mv['gap']:.3f} ok {mv['ok']} "
                  f"land {max(c['land_err'] for c in checks):.4f} dz {max(abs(c['dz']) for c in checks):.4f} "
                  f"other {max(c['other_max'] for c in checks):.4f} "
                  f"px {min(c['agentview']['px_ood'] / max(c['agentview']['px_id'], 1) for c in checks):.2f} "
                  f"twin_vs_id av {max(c['agentview']['twin_vs_id']['max'] for c in checks)}/"
                  f"{max(c['agentview']['twin_vs_id']['frac_gt8'] for c in checks):.4f} "
                  f"wr {max(c['robot0_eye_in_hand']['twin_vs_id']['max'] for c in checks)}/"
                  f"{max(c['robot0_eye_in_hand']['twin_vs_id']['frac_gt8'] for c in checks):.4f} "
                  f"cen {max((c['agentview']['cen_err'] or 0) for c in checks):.2f}", flush=True)
        (out / f"scene_t{task}.json").write_text(json.dumps(trow, indent=1))
        env.close()
        tw.close()
        print(f"[task {task}] done {time.time() - tic:.0f}s", flush=True)
    merge_scenes()


def merge_scenes() -> dict[str, Any]:
    """OUT/scenes.json from the per-task select files (shards may run in parallel)."""
    rows = {str(json.loads(f.read_text())["task"]): json.loads(f.read_text())
            for f in sorted((OUT / "select").glob("scene_t*.json"))}
    (OUT / "scenes.json").write_text(json.dumps(rows, indent=1))
    return rows


# ------------------------------------------------------------------ open-loop

ALL_L = list(range(18))
L_WIN = {"L0-7": list(range(0, 8)), "L8-15": list(range(8, 16)), "L16-17": [16, 17]}
OPEN_INITS = (10, 11)
OPEN_CALLS = (2, 4, 6, 8, 10)  # policy calls measured (env steps 10–50: the approach), while the gripper has not
# touched the pick object (test episode, 12-27: calls 0 and 12–14 had ‖a_S − a_T‖ below the noise floor)


def valid_moves(task: int) -> list[dict]:
    """The task's study moves: the directions (DIRS order, at most 2) whose two sizes both passed select on every
    init — 2 directions × 2 sizes per task ([] for a task not selected yet). Every task's pick object sits in one
    of two training slots, and each slot leaves exactly two such directions (slot (−0.12, −0.24): −x, −y; slot
    (0.05, −0.10): +x, +y)."""
    rows = json.loads((OUT / "scenes.json").read_text())
    ok = [m for m in rows.get(str(task), {}).get("moves", []) if m.get("ok")]
    dirs = [d for d in DIRS if sum(m["dir"] == d for m in ok) == len(MAGS)][:2]
    return [m for m in ok if m["dir"] in dirs]


def kv(region: str, layers: list[int] = ALL_L) -> list[dict]:
    return [{"layers": layers, "region": region}]


def open_conds(instr: str, reverse: bool = False) -> dict[str, tuple[str, dict]]:
    """{condition: (twin source, patch spec)}. Source "src" = the other scene of the pair (ID for an OOD rollout,
    OOD for an ID rollout), drawn in both cameras ("full") or only in the agentview ("t_"); "c" = the object drawn
    at the control position (OOD rollouts only)."""
    sm = {instr: instr}

    def full(**k: Any) -> dict:
        return {"source_map": sm, "src_images": ["cam1", "cam2"], **k}

    def third(**k: Any) -> dict:
        return {"source_map": sm, "src_images": ["cam1"], **k}

    c: dict[str, tuple[str, dict]] = {
        "all": ("src", full(kv=kv("all"))),  # = the policy seeing the other scene (check: = a_S)
        "img": ("src", full(kv=kv("img"))),
        "cam1": ("src", full(kv=kv("cam1"))),
        "cam2": ("src", full(kv=kv("cam2"))),
        "text": ("src", full(kv=kv("text"))),
        "t_all": ("src", third(kv=kv("all"))),  # = the policy seeing the other scene's agentview only (= a_S3)
        "t_cam1": ("src", third(kv=kv("cam1"))),
        "t_cam2": ("src", third(kv=kv("cam2"))),
    }
    if reverse:
        return c
    for w in ("L0-7", "L8-15"):  # L16-17 ≤ 0.2 and img L0-7 ≈ 0 in the test episode
        c[f"cam1_{w}"] = ("src", full(kv=kv("cam1", L_WIN[w])))
        c[f"cam2_{w}"] = ("src", full(kv=kv("cam2", L_WIN[w])))
    c["img_L8-15"] = ("src", full(kv=kv("img", L_WIN["L8-15"])))
    # T101-style residual windows on the agentview tokens (source: the other scene's agentview only)
    c["t_res_s0_e7"] = ("src", third(resid=[{"layer": 0, "region": "cam1"},
                                           {"layer": 8, "region": "cam1", "from": "target"}]))
    c["t_res_s8"] = ("src", third(resid=[{"layer": 8, "region": "cam1"}]))
    c["c_all"] = ("c", full(kv=kv("all")))
    c["c_cam1"] = ("c", full(kv=kv("cam1")))
    c["c_img"] = ("c", full(kv=kv("img")))
    return c


def open_episodes() -> list[dict]:
    """OOD rollouts: every valid move × OPEN_INITS; ID rollouts: one per (task, init), every valid move a source."""
    eps = []
    for task in range(10):
        moves = valid_moves(task)
        if not moves:
            continue
        for init in OPEN_INITS:
            for m in moves:
                eps.append(dict(base="ood", task=task, init=init, move=m["move"], dxy=m["dxy"],
                                c=m["c"]["c_delta"] if m.get("c") else None))
            eps.append(dict(base="id", task=task, init=init, move="clean", dxy=None, c=None,
                            moves=[dict(move=m["move"], dxy=m["dxy"]) for m in moves]))
    return eps


def wait_free_mem(gpu: int, need_mib: int = 13000) -> None:
    import subprocess

    while True:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i",
                              str(gpu)], capture_output=True, text=True, env=dict(os.environ,
                                                                                    CUDA_DEVICE_ORDER="PCI_BUS_ID"))
        free = int(out.stdout.strip())
        if free >= need_mib:
            return
        print(f"[wait-mem] gpu{gpu} free {free} MiB", flush=True)
        time.sleep(60)


def open_run(a: argparse.Namespace) -> None:
    import torch

    import patch_hooks as ph
    from common import Variant, load_policy
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.relative_action_processor import bind_relative_anchor
    from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    re_ = re_mod()
    out = OUT / "open"
    (out / "ep").mkdir(parents=True, exist_ok=True)
    eps = [e for i, e in enumerate(open_episodes()) if i % a.workers == a.worker]
    if a.tasks:
        eps = [e for e in eps if e["task"] in {int(x) for x in a.tasks.split(",")}]
    if a.limit:
        eps = eps[:a.limit]
    todo = [e for e in eps if not (out / "ep" / f"{e['base']}_t{e['task']}_{e['move']}_i{e['init']}.npz").exists()]
    print(f"{len(todo)}/{len(eps)} open-loop episodes to run (worker {a.worker}/{a.workers})", flush=True)
    if not todo:
        return
    wait_free_mem(a.gpu)
    policy, pre, post, env_pre, env_post, _, meta = load_policy("pi05", CKPT, SUITE, N_ACT, "cuda")
    hw = tuple(meta["env_observation_hw"])
    ch, mad = policy.config.chunk_size, policy.config.max_action_dim
    lib = re_.libero()
    suite = lib.get_suite(SUITE)
    max_steps = lib.TASK_SUITE_MAX_STEPS[SUITE]

    def chunk(b: dict, noise: torch.Tensor, override: dict[int, torch.Tensor] | None = None) -> np.ndarray:
        """predict_action_chunk with some cameras' embed-format images replaced (no patch attached)."""
        with torch.no_grad():
            images, img_masks = policy._preprocess_images(b)
            if override:
                images = [override[i].to(im.device, im.dtype) if i in override else im for i, im in enumerate(images)]
            states, state_masks = policy._prepare_memory_states(b)
            x = policy.model.sample_actions(images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK],
                                            states=states, state_masks=state_masks, noise=noise)
        return x[0, :, :7].float().cpu().numpy()

    envs: dict[int, tuple[Any, Any]] = {}

    def open_episode(e: dict) -> None:
        tic = time.time()
        task, init = e["task"], e["init"]
        if task not in envs:
            for t_old in list(envs):
                envs.pop(t_old)[0].close()
            envs[task] = (make_env(task, hw), make_env(task, hw))
        env, tw = envs[task]
        lang = suite.tasks[task].language
        obj = None
        seed = ep_seed(task, init)
        env._ensure_env()
        if "_t106_orig" not in env.__dict__:
            env._t106_orig = np.array(env._init_states, copy=True)
        env._init_states = np.array(env._t106_orig, copy=True)
        re_._MOVE.clear()
        re_._TWIN.clear()
        re_._TWIN.update(env=tw, cams=["cam1", "cam2"])
        rows = json.loads((OUT / "scenes.json").read_text())
        obj = rows[str(task)]["obj"]
        if e["base"] == "ood":
            re_._MOVE.update(obj=obj, dxy=list(e["dxy"]))
            sources = {"src": [[obj, -e["dxy"][0], -e["dxy"][1]]]}
            conds = {"": open_conds(lang)}
            if e["c"]:
                sources["c"] = [[obj, e["c"][0], e["c"][1]]]
            else:  # no control position keeps the gaps for this move (4 of 34): no C conditions
                conds[""] = {c: v for c, v in conds[""].items() if v[0] != "c"}
        else:
            sources = {f"src:{m['move']}": [[obj, m["dxy"][0], m["dxy"][1]]] for m in e["moves"]}
            conds = {m["move"]: open_conds(lang, reverse=True) for m in e["moves"]}
        v = Variant("C0", "orig", lang)
        policy.reset()
        pre.reset()
        post.reset()
        bind_relative_anchor(policy, pre)
        torch.manual_seed(seed)
        ep = re_.EpisodeStepper(env, v, init, seed, max_steps, None, False, "", re_.ContactProbe, None, None)
        re_.install_render_capture(env)
        if re_._MOVE:
            re_.move_init_state(env, init)
        obs = ep.reset()
        moved = re_.move_record(env, init) if re_._MOVE else None
        rng = (np.random.get_state(), torch.get_rng_state())
        np.random.seed(seed % 2**32)
        tw.init_state_id = init
        tw.reset(seed=seed)
        np.random.set_state(rng[0])
        torch.set_rng_state(rng[1])
        arrays: dict[str, list] = {}
        frames = []
        n_call = 0
        while not ep.done:
            batch = preprocess_observation(re_._batchify(obs))
            batch["task"] = [lang]
            batch = env_pre(batch)
            b2 = pre(batch)
            if len(policy._action_queue) == 0:
                if any(obj in c.split("|") for c in ep.contacts) or any(ep.grasped) or n_call > max(OPEN_CALLS):
                    break
                if n_call in OPEN_CALLS:
                    g = torch.Generator().manual_seed(10**6 * (100 * task + init) + n_call)
                    noise = torch.randn(1, ch, mad, generator=g)
                    g2 = torch.Generator().manual_seed(10**12 + 10**6 * (100 * task + init) + n_call)
                    noise2 = torch.randn(1, ch, mad, generator=g2)
                    rec: dict[str, Any] = dict(call=n_call, step=ep.t, check={},
                                               eef=[round(float(x), 5) for x in obs["robot_state"]["eef"]["pos"]])
                    got: dict[str, np.ndarray] = {"T": chunk(b2, noise), "T2": chunk(b2, noise2)}
                    with torch.no_grad():
                        ref = policy.predict_action_chunk(b2, noise=noise)[0, :, :7].float().cpu().numpy()
                    rec["check"]["direct_vs_predict"] = float(np.abs(ref - got["T"]).max())
                    imgs = {}
                    for sname, mv in sources.items():
                        re_._TWIN["move"] = mv
                        imgs[sname] = re_.twin_images(env, policy, pre, env_pre, lang, obs)
                    re_._TWIN["move"] = []
                    for sname, im in imgs.items():
                        tag = sname.split(":", 1)[1] + ":" if ":" in sname else ("" if sname == "src" else "c_")
                        got[f"{tag}S"] = chunk(b2, noise, {0: im[0], 1: im[1]})
                        got[f"{tag}S3"] = chunk(b2, noise, {0: im[0]})
                        got[f"{tag}Sw"] = chunk(b2, noise, {1: im[1]})
                    for mkey, cd in conds.items():
                        pre_tag = f"{mkey}:" if mkey else ""
                        for c, (src, spec) in cd.items():
                            sname = f"src:{mkey}" if mkey else src
                            ph.attach_patch(policy, spec)
                            ph.CALL_STATE.update(step=ep.t, init=init, grasped=False, ever_grasped=False,
                                                 src_images=imgs[sname], src_images_step=ep.t)
                            with torch.no_grad():
                                ac = policy.predict_action_chunk(b2, noise=noise)[0, :, :7].float().cpu().numpy()
                            ph.detach_patch(policy)
                            got[f"{pre_tag}{c}"] = ac
                    ph.CALL_STATE.pop("src_images", None)
                    for mkey in conds:
                        pt = f"{mkey}:" if mkey else ""
                        rec["check"][f"{pt}all_vs_S"] = float(np.abs(got[f"{pt}all"] - got[f"{pt}S"]).max())
                        rec["check"][f"{pt}t_all_vs_S3"] = float(np.abs(got[f"{pt}t_all"] - got[f"{pt}S3"]).max())
                    if "c_all" in got:
                        rec["check"]["c_all_vs_cS"] = float(np.abs(got["c_all"] - got["c_S"]).max())
                    for k, x in got.items():
                        arrays.setdefault(k, []).append(x)
                    frames.append(rec)
                n_call += 1
            with torch.no_grad():
                action = policy.select_action(b2)
            act = env_post({ACTION: post(action)})[ACTION].to("cpu").numpy()[0]
            ep.step(act)
            obs = ep.obs
        name = f"{e['base']}_t{task}_{e['move']}_i{init}"
        meta_ep = dict(e, obj=obj, lang=lang, seed=seed, moved=moved, n_frames=len(frames), frames=frames,
                       conds={k: {c: s for c, (_, s) in cd.items()} for k, cd in conds.items()},
                       sources=sources, n_calls=n_call, steps=ep.t)
        if frames:
            np.savez_compressed(out / "ep" / f"{name}.tmp.npz",
                                **{k: np.stack(v).astype(np.float32) for k, v in arrays.items()})
            (out / "ep" / f"{name}.tmp.npz").rename(out / "ep" / f"{name}.npz")
        else:
            np.savez_compressed(out / "ep" / f"{name}.npz", empty=np.zeros(0))
        with (out / f"episodes_w{a.worker}.jsonl").open("a") as f:
            f.write(json.dumps(meta_ep) + "\n")
        ck = [max(v for k, v in fr["check"].items() if k != "direct_vs_predict") for fr in frames]
        print(f"[ok] {name} frames {len(frames)} calls {n_call} max|check| {max(ck) if ck else None} "
              f"direct {max((fr['check']['direct_vs_predict'] for fr in frames), default=None)} "
              f"{time.time() - tic:.0f}s", flush=True)

    n_fail = 0
    for e in todo:
        try:
            open_episode(e)
        except Exception as ex:  # keep going; the episode stays undone (no npz) and is retried on the next run
            import traceback

            n_fail += 1
            traceback.print_exc()
            print(f"[FAIL] {e['base']}_t{e['task']}_{e['move']}_i{e['init']}: {type(ex).__name__}: {ex}", flush=True)
    print(f"open-loop worker {a.worker} finished: {len(todo) - n_fail} ok, {n_fail} failed", flush=True)


# ------------------------------------------------------------------ open-loop statistics

BOOT = 10000
BOOT_SEED = 106


def proj(ac: np.ndarray, aT: np.ndarray, aS: np.ndarray) -> np.ndarray:
    """Per frame ⟨a_c − a_T, a_S − a_T⟩ / ‖a_S − a_T‖² over the whole normalised chunk (CHUNK × 7)."""
    d = (aS - aT).reshape(len(aT), -1)
    return ((ac - aT).reshape(len(aT), -1) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12)


def cluster_boot(vals: dict[Any, list[float]], rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean over clusters of the cluster means, with a 95 % percentile bootstrap over clusters."""
    keys = [k for k, v in vals.items() if len(v)]
    m = np.array([np.mean(vals[k]) for k in keys])
    if not len(m):
        return float("nan"), float("nan"), float("nan")
    bs = m[rng.integers(0, len(m), size=(BOOT, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def open_stats(a: argparse.Namespace) -> None:
    """Per condition: per-episode median of the frame projections (frames with ‖a_S − a_T‖ > the noise floor
    ‖a_T(noise′) − a_T‖, "big"; and all frames) → mean over (task, move) clusters, 10,000-draw cluster bootstrap;
    plus the d²-weighted mean Σ proj·d² / Σ d² over all frames. OOD rollouts (source ID) and ID rollouts
    (source OOD, per move) separately; C conditions on their own axis (a_C − a_T) and on the ID axis."""
    out = OUT / "open"
    eps = [json.loads(x) for f in sorted(out.glob("episodes_w*.jsonl")) for x in f.read_text().splitlines()]
    res: dict[str, Any] = {"n_episodes": len(eps)}
    for base in ("ood", "id"):
        per: dict[str, dict[str, dict[Any, list[float]]]] = {}
        wsum: dict[str, list[float]] = {}
        nfr = nbig = 0
        checks: list[float] = []
        for e in eps:
            if e["base"] != base or not e["n_frames"]:
                continue
            z = np.load(out / "ep" / f"{e['base']}_t{e['task']}_{e['move']}_i{e['init']}.npz")
            T, T2 = z["T"], z["T2"]
            floor = np.linalg.norm((T2 - T).reshape(len(T), -1), axis=1)
            checks += [v for fr in e["frames"] for v in fr["check"].values()]
            moves = [m["move"] for m in e["moves"]] if base == "id" else [""]
            for mk in moves:
                pt = f"{mk}:" if mk else ""
                S = z[f"{pt}S"]
                d = np.linalg.norm((S - T).reshape(len(T), -1), axis=1)
                big = d > floor
                nfr += len(T)
                nbig += int(big.sum())
                cl = (e["task"], e["move"] if base == "ood" else mk)
                names = [k[len(pt):] for k in z.files if k.startswith(pt) and k[len(pt):] not in ("S",)]
                if not pt:
                    names = [k for k in z.files if ":" not in k and k not in ("T", "T2", "S")]
                for c in names:
                    key = f"{pt}{c}"
                    axes = {"": S}
                    if c.startswith("c_"):
                        axes = {"own": z["c_S"], "id_axis": S}
                    for ax, ref in axes.items():
                        name = c if not ax else f"{c}@{ax}"
                        pr = proj(z[key], T, ref)
                        dd = d if ax in ("", "id_axis") else np.linalg.norm((ref - T).reshape(len(T), -1), axis=1)
                        bb = dd > floor
                        slot = per.setdefault(name, {"all": {}, "big": {}})
                        slot["all"].setdefault(cl, []).append(float(np.median(pr)))
                        if bb.any():
                            slot["big"].setdefault(cl, []).append(float(np.median(pr[bb])))
                        ws = wsum.setdefault(name, [0.0, 0.0])
                        ws[0] += float((pr * dd**2).sum())
                        ws[1] += float((dd**2).sum())
        rng = np.random.default_rng(BOOT_SEED)
        tab = {}
        for c in sorted(per):
            tab[c] = {k: [round(x, 4) for x in cluster_boot(v, rng)] for k, v in per[c].items()}
            tab[c]["wtd"] = round(wsum[c][0] / max(wsum[c][1], 1e-12), 4)
            tab[c]["clusters"] = len(per[c]["all"])
        res[base] = dict(frames=nfr, frames_big=nbig, max_check=max(checks) if checks else None, conds=tab)
        print(f"== {base} rollouts: frames {nfr} (d > floor {nbig}), max|check| {res[base]['max_check']}")
        for c, r in tab.items():
            print(f"  {c:18s} big {r.get('big')}  all {r['all']}  wtd {r['wtd']}  clusters {r['clusters']}")
    (out / "stats.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------ closed-loop

CL_INITS = tuple(range(10, 15))
CL_MAG = 0.21  # the LIBERO-PRO x/y0.3 size: 2 directions per task
CL_EPISODES = len(CL_INITS)
CL_ROOT = OUT / "closed"
MIN_FREE_MIB = 13000
LAUNCH_HOLD = 90
MAX_TRIES = 3


def cl_conds(instr: str) -> dict[str, tuple[str, str | None, dict | None]]:
    """{condition: (rollout scene "ood" | "id", twin source "id" | "c" | "ood" | None, patch spec or None)}; every
    patch only before the first grasp (the twin draws only then)."""
    sm = {instr: instr}
    when = {"ever_grasped": False}

    def full(region: str) -> dict:
        return {"source_map": sm, "src_images": ["cam1", "cam2"], "when": when, "kv": kv(region)}

    def third(region: str) -> dict:
        return {"source_map": sm, "src_images": ["cam1"], "when": when, "kv": kv(region)}

    return {
        "base": ("ood", None, None),
        "id_all": ("ood", "id", full("all")),  # the policy sees the ID scene before the first grasp (reference)
        "img": ("ood", "id", full("img")),
        "cam1": ("ood", "id", full("cam1")),
        "cam2": ("ood", "id", full("cam2")),
        "text": ("ood", "id", full("text")),
        "t_cam1": ("ood", "id", third("cam1")),  # agentview K/V from the ID agentview alone
        "t_all": ("ood", "id", third("all")),  # the ID agentview image alone, every K/V (input level; open-loop 0.41)
        "c_cam1": ("ood", "c", full("cam1")),  # control: agentview K/V with the object at C
        "rev_base": ("id", None, None),  # the clean scene (one per task: the move only names the axis)
        "rev_all": ("id", "ood", full("all")),
        "rev_cam1": ("id", "ood", full("cam1")),
    }


def cl_jobs(conds: str = "") -> list[dict]:
    rows = json.loads((OUT / "scenes.json").read_text())
    lib = re_mod().libero()
    suite = lib.get_suite(SUITE)
    jobs = []
    for task in range(10):
        obj = rows[str(task)]["obj"]
        lang = suite.tasks[task].language
        for m in [m for m in valid_moves(task) if abs(m["mag"] - CL_MAG) < 1e-9]:
            for c, (scene, src, spec) in cl_conds(lang).items():
                if conds and c not in conds.split(","):
                    continue
                if c == "rev_base" and jobs and any(j["cond"] == c and j["task"] == task for j in jobs):
                    continue  # the clean scene does not depend on the move
                dx, dy = m["dxy"]
                env: dict[str, str] = {}
                if scene == "ood":
                    env["SC_MOVE"] = json.dumps({"obj": obj, "dxy": [dx, dy]})
                if src is not None:
                    mv = {"id": [obj, -dx, -dy], "ood": [obj, dx, dy],
                          "c": [obj, *m["c"]["c_delta"]] if m.get("c") else None}[src]
                    if mv is None:
                        continue
                    env["SC_TWIN"] = json.dumps({"move": [mv], "cams": ["cam1", "cam2"]})
                if spec is not None:
                    env["SC_PATCH"] = json.dumps(spec)
                mname = "clean" if c == "rev_base" else m["move"]
                jobs.append(dict(cond=c, task=task, move=mname, axis_move=m["move"], dxy=m["dxy"], obj=obj,
                                 env=env, jd=CL_ROOT / c / f"t{task}_{mname}"))
    return jobs


def cl_done(jd: Path) -> bool:
    ep = jd / "episodes.jsonl"
    return ep.exists() and len(ep.read_text().splitlines()) >= CL_EPISODES


def gpu_free_mib(gpu: int) -> int:
    import subprocess

    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
    return int(out.stdout.strip())


def closed_run(a: argparse.Namespace) -> None:
    """run_eval jobs (one per condition × task × move, CL_EPISODES episodes each) on --slots, phase43's runner rules:
    a launch waits for MIN_FREE_MIB free on its GPU; a failed job is retried up to MAX_TRIES runs."""
    import queue
    import subprocess
    import threading

    jobs = [j for j in cl_jobs(a.conds) if not cl_done(j["jd"])]
    slots = [int(g) for part in a.slots.split(",") for g in [part.split(":")[0]] * int(part.split(":")[1])]
    print(f"{len(jobs)} closed-loop jobs on slots {slots} ({time.strftime('%m-%d %H:%M')})", flush=True)
    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)
    base = dict(os.environ, HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl",
                PYTHONPATH=str(SHORTCUT.parents[1] / "src"))
    for k in ("SC_MOVE", "SC_TWIN", "SC_PATCH", "T106_RE_DIR"):
        base.pop(k, None)
    launch = {g: threading.Lock() for g in set(slots)}

    def worker(gpu: int) -> None:
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            jd = job["jd"]
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "job.json").write_text(json.dumps({k: (str(v) if k == "jd" else v) for k, v in job.items()},
                                                    indent=1))
            env = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), **job["env"])
            if "SC_PATCH" in job["env"]:
                env["SC_PATCH_LOG"] = str(jd / "patch_log.json")
            cmd = [sys.executable, str(SHORTCUT / "run_eval.py"), "--policy", "pi05", "--suite", SUITE,
                   "--condition", "C0", "--instr-set", str(SHORTCUT / "instructions" / f"{SUITE}.json"),
                   "--tasks", str(job["task"]), "--episodes", str(CL_EPISODES),
                   "--init-start", str(CL_INITS[0]), "--video", a.video, "--out", str(jd),
                   "--checkpoint", CKPT, "--n-action-steps", str(N_ACT)]
            t0 = time.time()
            with open(jd / "run.log", "a") as f:
                with launch[gpu]:
                    while (free := gpu_free_mib(gpu)) < MIN_FREE_MIB:
                        print(f"[wait-mem] gpu{gpu} free {free} MiB ({job['cond']} t{job['task']})", flush=True)
                        time.sleep(60)
                    proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
                    try:
                        proc.wait(timeout=LAUNCH_HOLD)
                    except subprocess.TimeoutExpired:
                        pass
                rc = proc.wait()
            ok = rc == 0 and cl_done(jd)
            tries = job.get("tries", 0) + 1
            tag = f"{job['cond']} t{job['task']}_{job['move']} gpu{gpu} {time.time() - t0:.0f}s"
            if not ok and tries < MAX_TRIES:
                print(f"[retry {tries}] {tag} rc={rc}", flush=True)
                time.sleep(120)
                q.put(dict(job, tries=tries))
                continue
            print(f"[{'ok' if ok else 'FAIL'}] {tag} {time.strftime('%m-%d %H:%M:%S')} left~{q.qsize()}", flush=True)

    ts = [threading.Thread(target=worker, args=(g,)) for g in slots]
    for t in ts:
        t.start()
        time.sleep(5)
    for t in ts:
        t.join()


def first_close(action: np.ndarray) -> int | None:
    """The masking session's rule: first t (1-based) with gripper command a[6] > 0 ≥ the previous one (−1 before)."""
    prev = -1.0
    for t, g in enumerate(action[:, 6], start=1):
        if g > 0 >= prev:
            return t
        prev = float(g)
    return None


def closed_summary(a: argparse.Namespace) -> None:
    """Per episode: pull = the EE xy at the first close projected on the axis (OOD position → ID position) / its
    length (0 = at the object, 1 = at the training position; ID rollouts: ID → OOD), success, first grasp, and
    train_approach (first close nearer the training xy than the object by > 3 cm, the masking session's margin)."""
    import pandas as pd

    rows = []
    scn = json.loads((OUT / "scenes.json").read_text())
    for j in cl_jobs():
        ep = j["jd"] / "episodes.jsonl"
        if not ep.exists():
            continue
        for line in ep.read_text().splitlines():
            r = json.loads(line)
            st = np.load(j["jd"] / r["steps_file"])
            act, eef = st["action"], st["eef_pos"]
            mv = r.get("move")
            if mv:
                cur = np.array(mv["objects_after_settle"][j["obj"]][:2])
                other = np.array(mv["xy_clean"])  # the training position
            else:  # ID rollout: the object at its training position; the axis points to where OOD would put it
                xy0 = np.array(json.loads((OUT / "scenes.json").read_text())[str(j["task"])]["xy_clean"])
                cur, other = xy0, xy0 + np.array(j["dxy"])
            mrec = next(m for m in scn[str(j["task"])]["moves"] if m["move"] == j["axis_move"])
            c_xy = cur + np.array(mrec["c"]["c_delta"]) if (mv and mrec.get("c")) else None  # C = OOD + rot90(ID − OOD)
            tc = first_close(act)
            pull = d_cur = d_oth = pull_c = None
            if tc is not None:
                e = eef[tc - 1, :2]
                ax = other - cur
                pull = float(np.dot(e - cur, ax) / np.dot(ax, ax))
                d_cur, d_oth = float(np.linalg.norm(e - cur)), float(np.linalg.norm(e - other))
                if c_xy is not None:  # the same projection on the control axis (current position → C)
                    axc = c_xy - cur
                    pull_c = float(np.dot(e - cur, axc) / np.dot(axc, axc))
            g = r.get("first_grasp_object")
            rows.append(dict(cond=j["cond"], task=j["task"], move=j["axis_move"], init=r["init_idx"],
                             success=bool(r.get("success")), first_grasp=g, grasp_target=g == j["obj"],
                             t_close=tc, pull=pull, pull_c=pull_c, d_cur=d_cur, d_other=d_oth,
                             other_approach=(d_oth + 0.03 < d_cur) if tc is not None else None))
    if not rows:
        print("no closed-loop episodes yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(CL_ROOT / "episodes.csv", index=False)
    t = df.groupby("cond").agg(n=("pull", "size"), success=("success", "mean"), grasp_target=("grasp_target", "mean"),
                               pull_med=("pull", "median"), pull_mean=("pull", "mean"),
                               other_approach=("other_approach", "mean"), pull_c_mean=("pull_c", "mean"))
    print(t.round(3).to_string())
    # paired with base on the same (task, move, init); bootstrap clusters (task, move) then inits (10,000, seed 106)
    base = df[df.cond == "base"].set_index(["task", "move", "init"])
    rng = np.random.default_rng(106)
    out = {}
    print("\ncond vs base: mean diff [95 % CI] (paired; clusters = task × move) · McNemar for binaries")
    for c in [x for x in ["id_all", "img", "cam1", "cam2", "text", "t_cam1", "t_all", "c_cam1"] if x in set(df.cond)]:
        d = df[df.cond == c].set_index(["task", "move", "init"])
        keys = sorted(set(d.index) & set(base.index))
        res = {"n": len(keys)}
        for m in ("pull", "pull_c", "other_approach", "grasp_target", "success"):
            x = d.loc[keys, m].astype(float)
            y = base.loc[keys, m].astype(float)
            ok = ~(x.isna() | y.isna())
            dd = (x - y)[ok]
            if not len(dd):
                continue
            cl: dict = {}
            for k, v in dd.items():
                cl.setdefault(k[:2], []).append(v)
            groups = [np.array(v) for v in cl.values()]
            bs = []
            for _ in range(10000):
                pick = rng.integers(0, len(groups), len(groups))
                tot = cnt = 0
                for g in pick:
                    s_ = groups[g][rng.integers(0, len(groups[g]), len(groups[g]))]
                    tot += s_.sum()
                    cnt += len(s_)
                bs.append(tot / cnt)
            r = {"base": float(y[ok].mean()), "cond": float(x[ok].mean()), "diff": float(dd.mean()),
                 "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(ok.sum())}
            if m in ("other_approach", "grasp_target", "success"):
                from math import comb
                b_ = int(((x[ok] == 1) & (y[ok] == 0)).sum())
                c_ = int(((x[ok] == 0) & (y[ok] == 1)).sum())
                r["mcnemar_p"] = 1.0 if b_ + c_ == 0 else min(1.0, 2 * sum(comb(b_ + c_, i) for i in range(min(b_, c_) + 1)) / 2 ** (b_ + c_))
                r["discordant"] = [b_, c_]
            res[m] = r
        out[c] = res
        print(c, " · ".join(f"{m} {v['cond']:.3f} vs {v['base']:.3f} ({v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
                            + (f", p {v['mcnemar_p']:.3g}" if "mcnemar_p" in v else "") + ")"
                            for m, v in res.items() if m != "n"))
    (CL_ROOT / "closed_stats.json").write_text(json.dumps(out, indent=1))


def e_sim(env: Any) -> Any:
    return re_mod().inner(env).sim


def key_of(obs: dict, raw_key: str) -> str:
    """The formatted observation's pixels key for a robosuite camera key."""
    px = obs["pixels"]
    if raw_key in px:
        return raw_key
    m = {"agentview_image": "image", "robot0_eye_in_hand_image": "image2"}
    return m[raw_key]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["select", "open", "open-stats", "closed-run", "closed-summary", "closed-list"])
    ap.add_argument("--tasks", default="")
    ap.add_argument("--inits", default="")
    ap.add_argument("--gpu", type=int, default=1, help="open: the GPU (CUDA_VISIBLE_DEVICES) for the memory check")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="open: at most this many episodes (tests)")
    ap.add_argument("--slots", default="1:1", help="closed-run: gpu:count,...")
    ap.add_argument("--conds", default="", help="closed-run: only these conditions")
    ap.add_argument("--video", default="first:1", help="closed-run: run_eval --video")
    a = ap.parse_args()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    def closed_list(a: argparse.Namespace) -> None:
        js = cl_jobs(a.conds)
        print(f"{len(js)} jobs ({sum(cl_done(j['jd']) for j in js)} done), {len(js) * CL_EPISODES} episodes")
        from collections import Counter

        print(dict(Counter(j["cond"] for j in js)))

    {"select": select, "open": open_run, "open-stats": open_stats, "closed-run": closed_run,
     "closed-summary": closed_summary, "closed-list": closed_list}[a.cmd](a)


if __name__ == "__main__":
    main()
