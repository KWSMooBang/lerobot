"""T105 visual route, open-loop (PROTOCOL §4 E3 "화면 정보 third → 손목"): CALVIN color pairs.

The robot runs A's instruction closed-loop from the pair's CALVIN scene with the paper trials' noises (trials 10–19,
the base_A runs of phase43_paper). At calls 0, 3, 6, 9 — while the robot has touched neither block of the pair —
the static (third-person) image is rendered once more with the two blocks' xy positions exchanged (heights and
orientations kept): the real env's state is saved (pybullet saveState), the blocks moved, the static camera
rendered and the state restored (checked: re-render after restore = the observation, and the trajectory with swaps
= without, bit for bit). The gripper (wrist) image is always the real one.

At each such call, with the call's own noise, on the normalised CHUNK × 7 action chunk:
  a_T   = policy(real static, real wrist, A)
  a_S   = policy(swapped static, real wrist, A)                  (the whole effect of the swap)
  a_c   = policy(real images, A) with condition c's prefix K/V from a source pass whose static image is the swapped
          one (patch_hooks src_images; vis_all must equal a_S)
  proj_c = ⟨a_c − a_T, a_S − a_T⟩ / ‖a_S − a_T‖²   (T100's score; 0 = real, 1 = swapped)
Also ‖a_S − a_T‖ and the noise floor ‖a_T(noise') − a_T‖ (another noise, same frame).

  python phase43_vis_open.py calvin --gpu 5 [--trials 10-19] [--pairs <id,...>]
  python phase43_vis_open.py calvin-summary

VLABench (the paper pairs, vlb_paper_pairs): the same design, run in the VLABench venv. The robot runs A's
instruction closed-loop with the paper trials' chunk noises (vlabench_single.run_episode's seeds, trials 10–19); at
calls 0, 3, 6, 9 — while the robot has touched neither object of the pair — the front (cam1) and side (cam2)
images are rendered once more with the two objects' xy exchanged (each keeps its height and orientation; a
chemistry tube's name tag moves with its tube). As for LIBERO's twin, the exchange is a rigid xy shift of each
object's body subtree in the render-time kinematics (xpos, geom_xpos, site_xpos, cam_xpos, light_xpos), the arrays
restored right after the two renders: simulation and wrist image untouched (checked at every swap: the integration
state mj_getState(mjSTATE_INTEGRATION) is bit-identical before and after, and so are the kinematics arrays). The
NVIDIA EGL renderer is not bit-deterministic in some VLABench scenes (chemistry tubes: re-rendering one state moves
~100 values by ±1, every camera), so the re-render after the restore is checked to ±1 and the action change that
re-rendering alone causes (a_R from the re-rendered front / side images) is recorded per frame as a floor. A
segmentation render checks each swap: the pixel centroid of object X in the swapped image vs that of Y in the real
one. One rollout per (scene, A, trial) serves every pair (A, B) of the scene. Conditions: VIS_CONDS in VLABench
regions (vlb_remap: third = cam1 + cam2, wrist = cam3) + vis_front / vis_side.

  python phase43_vis_open.py vlabench [--trials 10-19] [--pairs <id,...>] [--root DIR]
  python phase43_vis_open.py vlabench-summary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parents[1]
for p in (str(HERE), str(HERE.parent), str(SHORTCUT), str(SHORTCUT / "calvin")):
    if p not in sys.path:
        sys.path.insert(0, p)

from phase43_paper import ALL_L, OUT, PHASE27, VIS_CONDS  # noqa: E402

CALLS = (0, 3, 6, 9)
ROOT = OUT / "vis_open"


def cond_spec(c: str, a: str) -> dict:
    spec = {"source_map": {a: a}, "src_images": ["cam1"], "kv": VIS_CONDS[c]}
    if c == "vis_wrist_frzWA":
        spec["edges"] = [{"q": "cam2", "k": "cam1", "layers": ALL_L}]
    return spec


def calvin_color_pairs() -> list[dict]:
    import pandas as pd

    df = pd.read_csv(PHASE27 / "pairs.csv")
    df = df[df.family == "color"]
    return [dict(id=r["id"], cond=r["cond"], a=r["a"], b=r["b"], instr_a=r["a_text"], instr_b=r["b_text"],
                 obj_a=f"block_{r['a'].split('_')[1]}", obj_b=f"block_{r['b'].split('_')[1]}")
            for r in df.to_dict("records")]


def calvin(a: argparse.Namespace) -> None:
    import os

    import torch

    import calvin_common as cc
    import patch_hooks as ph
    from calvin_policy import ACTION_DIM, CHUNK, CalvinPi05
    from calvin_single import COND_SEED, CONDS

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    t0, t1 = (int(x) for x in a.trials.split("-"))
    pairs = calvin_color_pairs()
    if a.pairs:
        pairs = [p for p in pairs if p["id"] in a.pairs.split(",")]
    out = Path(a.root) / "calvin"
    out.mkdir(parents=True, exist_ok=True)
    rows_f = out / "frames.jsonl"
    have = set()
    if rows_f.exists():
        have = {(r["pair"], r["trial"]) for r in map(json.loads, rows_f.read_text().splitlines())}
    (out / "run.json").write_text(json.dumps(dict(calls=CALLS, trials=a.trials, conds=list(VIS_CONDS),
                                                  n_pairs=len(pairs), started=time.strftime("%Y-%m-%d %H:%M")),
                                             indent=1))
    pol = CalvinPi05("sft", a.device)
    env = cc.make_env("D")
    p, cid = env.p, env.cid
    static_cam = next(c for c in env.cameras if c.name == "static")
    uids = {o.name: o.uid for o in env.scene.movable_objects}
    robot = env.robot.robot_uid

    def raw(static: np.ndarray, wrist: np.ndarray, text: str, noise: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            x = pol.policy.predict_action_chunk(pol.batch(static, wrist, text), noise=noise)
        return x[0, :, :ACTION_DIM].float().cpu().numpy().astype(np.float64)

    def swapped_static(x: str, y: str) -> np.ndarray:
        sid = p.saveState(physicsClientId=cid)
        px, ox = p.getBasePositionAndOrientation(uids[x], physicsClientId=cid)
        py, oy = p.getBasePositionAndOrientation(uids[y], physicsClientId=cid)
        p.resetBasePositionAndOrientation(uids[x], (py[0], py[1], px[2]), ox, physicsClientId=cid)
        p.resetBasePositionAndOrientation(uids[y], (px[0], px[1], py[2]), oy, physicsClientId=cid)
        img = static_cam.render()[0].astype(np.uint8)
        p.restoreState(stateId=sid, physicsClientId=cid)
        p.removeState(sid, physicsClientId=cid)
        return img

    def touched(x: str, y: str) -> bool:
        return any(p.getContactPoints(bodyA=robot, bodyB=uids[o], physicsClientId=cid) for o in (x, y))

    for pr in pairs:
        A = pr["instr_a"]
        for trial in range(t0, t1 + 1):
            if (pr["id"], trial) in have:
                continue
            tic = time.time()
            ro, so = cc.initial_state(CONDS[pr["cond"]])
            obs = env.reset(robot_obs=ro, scene_obs=so)
            plan: list = []
            n_chunk, contact, recs = 0, False, []
            for step in range(5 * (max(CALLS) + 1)):
                static, wrist = cc.obs_images(obs)
                contact = contact or touched(pr["obj_a"], pr["obj_b"])
                if not plan:
                    g = torch.Generator().manual_seed(COND_SEED[pr["cond"]] * 10**6 + trial * 10**3 + n_chunk)
                    noise = torch.randn(1, CHUNK, 32, generator=g)
                    if n_chunk in CALLS and not contact:
                        sw = swapped_static(pr["obj_a"], pr["obj_b"])
                        back = static_cam.render()[0].astype(np.uint8)
                        assert np.array_equal(back, static), "state restore changed the static image"
                        aT = raw(static, wrist, A, noise)
                        aS = raw(sw, wrist, A, noise)
                        g2 = torch.Generator().manual_seed(10**9 + COND_SEED[pr["cond"]] * 10**6 + trial * 10**3
                                                           + n_chunk)
                        aT2 = raw(static, wrist, A, torch.randn(1, CHUNK, 32, generator=g2))
                        imgs, _ = pol.policy._preprocess_images(pol.batch(sw, wrist, A))
                        d = aS - aT
                        dn2 = float((d * d).sum())
                        rec = dict(pair=pr["id"], cond=pr["cond"], trial=trial, call=n_chunk, step=step,
                                   dist=dn2**0.5, noise_floor=float(np.linalg.norm(aT2 - aT)),
                                   pix=int((sw != static).any(-1).sum()), proj={}, check={})
                        for c in VIS_CONDS:
                            ph.attach_patch(pol.policy, cond_spec(c, A))
                            ph.CALL_STATE.update(step=step, init=trial, grasped=False, src_images={0: imgs[0]},
                                                 src_images_step=step)
                            ac = raw(static, wrist, A, noise)
                            st = ph._ACTIVE[id(pol.policy)]["stats"]
                            ph.detach_patch(pol.policy)
                            rec["proj"][c] = float(((ac - aT) * d).sum()) / max(dn2, 1e-12)
                            rec["check"][c] = {"src_images": dict(st.get("src_images", {}))}
                            if c == "vis_all":
                                rec["check"]["vis_all_vs_aS"] = float(np.abs(ac - aS).max())
                        ph.CALL_STATE.pop("src_images", None)
                        recs.append(rec)
                    plan = list(pol.act(static, wrist, A, noise=noise)[0])
                    n_chunk += 1
                    if n_chunk > max(CALLS):
                        break
                obs, _, _, _ = env.step(plan.pop(0))
            with rows_f.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                if not recs:  # every call after contact: keep the (pair, trial) as done
                    f.write(json.dumps(dict(pair=pr["id"], cond=pr["cond"], trial=trial, call=None)) + "\n")
            print(f"[ok] {pr['id']} t{trial} frames {len(recs)} "
                  f"vis_all {[round(r['proj']['vis_all'], 4) for r in recs]} "
                  f"wrist {[round(r['proj']['vis_wrist'], 3) for r in recs]} {time.time() - tic:.0f}s", flush=True)


def vlb_cond_specs(a_text: str) -> dict[str, dict]:
    from phase43_paper import vlb_remap

    out = {c: dict(vlb_remap(cond_spec(c, a_text)), src_images=["cam1", "cam2"]) for c in VIS_CONDS}
    for c, r in (("vis_front", "cam1"), ("vis_side", "cam2")):
        out[c] = {"source_map": {a_text: a_text}, "src_images": ["cam1", "cam2"], "kv": [{"layers": ALL_L, "region": r}]}
    return out


KIN = (("xpos", None), ("geom_xpos", "geom_bodyid"), ("site_xpos", "site_bodyid"), ("cam_xpos", "cam_bodyid"),
       ("light_xpos", "light_bodyid"))


def vlabench(a: argparse.Namespace) -> None:
    import os

    import torch

    sys.path.insert(0, str(SHORTCUT / "vlabench"))
    import vlabench_common as vc  # EGL device pin: before mujoco / dm_control load libEGL

    assert os.environ.get("MUJOCO_EGL_DEVICE_ID") is not None, "EGL device not pinned (would render elsewhere)"
    import mujoco
    from dm_control.rl.control import PhysicsError
    from vlabench_policy import CHUNK, REPLAN, VLABenchPi05, model_state
    from vlabench_single import ep_seed
    from vlabench_swap import entity_of

    import patch_hooks as ph
    from phase43_paper import vlb_paper_pairs

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    t0, t1 = (int(x) for x in a.trials.split("-"))
    pairs = vlb_paper_pairs()
    if a.pairs:
        pairs = [p for p in pairs if p["id"] in a.pairs.split(",")]
    groups: dict[tuple, list[dict]] = {}
    for p in pairs:
        groups.setdefault((p["track"], p["task"], p["ep"], p["seed_offset"], p["a"]), []).append(p)
    out = Path(a.root) / "vlabench"
    out.mkdir(parents=True, exist_ok=True)
    rows_f = out / f"frames_w{a.worker}.jsonl"
    have = set()
    for f in out.glob("frames_w*.jsonl"):
        have |= {(r["group"], r["trial"]) for r in map(json.loads, f.read_text().splitlines())}
    conds = list(vlb_cond_specs("x"))
    (out / "run.json").write_text(json.dumps(dict(calls=CALLS, trials=a.trials, conds=conds, n_pairs=len(pairs),
                                                  n_groups=len(groups), started=time.strftime("%Y-%m-%d %H:%M")),
                                             indent=1))
    pol = VLABenchPi05("primitive", a.device)
    cfgs: dict[str, dict] = {}
    front_side = vc.CAMS[:2]

    def raw(imgs: tuple, text: str, noise: torch.Tensor) -> np.ndarray:
        return pol.raw(imgs, text, noise)[0].astype(np.float64)

    for k, ((track, task, ep, seed_off, xa), prs) in enumerate(groups.items()):
        if k % a.workers != a.worker:
            continue
        scene = "__".join(prs[0]["id"].split("__")[:2])  # = paper_pairs.csv scene, e.g. select_poker__e14
        gid = f"{scene}__{xa}"
        if track not in cfgs:
            cfgs[track] = vc.track_configs(track)
        cfg = cfgs[track][task][ep]
        comps = cfg["task"]["components"]
        A = prs[0]["instr_a"]
        specs = vlb_cond_specs(A)
        seed = ep_seed(task, ep) + seed_off
        for trial in range(t0, t1 + 1):
            if (gid, trial) in have:
                continue
            tic = time.time()
            try:
                env = vc.make_env(task, cfg)
            except PhysicsError as e:
                with rows_f.open("a") as f:
                    f.write(json.dumps(dict(group=gid, trial=trial, call=None, error=f"physics at reset: {e}"[:120]))
                            + "\n")
                continue
            recs, log = [], []
            try:
                phys = env.physics
                m, d = phys.model, phys.data
                rootid, gbody = np.asarray(m.body_rootid), np.asarray(m.geom_bodyid)

                def roots(names: list[str], phys=phys, env=env, rootid=rootid, gbody=gbody) -> set[int]:
                    ids = np.atleast_1d(phys.bind(sum((env.task.entities[n].mjcf_model.find_all("geom")
                                                       for n in names), [])).element_id)
                    return {int(r) for r in rootid[gbody[ids]]}

                robot = {int(r) for r in rootid[gbody[np.atleast_1d(
                    phys.bind(env.robot.mjcf_model.find_all("geom")).element_id)]]}
                objs = {n: roots(entity_of(task, comps, n)) for n in {xa, *(p["b"] for p in prs)}}
                assert not any(r in robot or r == 0 for rs in objs.values() for r in rs), "object root = robot / world"
                main_root = {n: int(rootid[gbody[np.atleast_1d(phys.bind(
                    env.task.entities[entity_of(task, comps, n)[0]].mjcf_model.find_all("geom")).element_id)][0]])
                    for n in objs}
                ever = {n: False for n in objs}

                def render(cams: tuple, seg: bool = False, env=env) -> list[np.ndarray]:
                    return [np.asarray(env.render(camera_id=c, height=vc.RES, width=vc.RES, segmentation=seg))
                            for c in cams]

                spec_int = mujoco.mjtState.mjSTATE_INTEGRATION

                def sim_state(m=m, d=d) -> np.ndarray:
                    buf = np.empty(mujoco.mj_stateSize(m.ptr, spec_int))
                    mujoco.mj_getState(m.ptr, d.ptr, buf, spec_int)
                    return buf

                def swapped(x: str, y: str, d=d, m=m, rootid=rootid) -> tuple[list, list]:
                    dl = np.asarray(d.xpos[main_root[y], :2] - d.xpos[main_root[x], :2])
                    saved = {k: np.array(getattr(d, k)) for k, _ in KIN}
                    s0 = sim_state()
                    for n, sh in ((x, dl), (y, -dl)):
                        bm = np.isin(rootid, list(objs[n]))
                        for k, ref in KIN:
                            arr = getattr(d, k)
                            idx = bm if ref is None else bm[np.asarray(getattr(m, ref))]
                            arr[idx, :2] += sh
                    rgb = [x_.astype(np.uint8) for x_ in render(front_side)]
                    sg = render(front_side, seg=True)
                    for k, _ in KIN:
                        getattr(d, k)[...] = saved[k]
                    assert np.array_equal(sim_state(), s0), "swap changed the simulation state"
                    assert all(np.array_equal(getattr(d, k), saved[k]) for k, _ in KIN), "kinematics not restored"
                    return rgb, sg

                def geoms_of(n: str, m=m, rootid=rootid, gbody=gbody) -> np.ndarray:
                    return np.flatnonzero(np.isin(rootid[gbody], list(objs[n])))

                def centroid(sg: np.ndarray, gids: np.ndarray) -> list[float] | None:
                    mask = (sg[..., 1] == 5) & np.isin(sg[..., 0], gids)  # mjOBJ_GEOM
                    if mask.sum() < 20:
                        return None
                    yy, xx = np.nonzero(mask)
                    return [float(xx.mean()), float(yy.mean()), int(mask.sum())]

                robot_frame = np.asarray(env.get_robot_frame_position(), dtype=np.float64)
                plan: list = []
                n_chunk = 0
                for i in range(REPLAN * (max(CALLS) + 1)):
                    imgs, ee = vc.observe(env)
                    n = d.ncon
                    if n:
                        c = d.contact
                        r1 = rootid[gbody[np.asarray(c.geom1[:n])]]
                        r2 = rootid[gbody[np.asarray(c.geom2[:n])]]
                        for o, rs in objs.items():
                            hit = (np.isin(r1, list(robot)) & np.isin(r2, list(rs))) | \
                                  (np.isin(r2, list(robot)) & np.isin(r1, list(rs)))
                            ever[o] = ever[o] or bool(hit.any())
                    if not plan:
                        g = torch.Generator().manual_seed(seed * 10**6 + trial * 10**3 + n_chunk)
                        noise = torch.randn(1, CHUNK, 32, generator=g)
                        if n_chunk in CALLS:
                            aT = None
                            for p in prs:
                                xb = p["b"]
                                if ever[xa] or ever[xb]:
                                    continue
                                if aT is None:
                                    aT = raw(imgs, A, noise)
                                    g2 = torch.Generator().manual_seed(10**15 + seed * 10**6 + trial * 10**3 + n_chunk)
                                    aT2 = raw(imgs, A, torch.randn(1, CHUNK, 32, generator=g2))
                                    seg_real = render(front_side, seg=True)
                                sw, sg = swapped(xa, xb)
                                back = [bk.astype(np.uint8) for bk in render(front_side)]
                                jit = [int(np.abs(bk.astype(int) - im).max()) for bk, im in zip(back, imgs[:2])]
                                assert max(jit) <= 1, f"re-render after restore differs by {jit} (> render jitter)"
                                sw_imgs = (sw[0], sw[1], imgs[2])
                                aS = raw(sw_imgs, A, noise)
                                aR = raw((back[0], back[1], imgs[2]), A, noise)
                                pimgs, _ = pol.policy._preprocess_images(pol.batch(sw_imgs, A))
                                if n_chunk == 0 and trial == t0:  # one preview per pair: real | swapped, front · side
                                    from PIL import Image

                                    (out / "preview").mkdir(exist_ok=True)
                                    Image.fromarray(np.concatenate([np.concatenate([imgs[0], sw[0]], 1),
                                                                    np.concatenate([imgs[1], sw[1]], 1)], 0)).resize(
                                        (640, 640)).save(out / "preview" / f"{p['id']}.jpg", quality=85)
                                dd = aS - aT
                                dn2 = float((dd * dd).sum())
                                cen = {}
                                for ci, cam in enumerate(("front", "side")):
                                    cr, cs = centroid(seg_real[ci], geoms_of(xb)), centroid(sg[ci], geoms_of(xa))
                                    cen[cam] = dict(real_b=cr, swap_a=cs, err=None if cr is None or cs is None else
                                                    float(np.hypot(cr[0] - cs[0], cr[1] - cs[1])))
                                rec = dict(pair=p["id"], group=gid, task=task, scene=scene,
                                           trial=trial, call=n_chunk, step=i, dist=dn2**0.5,
                                           noise_floor=float(np.linalg.norm(aT2 - aT)),
                                           rerender=dict(dist=float(np.linalg.norm(aR - aT)),
                                                         proj=float(((aR - aT) * dd).sum()) / max(dn2, 1e-12),
                                                         nval=[int((bk != im).sum()) for bk, im in zip(back, imgs[:2])]),
                                           pix=[int((s_ != r_).any(-1).sum()) for s_, r_ in zip(sw, imgs[:2])],
                                           centroid=cen, proj={}, check={})
                                for cnd, spec in specs.items():
                                    ph.attach_patch(pol.policy, spec)
                                    ph.CALL_STATE.update(step=i, init=trial, grasped=False,
                                                         src_images={0: pimgs[0], 1: pimgs[1]}, src_images_step=i)
                                    ac = raw(imgs, A, noise)
                                    st = ph._ACTIVE[id(pol.policy)]["stats"]
                                    ph.detach_patch(pol.policy)
                                    rec["proj"][cnd] = float(((ac - aT) * dd).sum()) / max(dn2, 1e-12)
                                    rec["check"][cnd] = {"src_images": dict(st.get("src_images", {}))}
                                    if cnd == "vis_all":
                                        rec["check"]["vis_all_vs_aS"] = float(np.abs(ac - aS).max())
                                ph.CALL_STATE.pop("src_images", None)
                                recs.append(rec)
                        act = pol.act(imgs, model_state(ee), A, noise=noise)[0]
                        plan = list(act[:REPLAN])
                        log.append(dict(step=i, chunk=act.tolist()))
                        n_chunk += 1
                        if n_chunk > max(CALLS):
                            break
                    log.append(dict(step=i, ee=ee.tolist()))
                    try:
                        vc.step(env, plan.pop(0), robot_frame)
                    except PhysicsError as e:
                        recs.append(dict(group=gid, trial=trial, call=None, error=f"physics: {e}"[:120]))
                        break
            finally:
                env.close()
            lp = out / "logs" / f"{gid}_t{trial}.json"
            lp.parent.mkdir(exist_ok=True)
            lp.write_text(json.dumps(log))
            with rows_f.open("a") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
                if not recs:
                    f.write(json.dumps(dict(group=gid, trial=trial, call=None)) + "\n")
            fr = [r for r in recs if r.get("call") is not None]
            print(f"[ok] {gid} t{trial} frames {len(fr)} "
                  f"vis_all {[round(r['proj']['vis_all'], 4) for r in fr[:4]]} "
                  f"wrist {[round(r['proj']['vis_wrist'], 3) for r in fr[:4]]} {time.time() - tic:.0f}s", flush=True)


def vlabench_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    root = Path(a.root) / "vlabench"
    rows = [r for f in sorted(root.glob("frames_w*.jsonl")) for r in map(json.loads, f.read_text().splitlines())
            if r.get("call") is not None]
    df = pd.DataFrame([dict(pair=r["pair"], group=r["group"], task=r["task"], scene=r["scene"], trial=r["trial"],
                            call=r["call"], dist=r["dist"], noise_floor=r["noise_floor"],
                            rerender_dist=r["rerender"]["dist"], rerender_proj=r["rerender"]["proj"],
                            cen_front=r["centroid"]["front"]["err"], cen_side=r["centroid"]["side"]["err"],
                            **{f"proj_{c}": v for c, v in r["proj"].items()},
                            vis_all_err=r["check"]["vis_all_vs_aS"]) for r in rows])
    df.to_csv(Path(a.root) / "vlabench_frames.csv", index=False)
    print(f"{len(df)} frames, {df.pair.nunique()} pairs, {df.scene.nunique()} scenes; "
          f"max|vis_all − a_S| {df.vis_all_err.max():.2e}")
    print(f"‖a_S − a_T‖ median {df.dist.median():.3f} vs noise floor median {df.noise_floor.median():.3f}")
    print(f"re-render floor: ‖a_R − a_T‖ median {df.rerender_dist.median():.4f}, |proj| median "
          f"{df.rerender_proj.abs().median():.4f}")
    print(f"swap centroid error px (median, max): front {df.cen_front.median():.1f} {df.cen_front.max():.1f} · "
          f"side {df.cen_side.median():.1f} {df.cen_side.max():.1f}")
    print(df[[c for c in df.columns if c.startswith("proj_")]].median().round(3).to_string())


def open_stats(a: argparse.Namespace) -> None:
    """Open-loop visual-route statistics of one benchmark (a.bench: calvin · vlabench) -> vis_open/<bench>_stats.json.
    Per condition c, on proj_c (0 = real, 1 = swapped):
      pmed   mean over clusters of the cluster's mean of per-pair medians over frames (cluster = pair for CALVIN,
             scene for VLABench: its two directions together, PROTOCOL §7), 95% percentile CI from 10,000 cluster
             bootstrap draws (seed 105);
      wtd    Σ proj·d² / Σ d² over frames (d = ‖a_S − a_T‖: frames weighted by how much the swap moves the chunk),
             same cluster bootstrap;
      pmed_big  pmed on the frames whose d exceeds that frame's noise floor ‖a_T(noise') − a_T‖.
    Swap check (VLABench): the centroid error per camera, split by the ratio of the visible pixel areas (X swapped vs
    Y real) within / outside [2/3, 3/2] (outside = one of them partly hidden, e.g. by the arm at call 9)."""
    import pandas as pd

    root = Path(a.root)
    files = sorted((root / a.bench).glob("frames*.jsonl"))
    rows = [r for f in files for r in map(json.loads, f.read_text().splitlines()) if r.get("call") is not None]
    clus = "scene" if a.bench == "vlabench" else "pair"
    conds = list(rows[0]["proj"])
    df = pd.DataFrame([dict(pair=r["pair"], scene=r.get("scene", r["pair"]), task=r.get("task", r.get("cond")),
                            d=r["dist"], nf=r["noise_floor"], **{f"p_{c}": r["proj"][c] for c in conds}) for r in rows])
    rng = np.random.default_rng(105)
    cl = sorted(df[clus].unique())
    draws = [rng.choice(len(cl), len(cl)) for _ in range(10000)]

    def pmed(sub: Any, c: str) -> tuple[float, list[float]]:
        per = sub.groupby(["pair", clus])[f"p_{c}"].median().groupby(clus).mean().reindex(cl)
        v = per.to_numpy()
        ok = ~np.isnan(v)
        bs = [np.nanmean(v[i]) for i in draws]
        return float(np.nanmean(v[ok])), [float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]

    def wtd(c: str) -> tuple[float, list[float]]:
        g = df.assign(num=df[f"p_{c}"] * df.d**2, den=df.d**2).groupby(clus)[["num", "den"]].sum().reindex(cl)
        num, den = g.num.to_numpy(), g.den.to_numpy()
        bs = [num[i].sum() / den[i].sum() for i in draws]
        return float(num.sum() / den.sum()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    big = df[df.d > df.nf]
    out: dict[str, Any] = dict(bench=a.bench, frames=len(df), pairs=int(df.pair.nunique()), clusters=len(cl),
                               cluster=clus, frames_big=len(big), d_median=float(df.d.median()),
                               noise_floor_median=float(df.nf.median()), conds={})
    for c in conds:
        m, ci = pmed(df, c)
        w, wci = wtd(c)
        mb, bci = pmed(big, c)
        out["conds"][c] = dict(pmed=m, pmed_ci=ci, wtd=w, wtd_ci=wci, pmed_big=mb, pmed_big_ci=bci)
    if a.bench == "vlabench":
        cen = {}
        for cam in ("front", "side"):
            ins, outs = [], []
            for r in rows:
                cr = r["centroid"][cam]
                if cr["err"] is None:
                    continue
                ratio = cr["swap_a"][2] / cr["real_b"][2]
                (ins if 2 / 3 <= ratio <= 1.5 else outs).append(cr["err"])
            cen[cam] = {k: dict(n=len(v), median=float(np.median(v)) if v else None,
                                p95=float(np.percentile(v, 95)) if v else None) for k, v in (("area_ok", ins),
                                                                                              ("area_off", outs))}
        out["centroid"] = cen
        out["by_task"] = {t: {c: float(g.groupby("pair")[f"p_{c}"].median().mean()) for c in conds}
                          for t, g in df.groupby("task")}
    (root / f"{a.bench}_stats.json").write_text(json.dumps(out, indent=1))
    print(f"{a.bench}: {len(df)} frames, {out['pairs']} pairs, {len(cl)} {clus}s; d median {out['d_median']:.3f}, "
          f"noise floor median {out['noise_floor_median']:.3f}, frames d > floor {len(big)}")
    for c, v in out["conds"].items():
        print(f"  {c:16s} pmed {v['pmed']:.3f} [{v['pmed_ci'][0]:.3f}, {v['pmed_ci'][1]:.3f}]  wtd {v['wtd']:.3f} "
              f"[{v['wtd_ci'][0]:.3f}, {v['wtd_ci'][1]:.3f}]  big {v['pmed_big']:.3f} "
              f"[{v['pmed_big_ci'][0]:.3f}, {v['pmed_big_ci'][1]:.3f}]")
    if "centroid" in out:
        print("  centroid", json.dumps(out["centroid"]))
        for t, v in out["by_task"].items():
            print(f"  {t:22s}", {c: round(x, 2) for c, x in v.items()})


def calvin_summary(a: argparse.Namespace) -> None:
    import pandas as pd

    rows = [r for r in map(json.loads, (ROOT / "calvin" / "frames.jsonl").read_text().splitlines())
            if r.get("call") is not None]
    df = pd.DataFrame([dict(pair=r["pair"], trial=r["trial"], call=r["call"], dist=r["dist"],
                            noise_floor=r["noise_floor"], **{f"proj_{c}": v for c, v in r["proj"].items()},
                            vis_all_err=r["check"]["vis_all_vs_aS"]) for r in rows])
    df.to_csv(ROOT / "calvin_frames.csv", index=False)
    print(f"{len(df)} frames, {df.pair.nunique()} pairs; max|vis_all − a_S| {df.vis_all_err.max():.2e}")
    print(f"‖a_S − a_T‖ median {df.dist.median():.3f} vs noise floor median {df.noise_floor.median():.3f}")
    print(df[[c for c in df.columns if c.startswith("proj_")]].median().round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calvin", "calvin-summary", "vlabench", "vlabench-summary", "stats"])
    ap.add_argument("--bench", default="vlabench", help="stats: calvin · vlabench")
    ap.add_argument("--gpu", type=int, default=5)
    ap.add_argument("--trials", default="10-19")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--worker", type=int, default=0, help="vlabench: this process's share of the (scene, A) groups")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    {"calvin": calvin, "calvin-summary": calvin_summary, "vlabench": vlabench,
     "vlabench-summary": vlabench_summary, "stats": open_stats}[a.cmd](a)


if __name__ == "__main__":
    main()
