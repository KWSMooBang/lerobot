"""Circuit tracing T100 (stage 39): same robot pose, another LIBERO-Object layout.

For each A (libero_object task a) and init i of the phase30 self baseline os<a>, the recorded env actions are
replayed in A's env exactly as run_eval ran them (same variant env, init state, episode seed). At every policy call
before the first grasp (wire t), the robot's arm and gripper joint positions are copied into the env of every other
layout c (variant os<c>, same init index, reset and settled the same way), the sim is forwarded without stepping,
and the policy-view images (agentview `image`, wrist `image2`, after env_pre exactly like the wire) are taken.
The replayed A images are compared with the recorded wire (replay check).

Output per (a, i): <out>/a<a>_i<i>.npz with
  t (n,), call (n,), state (n, 8), imageA / image2A (n, 256, 256, 3)  — the replayed A observation
  image_c<c> / image2_c<c> (n, 256, 256, 3) for every c != a                — layout c, A's robot pose
  wire_diff (n,)  — mean |replayed A image − recorded wire image| (uint8 units)

Usage: python phase39_render.py --root <phase30> --out <dir> --gpu 1 [--a 0-9] [--inits 5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent), str(HERE.parent / "sae")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402


def rng(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--a", default="0-9")
    ap.add_argument("--inits", type=int, default=5)
    ap.add_argument("--max-calls", type=int, default=0, help="0: every pre-grasp call")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch

    import run_eval as R
    from collect import gpu_lock

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    meta = json.loads((root / "baseline" / "os0" / "run_meta.json").read_text())
    ma = meta["args"]
    argv = ["--policy", ma["policy"], "--checkpoint", ma["checkpoint"], "--suite", "libero_object",
            "--condition", "custom", "--variants-dir", ma["variants_dir"],
            "--variants", ",".join(f"os{c}" for c in range(10)), "--episodes", str(args.inits),
            "--n-action-steps", str(ma["n_action_steps"]), "--seed", str(ma["seed"]),
            "--out", str(out / "_spec"), "--video", "none"]
    rargs = R.build_parser().parse_args(argv)
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        spec = R.prepare_run(rargs, "single", R.gpu_name(rargs.device))
        policy, pre, post, env_pre, env_post, tokenizer, inf_meta = R.load_policy(
            rargs.policy, spec.ckpt, rargs.suite, rargs.n_action_steps, rargs.device, libero_adapter=spec.adapter)
        del policy
        torch.cuda.empty_cache()
        plan = {v.variant: (task_id, v) for task_id, vs in R.plan_variants(spec, tokenizer) for v in vs}
        # One LIBERO env alive at a time: with several envs in one process the offscreen render of one env
        # came out with another env's scene (smoke check, a7 i0: t=0 matched, later calls showed layout c).

        def open_env(c: int) -> tuple:
            task_id, v = plan[f"os{c}"]
            return R.make_env(rargs, spec.suite, task_id, spec.max_steps, inf_meta, v), task_id

        def reset(env: object, task_id: int, init: int) -> dict:
            seed = R.episode_seed(rargs.seed, rargs.repeat_idx, task_id, init)
            np.random.seed(seed % 2**32)
            env.init_state_id = init
            obs, _ = env.reset(seed=seed)
            return obs

        def view(obs: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            b = R.preprocess_observation(R._batchify(obs))
            b["task"] = ["x"]
            b = env_pre(b)

            def u8(k: str) -> np.ndarray:
                im = b[k][0].detach().float().cpu()
                return (im * 255).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()

            return (u8("observation.images.image"), u8("observation.images.image2"),
                    b["observation.state"][0].detach().float().cpu().numpy())

        def robot_idx(env: object) -> tuple[list[int], list[int]]:
            rb = R.inner(env).robots[0]
            g = rb._ref_gripper_joint_pos_indexes
            g = list(g.values())[0] if isinstance(g, dict) else g
            return list(rb._ref_joint_pos_indexes), list(g)

        def close(env: object) -> None:
            try:
                env.close()
            except Exception as e:  # noqa: BLE001
                log(f"close: {e!r}")

        A_list = rng(args.a)
        todo = [(a, i) for a in A_list for i in range(args.inits) if not (out / f"a{a}_i{i}.npz").exists()]
        # 1) replay every A episode, keep the joint positions and images at its pre-grasp calls
        recs: dict[tuple[int, int], dict] = {}
        for a in sorted({a for a, _ in todo}):
            env, task_id = open_env(a)
            bd = root / "baseline" / f"os{a}"
            for i in [i for aa, i in todo if aa == a]:
                tag = f"task{a:02d}/custom_os{a}_init{i:02d}.npz"
                wire = np.load(bd / "wire" / "libero_object" / tag)
                steps = np.load(bd / "steps" / "libero_object" / tag)
                grasped = [bool(x) for x in steps["grasped"]]
                first = next((t for t, g in enumerate(grasped) if g), len(grasped))
                calls = [(c, t) for c, t in enumerate(wire["t"].tolist()) if t <= first]
                if args.max_calls and len(calls) > args.max_calls:
                    calls = [calls[int(round(j * (len(calls) - 1) / (args.max_calls - 1)))]
                             for j in range(args.max_calls)]
                want = {t: c for c, t in calls}
                obs = reset(env, task_id, i)
                jA, gA = robot_idx(env)
                rec: dict[str, list] = {k: [] for k in ("t", "call", "state", "imageA", "image2A", "wire_diff",
                                                        "qpos_arm", "qpos_grip")}
                acts = steps["action"]
                for t in range(max(want) + 1):
                    if t in want:
                        imA, im2A, stA = view(obs)
                        k = want[t]
                        sim = R.inner(env).sim
                        rec["t"].append(t)
                        rec["call"].append(k)
                        rec["state"].append(stA)
                        rec["imageA"].append(imA)
                        rec["image2A"].append(im2A)
                        rec["wire_diff"].append(float(np.abs(imA.astype(np.int16) - wire["image"][k]).mean()))
                        rec["qpos_arm"].append(sim.data.qpos[jA].copy())
                        rec["qpos_grip"].append(sim.data.qpos[gA].copy())
                    if t < max(want):
                        obs, *_ = env.step(acts[t])
                recs[(a, i)] = rec
                wd = np.array(rec["wire_diff"])
                log(f"replay a{a} i{i}: {len(calls)} calls (first grasp t={first}), wire diff mean {wd.mean():.2f} "
                    f"max {wd.max():.2f}")
            close(env)
        # 2) every layout c: reset with the same init index, put A's robot pose in, render
        inits = sorted({i for _, i in todo})
        for c in range(10):
            if not any(a != c for a, _ in todo):
                continue
            env, task_id = open_env(c)
            for i in inits:
                reset(env, task_id, i)
                jC, gC = robot_idx(env)
                sim = R.inner(env).sim
                base_q, base_v = sim.data.qpos.copy(), sim.data.qvel.copy()
                for (a, ii), rec in recs.items():
                    if ii != i or a == c:
                        continue
                    rec[f"image_c{c}"], rec[f"image2_c{c}"] = [], []
                    for qa, qg in zip(rec["qpos_arm"], rec["qpos_grip"], strict=True):
                        sim.data.qpos[:] = base_q
                        sim.data.qvel[:] = 0
                        sim.data.qpos[jC] = qa
                        sim.data.qpos[gC] = qg
                        sim.forward()
                        oc = env._format_raw_obs(R.inner(env)._get_observations(force_update=True))
                        imC, im2C, _ = view(oc)
                        rec[f"image_c{c}"].append(imC)
                        rec[f"image2_c{c}"].append(im2C)
                    sim.data.qpos[:] = base_q
                    sim.data.qvel[:] = base_v
                    sim.forward()
            log(f"layout c{c} rendered")
            close(env)
        for (a, i), rec in recs.items():
            np.savez_compressed(out / f"a{a}_i{i}.npz", **{k: np.stack(v) for k, v in rec.items()})
        log(f"wrote {len(recs)} files")


if __name__ == "__main__":
    main()
