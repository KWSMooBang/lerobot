"""Circuit tracing T102 (stage 40) step 0: policy-call frames of a recorded LIBERO-PRO run, by replaying its actions.

PRO venv (no torch). For each episode of a sc-bench LIBERO-PRO job (episodes.jsonl + steps/*.npz with the executed
actions), rebuild the same env (same bddl, init file, init index, seed, image size), step the recorded actions and
save, at every policy call (t % n_action_steps == 0, before the step):
  image / image2 / state  = the wire observation the policy server got (robosuite_obs_to_wire),
  obj_pos (n_obj, 3)      = world positions of every movable object (objects_dict order),
  eef_pos                 = to check the replay against the recording (max |Δ| is written per episode).
Plus, per task, the target's position in the clean LIBERO-Object scene (init 0–4) and in the PRO scene, so a later
step can name the lure (the object nearest the target's training position).

Usage (PRO venv):
  CUDA_VISIBLE_DEVICES=5 python phase40_replay.py --job <pos-base>/jobs/pro-obj-position --out <dir> [--limit 1]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

SHORTCUT = Path(__file__).resolve().parents[1]
if str(SHORTCUT) not in sys.path:
    sys.path.insert(0, str(SHORTCUT))

from common import episode_seed  # noqa: E402  (also pins MuJoCo EGL to the CUDA-visible GPU)

from bench.core.client import robosuite_obs_to_wire  # noqa: E402
from bench.libero_pro import catalog, sim  # noqa: E402

AGENT, WRIST = "agentview_image", "robot0_eye_in_hand_image"


def target_of(bddl: str) -> str:
    """Object of the (In <obj> basket_1_contain_region) / (On <obj> ...) goal."""
    g = catalog.bddl_goal(Path(bddl))
    m = re.search(r"\((?:In|On) (\S+) (\S+)\)", g, flags=re.I)
    if not m:
        raise ValueError(f"no On goal in {bddl}: {g}")
    return m.group(1)


def object_names(env: sim.ProEnv) -> list[str]:
    return list(env.env.env.objects_dict)


def object_pos(env: sim.ProEnv, names: list[str]) -> np.ndarray:
    e = env.env.env
    return np.stack([np.array(e.sim.data.body_xpos[e.obj_body_id[n]]) for n in names]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-action-steps", type=int, default=10)
    args = ap.parse_args()
    job, out = Path(args.job), Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    meta = json.loads((job / "run_meta.json").read_text())
    ident = meta["identity"]
    root = Path(meta["pro_root"])
    hw = int(ident["env_hw"][0])
    eps = [json.loads(x) for x in (job / "episodes.jsonl").read_text().splitlines() if x.strip()]
    eps.sort(key=lambda r: (r["task_id"], r["level"], r["init_idx"]))
    if args.limit:
        eps = eps[: args.limit]
    index_path = out / "episodes.jsonl"
    done = set()
    if index_path.exists():
        done = {(r["task_id"], r["level"], r["init_idx"]) for r in map(json.loads, index_path.read_text().splitlines())}

    # clean LIBERO-Object reference: the target's (and every object's) position in the training scenes
    ref_path = out / "clean_ref.json"
    if not ref_path.exists():
        ref = {}
        for tid in sorted({r["task_id"] for r in eps}):
            entry = catalog.task_entry(root, ident["suite"], "none", "original", tid, "training", "default")
            env = sim.make_env(entry, "libero", hw)
            names = object_names(env)
            pos = []
            for i in range(5):
                env.reset(i, episode_seed(int(ident["seed"]), 0, tid, i))
                pos.append(object_pos(env, names).tolist())
            ref[str(tid)] = {"target": target_of(entry["bddl"]), "names": names, "obj_pos": pos}
            env.close()
        ref_path.write_text(json.dumps(ref))
        print(f"clean ref: {len(ref)} tasks", flush=True)

    cur_key, env = None, None
    for r in eps:
        key = (r["task_id"], r["level"], r["init_idx"])
        if key in done:
            continue
        t0 = time.time()
        entry = catalog.task_entry(root, r["suite"], r["axis"], r["level"], r["task_id"], r["instruction_source"],
                                   r["init_source"])
        assert entry["init"] == r["init_file"], (entry["init"], r["init_file"])
        if entry["bddl"] != cur_key:
            if env is not None:
                env.close()
            env, cur_key = sim.make_env(entry, "libero", hw), entry["bddl"]
        names = object_names(env)
        rec = np.load(job / r["steps_file"])
        actions = rec["action"]
        obs = env.reset(r["init_idx"], int(r["seed"]))
        imgs, imgs2, states, opos, eefs, ts = [], [], [], [], [], []
        eef_rep = []
        for t in range(len(actions)):
            if t % args.n_action_steps == 0:
                w = robosuite_obs_to_wire(obs, AGENT, WRIST)
                imgs.append(w["image"])
                imgs2.append(w["image2"])
                states.append(w["state"])
                opos.append(object_pos(env, names))
                eefs.append(np.asarray(obs["robot0_eef_pos"], np.float32))
                ts.append(t)
            obs, _, _ = env.step(actions[t])
            eef_rep.append(np.asarray(obs["robot0_eef_pos"], np.float32))
        err = float(np.abs(np.stack(eef_rep) - rec["eef_pos"]).max())
        rel = f"task{r['task_id']:02d}_{r['level']}_init{r['init_idx']:02d}.npz"
        np.savez_compressed(out / "frames" / rel, image=np.stack(imgs), image2=np.stack(imgs2),
                            state=np.stack(states).astype(np.float32), obj_pos=np.stack(opos),
                            eef_pos=np.stack(eefs), t=np.asarray(ts), obj_names=np.asarray(names))
        row = {k: r[k] for k in ("task_id", "level", "init_idx", "seed", "instruction", "success",
                                 "first_grasp_object", "first_grasp_t", "n_steps")}
        row.update(target=target_of(entry["bddl"]), frames=f"frames/{rel}", n_calls=len(ts), replay_eef_err=err,
                   sec=round(time.time() - t0, 1))
        with index_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{rel} calls={len(ts)} eef_err={err:.2e} {row['sec']}s", flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
