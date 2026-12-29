"""Render every (task, start state)'s first observation of a PSG block in wire format (cam1_src "foreign" source).

Runs in the LIBERO-PRO venv, as the libero_pro worker builds it (sim.make_env + env.reset(init, episode seed) +
robosuite_obs_to_wire): the observation the policy is queried with at t = 0.
  MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=6 CUDA_VISIBLE_DEVICES=6 \
  /data3/woosung/envs/libero_pro/libero_pro/bin/python render_first_obs.py --block L-S --out first_obs_L-S.npz
Output: image (T, S, H, W, 3) uint8, image2 (same), state (T, S, 8) float32, task_ids (T,), starts (S,),
instruction (T,) str.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

SHORTCUT = Path(__file__).resolve().parents[2]
if str(SHORTCUT) not in sys.path:
    sys.path.insert(0, str(SHORTCUT))

from common import episode_seed  # noqa: E402

from bench.core.client import robosuite_obs_to_wire  # noqa: E402
from bench.libero_pro import sim  # noqa: E402
from bench.libero_pro.block_adapter import block_entry, load_block  # noqa: E402
from bench.libero_pro.worker import AGENT, WRIST  # noqa: E402

PRO_ROOT = Path("/data3/woosung/envs/libero_pro/libero_pro_src/libero/libero")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", default="L-S")
    ap.add_argument("--starts", default="0-49")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hw", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.starts.split("-"))
    starts = list(range(lo, hi + 1))
    blk = load_block(a.block)
    tasks = sorted(blk["tasks"], key=lambda t: int(t["index"]))
    imgs, imgs2, states, instr = [], [], [], []
    for task in tasks:
        e = block_entry(PRO_ROOT, blk, task)
        env = sim.make_env(e, "libero", a.hw)
        ti, ti2, ts = [], [], []
        for i in starts:
            obs = env.reset(i, episode_seed(a.seed, 0, int(task["index"]), i))
            w = robosuite_obs_to_wire(obs, AGENT, WRIST)
            ti.append(w["image"])
            ti2.append(w["image2"])
            ts.append(w["state"])
        env.close()
        imgs.append(np.stack(ti))
        imgs2.append(np.stack(ti2))
        states.append(np.stack(ts))
        instr.append(e["instruction_given"])
        print(a.block, task["index"], e["instruction_given"], flush=True)
    np.savez_compressed(a.out, image=np.stack(imgs), image2=np.stack(imgs2), state=np.stack(states).astype(np.float32),
                        task_ids=np.array([int(t["index"]) for t in tasks]), starts=np.array(starts),
                        instruction=np.array(instr))


if __name__ == "__main__":
    main()
