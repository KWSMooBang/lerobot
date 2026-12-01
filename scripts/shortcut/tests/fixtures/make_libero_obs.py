"""Write libero_goal_t0_i0_obs.npz: one raw LIBERO observation (robosuite keys) for tests/test_openpi_client.py.

    MUJOCO_GL=egl uv run python scripts/shortcut/tests/fixtures/make_libero_obs.py [--res 256]

lerobot LiberoEnv on libero_goal task 0, init state 0, seed 7, after its 10 settle steps (what the first
policy call of an episode sees), at openpi's render size 256. Saved: agentview_image, robot0_eye_in_hand_image,
robot0_eef_pos, robot0_eef_quat, robot0_gripper_qpos (raw, upside down), instruction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--out", default=str(HERE / "libero_goal_t0_i0_obs.npz"))
    a = ap.parse_args()
    from run_eval import libero

    lib = libero()
    suite = lib.get_suite("libero_goal")
    env = lib.LiberoEnv(
        suite,
        0,
        "libero_goal",
        obs_type="pixels_agent_pos",
        observation_height=a.res,
        observation_width=a.res,
    )
    env.init_state_id = 0
    obs, _ = env.reset(seed=7)
    rs = obs["robot_state"]
    np.savez_compressed(
        a.out,
        agentview_image=obs["pixels"]["image"],
        robot0_eye_in_hand_image=obs["pixels"]["image2"],
        robot0_eef_pos=rs["eef"]["pos"],
        robot0_eef_quat=rs["eef"]["quat"],
        robot0_gripper_qpos=rs["gripper"]["qpos"],
        instruction=np.array(env.task_description),
    )
    env.close()
    print(a.out, Path(a.out).stat().st_size, "bytes")


if __name__ == "__main__":
    main()
