"""Probe GR00T N1.7 LIBERO (official weights) on a π0.5 screen frame: prompt token layout and A/B actions."""

import os
import sys
from pathlib import Path

os.environ.setdefault("SC_GROOT_PROC", "/cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
                      "89644892e4d85e24eaac8bacfd4f463576704203")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lerobot_eval_libero  # noqa: E402,F401  (LIBERO config, GR00T processor / decode patches)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot.envs.configs import LiberoEnv  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.policies.groot.configuration_groot import GrootConfig  # noqa: E402

SNAP = "/cache/huggingface/hub/models--nvidia--GR00T-N1.7-LIBERO/snapshots/658540327860f93dd2cb9c1ed3e3b10fb792a0eb"


def load(suite: str):
    cfg = GrootConfig(base_model_path=f"{SNAP}/{suite}", embodiment_tag="libero_sim", use_relative_actions=False,
                      device="cuda")
    env = LiberoEnv(task=suite, camera_name_mapping={"agentview_image": "image",
                                                     "robot0_eye_in_hand_image": "wrist_image"})
    pol = make_policy(cfg, env_cfg=env).eval()
    pre, post = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=None,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return pol, pre, post


if __name__ == "__main__":
    pol, pre, post = load("libero_goal")
    d = np.load(sys.argv[1])
    c = 5
    img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)[None]
    img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)[None]
    st = torch.from_numpy(d["state"][c]).float()[None]
    print(type(pol), [type(s).__name__ for s in pre.steps])
    for task in ["open the middle drawer of the cabinet", "put the bowl on the plate"]:
        ob = pre({"observation.images.image": img, "observation.images.wrist_image": img2,
                  "observation.state": st, "task": [task]})
        print({k: (tuple(v.shape), v.dtype) for k, v in ob.items() if torch.is_tensor(v)})
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(os.environ["SC_GROOT_PROC"])
        ids = ob["input_ids"][0].tolist(); print([(i, tk.decode([x])) for i, x in enumerate(ids) if x != 151655])
        print("img tokens", sum(x == 151655 for x in ids), "mm", ob["mm_token_type_ids"][0].tolist()[:5])
        with torch.inference_mode():
            a = pol.predict_action_chunk(ob)
        print(task, a.shape, a[0, :2])
