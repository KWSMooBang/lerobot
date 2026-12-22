"""Probe MolmoAct2-LIBERO on a π0.5 screen frame: token layout of the prompt and an A/B action check."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402,F401

common.ensure_libero_config()
import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot.envs.configs import LiberoEnv  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config  # noqa: E402


def load():
    cfg = MolmoAct2Config(checkpoint_path="allenai/MolmoAct2-LIBERO", norm_tag="libero",
                          inference_action_mode="continuous", dtype=torch.float32, train_mode_vlm="freeze",
                          device="cuda", enable_inference_cuda_graph=False)
    env = LiberoEnv(task="libero_goal", camera_name_mapping={"agentview_image": "image",
                                                            "robot0_eye_in_hand_image": "wrist_image"})
    pol = make_policy(cfg, env_cfg=env).eval()
    pre, post = make_pre_post_processors(policy_cfg=pol.config, pretrained_path=None,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return pol, pre, post


if __name__ == "__main__":
    pol, pre, post = load()
    W = sys.argv[1]
    d = np.load(W)
    c = 5
    img = torch.from_numpy(d["image"][c]).permute(2, 0, 1).float().div(255)[None]
    img2 = torch.from_numpy(d["image2"][c]).permute(2, 0, 1).float().div(255)[None]
    st = torch.from_numpy(d["state"][c]).float()[None]
    for task in ["open the middle drawer of the cabinet", "put the bowl on the plate"]:
        ob = pre({"observation.images.image": img, "observation.images.wrist_image": img2,
                  "observation.state": st, "task": [task]})
        print({k: (tuple(v.shape), v.dtype) if torch.is_tensor(v) else type(v) for k, v in ob.items()})
        mi = pol._model_inputs(ob)
        ids = mi["input_ids"][0]
        tok = pol._backbone().config
        print("len", ids.shape, "image_patch", getattr(tok, "image_patch_id", None))
        vals, counts = torch.unique_consecutive(ids, return_counts=True)
        runs = [(int(v), int(n)) for v, n in zip(vals, counts)]
        print("runs(>3):", [(i, r) for i, r in enumerate(runs) if r[1] > 3][:20], "nruns", len(runs))
        np.save(f"/tmp/claude-1027/-workspace-VLA-MI/8fe7da3a-de1e-5662-96ca-959f35901b16/scratchpad/ids_{len(task)}.npy", ids.cpu().numpy()); np.save("/tmp/claude-1027/-workspace-VLA-MI/8fe7da3a-de1e-5662-96ca-959f35901b16/scratchpad/tt.npy", ob["token_type_ids"][0].cpu().numpy())
        with torch.inference_mode():
            a = pol.predict_action_chunk(ob, noise=torch.zeros(1, 10, pol._backbone().config.max_action_dim,
                                                                  device="cuda"))
        print(task, a[0, :3])
