"""run_eval loaders for non-π0.5 LIBERO policies (T096 / T097): `molmoact2:libero`, `groot:libero`.
# Copied from the VLA-MI session's scripts/shortcut/other_models/loaders.py (branch lab/vla-mi, T096/T097) for the model-agnostic guidance.

common.load_policy dispatches here for those checkpoint names and gets back the usual
(policy, pre, post, env_pre, env_post, tokenizer, meta). run_eval feeds `observation.images.image2` (wrist);
the wrapper renames it to `observation.images.wrist_image`, the key both checkpoints expect.

Closed-loop patching (SC_PATCH = JSON spec): at every policy call that starts a new chunk, the same observation
is also preprocessed with the source instruction (spec["source_map"][instruction]); the policy's chunk is then
generated from A's context with the regions / layers (blocks) / denoising steps of the spec taken from B's
(patch_lib). spec["when"] = "pre" / "post" restricts patching to calls where nothing / something is held
(run_eval's CALL_STATE, as in phase26_patch).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
GROOT_SNAP = ("/cache/huggingface/hub/models--nvidia--GR00T-N1.7-LIBERO/snapshots/"
              "658540327860f93dd2cb9c1ed3e3b10fb792a0eb")
QWEN3VL_PROC = ("/cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/"
                "89644892e4d85e24eaac8bacfd4f463576704203")
N_ACTION_STEPS = {"molmoact2": 10, "groot": 16}


class RenamePre:
    """image2 -> wrist_image, then the policy preprocessor; with a patch, also B's preprocessed batch."""

    def __init__(self, pre: Any, policy: Any, patch: dict | None) -> None:
        self.pre, self.policy, self.patch = pre, policy, patch

    def reset(self) -> None:
        self.pre.reset()

    def __call__(self, batch: dict) -> dict:
        b = dict(batch)
        b["observation.images.wrist_image"] = b.pop("observation.images.image2")
        if self.patch is not None and len(self.policy._action_queue) == 0:
            src = self.patch["source_map"].get(b["task"][0])
            assert src is not None, f"no source for {b['task'][0]!r}"
            self.policy._sc_src = self.pre(dict(b, task=[src]))  # B first: A's pack state stays cached
        return self.pre(b)


def load(ckpt: str, suite: str, n_action_steps: int, device: str = "cuda") -> tuple:
    import torch

    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    kind = ckpt.split(":")[0]
    env_cfg = LiberoEnv(task=suite, camera_name_mapping={"agentview_image": "image",
                                                         "robot0_eye_in_hand_image": "wrist_image"})
    if kind == "molmoact2":
        from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config

        cfg = MolmoAct2Config(checkpoint_path="allenai/MolmoAct2-LIBERO", norm_tag="libero",
                              inference_action_mode="continuous", dtype=torch.float32, train_mode_vlm="freeze",
                              device=device, enable_inference_cuda_graph=False, n_action_steps=n_action_steps)
        meta = {"checkpoint_format": "allenai/MolmoAct2-LIBERO (HF original, norm_tag libero)", "dtype": "float32",
                "num_inference_steps": 10}
    elif kind == "groot":
        os.environ.setdefault("SC_GROOT_PROC", QWEN3VL_PROC)
        sys.path.insert(0, str(HERE))
        import lerobot_eval_libero  # noqa: F401  (GR00T processor / absolute-decode patches)
        from lerobot.policies.groot.configuration_groot import GrootConfig

        cfg = GrootConfig(base_model_path=f"{GROOT_SNAP}/{suite}", embodiment_tag="libero_sim",
                          use_relative_actions=False, device=device, n_action_steps=n_action_steps)
        meta = {"checkpoint_format": f"nvidia/GR00T-N1.7-LIBERO/{suite}", "dtype": "bf16 autocast",
                "num_inference_steps": 4}
    else:
        raise ValueError(ckpt)
    policy = make_policy(cfg, env_cfg=env_cfg).eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=None,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    meta.update(policy_type=kind, n_action_steps=n_action_steps, libero_adapter=None)
    patch = None
    if raw := os.environ.get("SC_PATCH"):
        patch = json.loads(Path(raw).read_text() if not raw.lstrip().startswith("{") else raw)
        sys.path.insert(0, str(HERE))
        sys.path.insert(0, str(HERE.parent / "circuit"))
        import patch_hooks  # noqa: F401  (run_eval then keeps patch_hooks.CALL_STATE up to date)
        import patch_lib

        patch_lib.attach(policy, kind, patch, os.environ.get("SC_PATCH_LOG"))
        meta["patch"] = patch
    from common import load_tokenizer

    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy.config)
    meta["env_observation_hw"] = [env_cfg.observation_height, env_cfg.observation_width]
    meta["control_mode"] = env_cfg.control_mode
    return policy, RenamePre(pre, policy, patch), post, env_pre, env_post, load_tokenizer(), meta
