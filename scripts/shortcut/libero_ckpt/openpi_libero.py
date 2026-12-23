"""T090: openpi's official π0.5 LIBERO checkpoint (gs://openpi-assets/checkpoints/pi05_libero) as a lerobot
PI05Policy with the inputs and outputs openpi gives it, behind the same (policy, pre, post) interface as
common.load_policy, so run_eval.py, patch_hooks and the T087 scripts run it unchanged (--checkpoint openpi:pi05_libero).

Checkpoint facts (openpi 215abfb, src/openpi/training/config.py "pi05_libero"; examples/libero/main.py):
  * Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False): 30k steps from pi05_base on
    physical-intelligence/libero; the state is not a model input; the prompt is the pi0 text format
    <bos> + cleaned instruction + "\\n" (no "Task: ", no "State: ").
  * images: rendered 256x256 (LIBERO_ENV_RESOLUTION; the env here is built at 256 too);
    agentview -> base_0_rgb, wrist -> left_wrist_0_rgb, right_wrist_0_rgb = zeros with mask False (pi05);
    the client rotates both 180° (img[::-1, ::-1]) and resizes 256 -> 224 with image_tools.resize_with_pad
    (PIL bilinear on uint8). lerobot's LIBERO env processor already rotates; an empty camera is -1 with mask 0
    (= openpi's zero uint8 image after [-1, 1] scaling, masked).
  * normalization: quantile (pi05): a = (x + 1) / 2 * (q99 - q01 + 1e-6) + q01 (7 dims; LIBERO actions are
    already deltas, extra_delta_transform False).
  * client: replan every 5 steps of the 10-step chunk; 10 settle steps; max steps 220 / 280 / 300 / 520
    (spatial / object / goal / 10) — lerobot's spatial limit is 280, pass --max-steps 220 to match.
Weights: vlabench_convert.py --source gs://…/pi05_libero (811 keys; identical to lerobot/pi05_libero_base up to
bf16 rounding, T090).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "vlabench"))

ROOT = Path("/data0/woosung/pi05_libero_openpi")
CKPTS = {"openpi:pi05_libero": ROOT / "torch"}
NORM_REL = "assets/physical-intelligence/libero/norm_stats.json"
CHUNK = 10
REPLAN = 5
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
RES = 256  # examples/libero/main.py LIBERO_ENV_RESOLUTION (lerobot's LIBERO default renders 360)


KVMASK = "openpi:kvmask="  # openpi:kvmask=<dir>: pi05_libero + the trained weights of kvmask/train_kvmask.py


def base_ckpt(ckpt: str) -> str:
    return "openpi:pi05_libero" if ckpt.startswith(KVMASK) else ckpt


def is_openpi(ckpt: str) -> bool:
    return base_ckpt(ckpt) in CKPTS


def norm_stats(ckpt: str = "openpi:pi05_libero") -> dict[str, np.ndarray]:
    a = json.loads((CKPTS[base_ckpt(ckpt)] / NORM_REL).read_text())["norm_stats"]["actions"]
    return {k: np.asarray(a[k], dtype=np.float64) for k in ("q01", "q99", "mean", "std")}


def make_config(device: str, n_action_steps: int = REPLAN) -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in IMAGE_KEYS}
    feats["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    return PI05Config(
        dtype=torch.bfloat16,
        chunk_size=CHUNK,
        n_action_steps=n_action_steps,
        empty_cameras=1,
        tokenizer_max_length=200,
        num_inference_steps=10,
        device=device,
        input_features=feats,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )


class OpenpiPre:
    """env_pre batch (images float [0, 1] B×3×256×256, already rotated; "task" list) -> PI05Policy batch:
    PIL-resized 224 images, openpi pi0-format tokens. The state passes through (the model never reads it)."""

    steps = ()  # bind_relative_anchor: no relative-action step

    def __init__(self, tokenizer: Any, device: str) -> None:
        self.tokenizer, self.device = tokenizer, device

    def reset(self) -> None:
        pass

    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        from vlabench_policy import prompt_ids, resize_224, to_tensor

        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        out: dict[str, Any] = {}
        for k in IMAGE_KEYS:
            x = batch[k]
            u8 = (x.detach().float().cpu() * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            out[k] = torch.stack([to_tensor(resize_224(im)) for im in u8]).to(self.device)
        ids, masks = zip(*(prompt_ids(self.tokenizer, t) for t in batch["task"]), strict=True)
        out[OBS_LANGUAGE_TOKENS] = torch.stack(ids).to(self.device)
        out[OBS_LANGUAGE_ATTENTION_MASK] = torch.stack(masks).to(self.device)
        if "observation.state" in batch:
            out["observation.state"] = batch["observation.state"].to(self.device)
        out["task"] = batch["task"]
        return out


class OpenpiPost:
    """normalized 7-d action (B×7 from select_action) -> LIBERO action (quantile unnormalization)."""

    def __init__(self, stats: dict[str, np.ndarray]) -> None:
        self.q01 = torch.tensor(stats["q01"][:7], dtype=torch.float32)
        self.q99 = torch.tensor(stats["q99"][:7], dtype=torch.float32)

    def reset(self) -> None:
        pass

    def __call__(self, action: torch.Tensor) -> torch.Tensor:
        a = action.float()
        q01, q99 = self.q01.to(a.device), self.q99.to(a.device)
        return (a[..., :7] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


def load(ckpt: str, suite: str, n_action_steps: int, device: str = "cuda") -> tuple:
    """(policy, pre, post, env_pre, env_post, tokenizer, meta) like common.load_policy."""
    import os

    from common import load_tokenizer
    from vlabench_policy import load_policy as load_converted

    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors

    cfg = make_config(device, n_action_steps)
    policy, lmeta = load_converted(str(CKPTS[base_ckpt(ckpt)]), device, cfg=cfg)
    if ckpt.startswith(KVMASK):  # overlay the fine-tuned parameters (EMA) saved by train_kvmask.py
        from safetensors.torch import load_file

        d = Path(ckpt[len(KVMASK):])
        sd = load_file(str(d / "trainable.safetensors"))
        own = policy.state_dict()
        bad = sorted(k for k in sd if k not in own or own[k].shape != sd[k].shape)
        if bad:
            raise RuntimeError(f"{d}: keys not in the model: {bad[:5]}")
        policy.load_state_dict({k: v.to(own[k].dtype) for k, v in sd.items()}, strict=False)
        lmeta.update(kvmask_dir=str(d), kvmask_keys=len(sd), kvmask_train=json.loads((d / "train.json").read_text()))
    meta: dict[str, Any] = {
        "policy_type": "pi05", "checkpoint_format": "openpi (pi05_libero, converted)", **lmeta,
        "chunk_size": CHUNK, "n_action_steps": n_action_steps, "num_inference_steps": 10,
        "prompt_format": "<bos>{instruction}\\n (openpi pi0, no state)", "normalization": "quantile q01/q99 (openpi)",
        "image_resize": "PIL bilinear resize_with_pad 256->224 (openpi_client)", "dtype": "bfloat16",
        "temporal_ensembling": False, "libero_adapter": None,
    }
    if spec := os.environ.get("SC_PATCH"):  # circuit tracing: closed-loop activation patching between two prompts
        sys.path.insert(0, str(HERE.parent / "circuit"))
        import patch_hooks

        meta.update(patch_hooks.patch_from_env(policy, spec))
    if spec := os.environ.get("SC_KO"):  # KV-masking stage 0-c: action-expert attention knockout of prefix regions
        sys.path.insert(0, str(HERE.parent / "kvmask"))
        import ko_hooks

        meta.update(ko_hooks.ko_from_env(policy, spec))
    if spec := os.environ.get("SC_GUIDE"):  # KV-masking guidance: v + Σ w (v − v[cells masked]) per denoising step
        sys.path.insert(0, str(HERE.parent / "kvmask"))
        import guide_hooks

        meta.update(guide_hooks.guide_from_env(policy, spec))
    tokenizer = load_tokenizer()
    env_cfg = LiberoEnvConfig(task=suite, observation_height=RES, observation_width=RES)  # openpi: 256
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    meta["env_observation_hw"] = [env_cfg.observation_height, env_cfg.observation_width]
    meta["control_mode"] = env_cfg.control_mode
    return policy, OpenpiPre(tokenizer, device), OpenpiPost(norm_stats(ckpt)), env_pre, env_post, tokenizer, meta
