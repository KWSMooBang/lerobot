"""openpi's official π0 LIBERO checkpoint (gs://openpi-assets/checkpoints/pi0_libero) as a lerobot PI0Policy with
the inputs and outputs openpi gives it, behind the interface of openpi_libero.load (--checkpoint openpi:pi0_libero).

Checkpoint facts (openpi 215abfb, src/openpi/training/config.py "pi0_libero"; examples/libero/main.py):
  * Pi0Config(): pi0 (not pi05), action_horizon 50, action_dim 32, max_token_len 48, 10 Euler steps, 30k steps
    from pi0_base on physical-intelligence/libero.
  * the state is a model input (state_proj): 8-d LIBERO state (eef pos, axis-angle, gripper qpos) padded to 32;
    the prompt is <bos> + cleaned instruction + "\\n" (pi0 text format, no state in it).
  * images as pi05_libero: agentview -> base_0_rgb, wrist -> left_wrist_0_rgb, right_wrist_0_rgb = zeros with
    mask False (pi0, not pi0-FAST); 256 render, rotated 180°, resize_with_pad -> 224 (PIL bilinear).
  * normalization: mean / std (use_quantile_norm = model_type != PI0): x_n = (x - mean) / (std + 1e-6) for the
    state, a = a_n * (std + 1e-6) + mean for the actions.
  * extra_delta_transform=True: the model predicts the first 6 action dims relative to the state, so after
    unnormalization the query's (unnormalized) state[:6] is added to every action of the chunk (AbsoluteActions,
    make_bool_mask(6, -1)); the gripper stays absolute.
  * client: replan every 5 steps of the 50-step chunk; 10 settle steps; step limits 220 / 280 / 300 / 520.
Weights: openpi examples/convert_jax_model_to_pytorch.py (config pi0_libero) -> <ROOT>/torch/model.safetensors.
Unnormalization + AbsoluteActions run inside predict_action_chunk (they need the query's state, not the state of
the step an action is executed at), so the post processor only keeps the first 7 dims.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "vlabench"))

ROOT = Path(os.environ.get("SC_PI0_LIBERO_ROOT", "/data3/woosung/models/openpi/pi0_libero"))
CKPTS = {"openpi:pi0_libero": ROOT / "torch"}
NORM_REL = "assets/physical-intelligence/libero/norm_stats.json"
CHUNK = 50
REPLAN = 5
MAX_TOKENS = 48
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
RES = 256
RAW_STATE = "observation.state_raw"


def norm_stats(ckpt: str = "openpi:pi0_libero") -> dict[str, dict[str, np.ndarray]]:
    d = json.loads((CKPTS[ckpt] / NORM_REL).read_text())["norm_stats"]
    return {k: {s: np.asarray(d[k][s], dtype=np.float64) for s in ("mean", "std")} for k in ("state", "actions")}


def make_config(device: str, n_action_steps: int = REPLAN) -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi0.configuration_pi0 import PI0Config

    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in IMAGE_KEYS}
    feats["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
    return PI0Config(
        dtype=torch.bfloat16,
        chunk_size=CHUNK,
        n_action_steps=n_action_steps,
        empty_cameras=1,
        tokenizer_max_length=MAX_TOKENS,
        num_inference_steps=10,
        device=device,
        input_features=feats,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
    )


def load_weights(policy: Any, path: Path) -> dict[str, Any]:
    """openpi-PyTorch safetensors -> PI0Policy (strict: nothing missing or left over but the unused expert head)."""
    from safetensors.torch import load_file

    raw = load_file(str(path / "model.safetensors"))
    fixed = policy._fix_pytorch_state_dict_keys(raw, policy.config)
    sd = {k if k.startswith("model.") else f"model.{k}": v for k, v in fixed.items()}
    own_sd = policy.state_dict()
    lm = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
    if lm in own_sd and lm not in sd:
        sd[lm] = torch.zeros_like(own_sd[lm])
    extra = sorted(k for k in sd if k not in own_sd)
    allowed_extra = {lm}
    sd = {k: v for k, v in sd.items() if k in own_sd}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    if missing or unexpected or set(extra) - allowed_extra:
        raise RuntimeError(f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]} extra={extra[:5]}")
    bad = sorted(k for k, v in sd.items() if tuple(v.shape) != tuple(own_sd[k].shape))
    if bad:
        raise RuntimeError(f"shape mismatch: {bad[:5]}")
    return {"checkpoint": str(path), "dropped_keys": extra, "n_keys": len(sd)}


class Pi0Pre:
    """env_pre batch (images float [0, 1] B×3×256×256, already rotated; 8-d raw state; "task") -> PI0Policy batch:
    PIL-resized 224 images, pi0-format tokens (48), mean/std-normalized state; the raw state rides along."""

    steps = ()

    def __init__(self, tokenizer: Any, stats: dict[str, np.ndarray], device: str) -> None:
        self.tokenizer, self.device = tokenizer, device
        self.mean = torch.tensor(stats["mean"][:8], dtype=torch.float32)
        self.std = torch.tensor(stats["std"][:8], dtype=torch.float32)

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
        ids, masks = zip(*(prompt_ids(self.tokenizer, t, max_len=MAX_TOKENS) for t in batch["task"]), strict=True)
        out[OBS_LANGUAGE_TOKENS] = torch.stack(ids).to(self.device)
        out[OBS_LANGUAGE_ATTENTION_MASK] = torch.stack(masks).to(self.device)
        raw = batch["observation.state"].detach().float().cpu()[:, :8]
        out["observation.state"] = ((raw - self.mean) / (self.std + 1e-6)).to(self.device)
        out[RAW_STATE] = raw.to(self.device)
        out["task"] = batch["task"]
        return out


class Pi0Post:
    """predict_action_chunk already returns env actions (unnormalized, absolute): keep the first 7 dims."""

    def reset(self) -> None:
        pass

    def __call__(self, action: torch.Tensor) -> torch.Tensor:
        return action[..., :7].float()


def wrap_chunk(policy: Any, stats: dict[str, np.ndarray]) -> None:
    """predict_action_chunk -> unnormalized absolute actions (AbsoluteActions with the query's state)."""
    inner = policy.predict_action_chunk
    mean = torch.tensor(stats["mean"][:7], dtype=torch.float32)
    std = torch.tensor(stats["std"][:7], dtype=torch.float32)

    def predict(batch: dict[str, Any], **kw: Any) -> torch.Tensor:
        a = inner(batch, **kw).float()[..., :7]
        a = a * (std.to(a.device) + 1e-6) + mean.to(a.device)
        raw = batch[RAW_STATE].to(a.device).float()
        a[..., :6] = a[..., :6] + raw[:, None, :6]
        return a

    predict.__signature__ = __import__("inspect").signature(inner)  # type: ignore[attr-defined]
    policy.predict_action_chunk = predict


def load(ckpt: str, suite: str, n_action_steps: int, device: str = "cuda") -> tuple:
    """(policy, pre, post, env_pre, env_post, tokenizer, meta) like common.load_policy."""
    from common import load_tokenizer

    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy

    cfg = make_config(device, n_action_steps)
    policy = PI0Policy(cfg)
    lmeta = load_weights(policy, CKPTS[ckpt])
    policy.to(device).eval()
    stats = norm_stats(ckpt)
    meta: dict[str, Any] = {
        "policy_type": "pi0", "checkpoint_format": "openpi (pi0_libero, converted)", **lmeta,
        "chunk_size": CHUNK, "n_action_steps": n_action_steps, "num_inference_steps": 10,
        "prompt_format": "<bos>{instruction}\\n (openpi pi0), max 48 tokens", "state": "8-d, mean/std",
        "normalization": "mean/std (openpi pi0)", "actions": "first 6 dims + query state (extra_delta_transform)",
        "image_resize": "PIL bilinear resize_with_pad 256->224 (openpi_client)", "dtype": "bfloat16",
        "temporal_ensembling": False, "libero_adapter": None,
    }
    if spec := os.environ.get("SC_GUIDE"):  # KV-masking guidance (guide_hooks supports lerobot PI0Policy)
        sys.path.insert(0, str(HERE.parent / "kvmask"))
        import guide_hooks

        meta.update(guide_hooks.guide_from_env(policy, spec))
    wrap_chunk(policy, stats["actions"])
    tokenizer = load_tokenizer()
    env_cfg = LiberoEnvConfig(task=suite, observation_height=RES, observation_width=RES)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    meta["env_observation_hw"] = [env_cfg.observation_height, env_cfg.observation_width]
    meta["control_mode"] = env_cfg.control_mode
    return policy, Pi0Pre(tokenizer, stats["state"], device), Pi0Post(), env_pre, env_post, tokenizer, meta
