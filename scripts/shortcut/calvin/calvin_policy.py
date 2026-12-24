"""RLinf π0.5 CALVIN checkpoints (openpi-PyTorch format) as a lerobot PI05Policy, with the inputs RLinf's
openpi fork gives them (T088).

Checkpoint facts (metadata.pt TrainConfig `pi05_calvin`, RLinf/openpi src/openpi/training/config.py):
  * pi05, action_horizon 5, action_dim 32 (first 7 used: delta ee pos 3, delta ee rot 3, gripper),
    max_token_len 200, 10 denoising steps, trained 10k steps (batch 32) on InternRobotics/InternData-Calvin_ABC.
  * discrete_state_input=False: the state is not an input at all (pi05 has no state projection) and the prompt
    is the openpi pi0 format: <bos> + cleaned instruction + "\n" (not "Task: ...;\nAction: ").
  * images: base_0_rgb = static camera (200x200), left_wrist_0_rgb = gripper camera (84x84), right_wrist_0_rgb =
    zeros with mask False; each resized to 224x224 (jax.image.resize linear on uint8, rounded).
    Here: image = static, image2 = gripper, empty_camera_0 = the masked third slot (same slot order as LIBERO).
  * normalization: quantile (create_base_config sets use_quantile_norm = model_type != PI0), so the action is
    (a + 1) / 2 * (q99 - q01 + 1e-6) + q01 on the first 7 dims, then gripper -> sign (+1 open, -1 close).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HUB = Path("/cache/huggingface/hub")
CKPTS = {
    "sft": "RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT",
}
CHUNK = 5
ACTION_DIM = 7
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")


def snapshot(ckpt: str) -> Path:
    repo = CKPTS.get(ckpt, ckpt)
    if Path(repo).is_dir():
        return Path(repo)
    snaps = sorted((HUB / f"models--{repo.replace('/', '--')}" / "snapshots").iterdir())
    return snaps[-1]


def norm_stats(snap: Path) -> dict[str, np.ndarray]:
    path = next(snap.rglob("norm_stats.json"))
    a = json.loads(path.read_text())["norm_stats"]["actions"]
    return {k: np.asarray(a[k], dtype=np.float64) for k in ("q01", "q99", "mean", "std")}


def make_config(device: str) -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in IMAGE_KEYS}
    feats["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    cfg = PI05Config(
        dtype=torch.bfloat16,
        chunk_size=CHUNK,
        n_action_steps=CHUNK,
        empty_cameras=1,
        tokenizer_max_length=200,
        num_inference_steps=10,
        device=device,
        input_features=feats,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )
    return cfg


def load_policy(ckpt: str = "sft", device: str = "cuda") -> tuple[Any, dict[str, Any]]:
    """PI05Policy with the RLinf weights (strict: every key mapped, nothing left over)."""
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors.torch import load_file

    snap = snapshot(ckpt)
    cfg = make_config(device)
    policy = PI05Policy(cfg)
    sd = policy._convert_openpi_state_dict(load_file(str(snap / "model.safetensors")))
    # the expert's lm_head is unused (actions come from action_out_proj); lerobot drops it from the module
    own = set(policy.state_dict())
    extra = sorted(k for k in sd if k not in own)
    sd = {k: v for k, v in sd.items() if k in own}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    allowed_extra = {"model.paligemma_with_expert.gemma_expert.lm_head.weight"}
    if missing or unexpected or set(extra) - allowed_extra:
        raise RuntimeError(f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]} extra={extra[:5]}")
    policy.to(device).eval()
    meta = {"checkpoint": CKPTS.get(ckpt, ckpt), "snapshot": snap.name, "dropped_keys": extra}
    return policy, meta


def resize_224(img: np.ndarray) -> torch.Tensor:
    """uint8 HxWx3 square image -> float [0,1] 3x224x224, as openpi's resize_with_pad (linear, rounded)."""
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float()
    if t.shape[-2:] != (224, 224):
        if t.shape[-1] != t.shape[-2]:
            raise ValueError(f"non-square image {t.shape}")
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False, antialias=False)
        t = t.round().clamp(0, 255)
    return t[0] / 255.0


def prompt_ids(tokenizer: Any, text: str, max_len: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    cleaned = text.strip().replace("_", " ").replace("\n", " ")
    ids = tokenizer(cleaned, add_special_tokens=True)["input_ids"] + tokenizer.encode("\n", add_special_tokens=False)
    ids = ids[:max_len]
    mask = [True] * len(ids) + [False] * (max_len - len(ids))
    ids = ids + [0] * (max_len - len(ids))
    return torch.tensor(ids), torch.tensor(mask)


class CalvinPi05:
    """observation (static, gripper uint8) + instruction -> 5 env actions (7-d, gripper ±1)."""

    def __init__(self, ckpt: str = "sft", device: str = "cuda") -> None:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from common import load_tokenizer

        self.policy, self.meta = load_policy(ckpt, device)
        self.stats = norm_stats(snapshot(ckpt))
        self.tokenizer = load_tokenizer()
        self.device = device
        import os

        if spec := os.environ.get("SC_GUIDE"):  # KV-masking guidance (kvmask/guide_hooks.py; same spec as LIBERO)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvmask"))
            import guide_hooks

            self.meta.update(guide_hooks.guide_from_env(self.policy, spec))

    def batch(self, static: np.ndarray, gripper: np.ndarray, text: str | list[str]) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else list(text)
        ids, masks = zip(*(prompt_ids(self.tokenizer, t) for t in texts), strict=True)
        n = len(texts)
        img = resize_224(static)[None].expand(n, -1, -1, -1)
        wr = resize_224(gripper)[None].expand(n, -1, -1, -1)
        return {
            IMAGE_KEYS[0]: img.to(self.device),
            IMAGE_KEYS[1]: wr.to(self.device),
            "observation.language.tokens": torch.stack(ids).to(self.device),
            "observation.language.attention_mask": torch.stack(masks).to(self.device),
        }

    def unnormalize(self, a: np.ndarray) -> np.ndarray:
        q01, q99 = self.stats["q01"], self.stats["q99"]
        out = (a[..., :ACTION_DIM] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        return out

    @torch.no_grad()
    def act(
        self, static: np.ndarray, gripper: np.ndarray, text: str | list[str], noise: torch.Tensor | None = None
    ) -> np.ndarray:
        """(n, 5, 7) env actions; gripper column already ±1."""
        b = self.batch(static, gripper, text)
        a = self.policy.predict_action_chunk(b, noise=noise).float().cpu().numpy()
        out = self.unnormalize(a)
        out[..., -1] = np.where(out[..., -1] > 0, 1.0, -1.0)
        return out
