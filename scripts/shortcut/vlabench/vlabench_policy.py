"""VLABench/pi05-primitive-10task (converted to openpi-PyTorch by vlabench_convert.py) as a lerobot PI05Policy,
with the inputs and outputs the VLABench openpi fork (Shiduo-zh/openpi@pi05) gives it (T089).

Checkpoint facts (train config `pi05_ft_vlabench_primitive`, src/openpi/training/config.py of the fork):
  * pi05, action_horizon 10, action_dim 32 (first 7 used), max_token_len 200, 10 denoising steps, 30k steps
    (batch 32) on vlabench/vlabench_ft_primitive (5000 episodes, the 10 primitive tasks).
  * discrete_state_input=False: the state is not a model input; the prompt is the openpi pi0 format
    <bos> + cleaned instruction ("_" -> " ") + "\n".
  * three real cameras (examples/vlabench/eval.py: `second_image, _, image, wrist = obs["rgb"]`):
    base_0_rgb = image (camera 2), left_wrist_0_rgb = second_image (camera 0), right_wrist_0_rgb = wrist
    (camera 3); all rendered 480x480 and resized to 224 by openpi_client.image_tools.resize_with_pad (PIL
    bilinear on uint8) inside the policy server. Here: image / image2 / image3 in that slot order, no empty camera.
  * state = (ee pos - [0, -0.4, 0.78], euler(ee quat), gripper) (7-d); actions are deltas on the first 6 dims
    (DeltaActions(make_bool_mask(6, -1))): absolute = unnormalized + state[:6], gripper absolute.
  * normalization: quantile (pi05): a = (x + 1) / 2 * (q99 - q01 + 1e-6) + q01.
  * client (eval.py Pi0.predict): replan every 5 steps of the 10-step chunk; target pos = a[:3] + robot_frame,
    target euler = a[3:6], gripper open (0.04, 0.04) if a[6] >= 0.1 else closed (0, 0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path("/data0/woosung/vlabench_pi05")
CKPTS = {"primitive": ROOT / "torch"}
NORM = next((p for p in (ROOT / "ckpt/assets/vlabench/vlabench_ft_primitive/norm_stats.json",
                         ROOT / "torch/assets/vlabench/vlabench_ft_primitive/norm_stats.json") if p.exists()),
            ROOT / "torch/assets/vlabench/vlabench_ft_primitive/norm_stats.json")  # the JAX ckpt dir may be gone
CHUNK = 10
REPLAN = 5
ACTION_DIM = 7
IMAGE_KEYS = ("observation.images.image", "observation.images.image2", "observation.images.image3")
STATE_OFFSET = np.array([0.0, -0.4, 0.78])


def norm_stats(path: Path = NORM) -> dict[str, np.ndarray]:
    a = json.loads(path.read_text())["norm_stats"]["actions"]
    return {k: np.asarray(a[k], dtype=np.float64) for k in ("q01", "q99", "mean", "std")}


def make_config(device: str) -> Any:
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.configuration_pi05 import PI05Config

    feats = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)) for k in IMAGE_KEYS}
    feats["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
    return PI05Config(
        dtype=torch.bfloat16,
        chunk_size=CHUNK,
        n_action_steps=REPLAN,
        empty_cameras=0,
        tokenizer_max_length=200,
        num_inference_steps=10,
        device=device,
        input_features=feats,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
    )


def load_policy(ckpt: str = "primitive", device: str = "cuda", dtype: str = "bf16",
                cfg: Any = None) -> tuple[Any, dict[str, Any]]:
    """PI05Policy with the converted weights (strict: every key mapped, nothing left over). `cfg` (T090): another
    PI05Config for the same weights layout (e.g. the LIBERO features of openpi_libero.make_config)."""
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from safetensors.torch import load_file

    path = Path(CKPTS.get(ckpt, ckpt))
    cfg = cfg if cfg is not None else make_config(device)
    if dtype == "fp32":
        cfg.dtype = torch.float32
    policy = PI05Policy(cfg)
    sd = policy._convert_openpi_state_dict(load_file(str(path / "model.safetensors")))
    own_sd = policy.state_dict()
    own = set(own_sd)
    # the expert's lm_head is never called (actions come from action_out_proj) and the JAX params have no such
    # head; zero it so the module is fully determined by the file
    lm = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
    if lm in own and lm not in sd:
        sd[lm] = torch.zeros_like(own_sd[lm])
    extra = sorted(k for k in sd if k not in own)
    sd = {k: v for k, v in sd.items() if k in own}
    missing, unexpected = policy.load_state_dict(sd, strict=False)
    allowed_extra = {"model.paligemma_with_expert.gemma_expert.lm_head.weight"}
    if missing or unexpected or set(extra) - allowed_extra:
        raise RuntimeError(f"key mismatch: missing={missing[:5]} unexpected={unexpected[:5]} extra={extra[:5]}")
    policy.to(device).eval()
    return policy, {"checkpoint": str(path), "dropped_keys": extra, "dtype": dtype}


def resize_224(img: np.ndarray) -> np.ndarray:
    """openpi_client.image_tools.resize_with_pad(img, 224, 224) for one uint8 HxWx3 image (PIL bilinear)."""
    h, w = img.shape[:2]
    if (h, w) == (224, 224):
        return img
    ratio = max(w / 224, h / 224)
    rh, rw = int(h / ratio), int(w / ratio)
    im = Image.fromarray(img).resize((rw, rh), resample=Image.BILINEAR)
    out = Image.new(im.mode, (224, 224), 0)
    out.paste(im, (max(0, int((224 - rw) / 2)), max(0, int((224 - rh) / 2))))
    return np.asarray(out)


def to_tensor(img224: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img224)).permute(2, 0, 1).float() / 255.0


def prompt_ids(tokenizer: Any, text: str, max_len: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
    cleaned = text.strip().replace("_", " ").replace("\n", " ")
    ids = tokenizer(cleaned, add_special_tokens=True)["input_ids"] + tokenizer.encode("\n", add_special_tokens=False)
    ids = ids[:max_len]
    mask = [True] * len(ids) + [False] * (max_len - len(ids))
    ids = ids + [0] * (max_len - len(ids))
    return torch.tensor(ids), torch.tensor(mask)


def model_state(ee_state: np.ndarray) -> np.ndarray:
    """eval.py: (pos - offset, quaternion_to_euler(quat), gripper) from the env's ee_state (pos 3, quat 4, ..., g)."""
    from VLABench.utils.utils import quaternion_to_euler

    pos, quat, g = np.asarray(ee_state[:3], dtype=np.float64), ee_state[3:7], ee_state[-1]
    return np.concatenate([pos - STATE_OFFSET, np.asarray(quaternion_to_euler(quat)), np.reshape(g, -1)])


class VLABenchPi05:
    """three camera images (uint8, any square size) + instruction -> 10-step absolute ee chunk (7-d)."""

    def __init__(self, ckpt: str = "primitive", device: str = "cuda", dtype: str = "bf16") -> None:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from common import load_tokenizer

        self.policy, self.meta = load_policy(ckpt, device, dtype)
        self.stats = norm_stats()
        self.tokenizer = load_tokenizer()
        self.device = device
        import os

        if spec := os.environ.get("SC_GUIDE"):  # KV-masking guidance (kvmask/guide_hooks.py; same spec as LIBERO)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kvmask"))
            import guide_hooks

            self.meta.update(guide_hooks.guide_from_env(self.policy, spec))

    def batch(self, images: tuple[np.ndarray, np.ndarray, np.ndarray], text: str | list[str]) -> dict[str, torch.Tensor]:
        """images = (image, second_image, wrist) as eval.py names them (cameras 2, 0, 3)."""
        texts = [text] if isinstance(text, str) else list(text)
        ids, masks = zip(*(prompt_ids(self.tokenizer, t) for t in texts), strict=True)
        n = len(texts)
        out = {
            k: to_tensor(resize_224(im))[None].expand(n, -1, -1, -1).to(self.device)
            for k, im in zip(IMAGE_KEYS, images, strict=True)
        }
        out["observation.language.tokens"] = torch.stack(ids).to(self.device)
        out["observation.language.attention_mask"] = torch.stack(masks).to(self.device)
        return out

    def unnormalize(self, a: np.ndarray) -> np.ndarray:
        q01, q99 = self.stats["q01"][:ACTION_DIM], self.stats["q99"][:ACTION_DIM]
        return (a[..., :ACTION_DIM] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01

    @torch.no_grad()
    def raw(self, images, text, noise: torch.Tensor | None = None) -> np.ndarray:
        """normalized model output (n, 10, 7)."""
        b = self.batch(images, text)
        return self.policy.predict_action_chunk(b, noise=noise).float().cpu().numpy()[..., :ACTION_DIM]

    def act(self, images, state: np.ndarray, text, noise: torch.Tensor | None = None) -> np.ndarray:
        """(n, 10, 7) absolute actions in the state frame (pos relative to the offset, euler, gripper raw)."""
        out = self.unnormalize(self.raw(images, text, noise))
        out[..., :6] += state[:6]
        return out
