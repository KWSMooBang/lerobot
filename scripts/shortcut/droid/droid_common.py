"""openpi π0.5-DROID (lerobot/pi05_droid) on DROID dataset frames: loader and frame helpers (T060).

The input contract is the one T017 (commit e4b9769f, scripts/shortcut/serve/external/droid/contract.py) checked
against openpi 215abfb (policies/droid_policy.py, transforms.py, models/tokenizer.py, training/config.py):

  openpi DROID                                       here
  observation/exterior_image_1_left → base_0_rgb     dataset observation.images.exterior_1_left (or _2_left)
  observation/wrist_image_left → left_wrist_0_rgb    dataset observation.images.wrist_left
  right_wrist_0_rgb = zeros, mask False              key absent → lerobot pi05 pads −1 (= zeros·2−1), mask False
  resize_with_pad(img, 224, 224) (PIL, uint8)        same function here, before the policy (policy sees 224²)
  state = joint_position (7) + gripper_position (1)  dataset observation.state (8, same order)
  quantile Normalize, 8-D stats, ε 1e-6              lerobot QUANTILES with q99 + 1e-6 (same arithmetic)
  prompt "Task: …, State: <8 bins>;\\nAction: "       Pi05PrepareStateTokenizerProcessorStep on the 8-D state
  Unnormalize, actions[..., :8]                      lerobot QUANTILES on 8-D action (output feature (8,))

Ground truth for a frame t: action.joint_velocity (7) + action.gripper_position (1) at t … t+14 (the `action`
column is absolute joint position, not what the model predicts). Never use the dataset's stats.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
if str(SHORTCUT) not in sys.path:
    sys.path.insert(0, str(SHORTCUT))

CKPT_REPO = "lerobot/pi05_droid"
CKPT_SHA = "72824c0a93f00ce5bb8bedb7feb58953ba1da364"
NORM_STATS = HERE / "norm_stats.json"  # gs://openpi-assets/checkpoints/pi05_droid/assets/droid/norm_stats.json
NORM_STATS_SHA256 = "403b3a22f897e9ae5dd617966a3c8f7d1835ac79dfd5a8993179514be26a3b8b"  # without trailing \n
DROID_REPO = "lerobot/droid_1.0.1"
DROID_ROOT = os.environ.get("SC_DROID_ROOT", "/data0/woosung/datasets/VLA-shortcut-exps/droid/droid_1.0.1")
OUT_ROOT = Path("/outputs/VLA-shortcut-exps/analysis/droid")
DIM = 8  # joint (7) + gripper (1), state and action
CHUNK = 15
OPENPI_EPS = 1e-6
HW = (224, 224)
BASE = "observation.images.base_0_rgb"
WRIST = "observation.images.left_wrist_0_rgb"
EMPTY = "observation.images.right_wrist_0_rgb"
DS_CAMS = {
    "ext1": "observation.images.exterior_1_left",
    "ext2": "observation.images.exterior_2_left",
    "wrist": "observation.images.wrist_left",
}
INSTR_KEYS = ("language_instruction", "language_instruction_2", "language_instruction_3")
GRIPPER_THRESHOLD = 0.5


# ---------------------------------------------------------------- stats


def load_openpi_stats() -> dict[str, dict[str, np.ndarray]]:
    raw_bytes = NORM_STATS.read_bytes()
    sha = hashlib.sha256(raw_bytes.rstrip(b"\n")).hexdigest()
    if sha != NORM_STATS_SHA256:
        raise ValueError(f"{NORM_STATS}: sha256 {sha} != {NORM_STATS_SHA256}")
    raw = json.loads(raw_bytes)["norm_stats"]
    return {k: {s: np.asarray(v, np.float64) for s, v in raw[k].items()} for k in ("state", "actions")}


def lerobot_stats() -> dict[str, dict[str, np.ndarray]]:
    """lerobot QUANTILES y = 2(x−q01)/(q99'−q01) − 1 equals openpi (x−q01)/(q99−q01+ε)·2 − 1 with q99' = q99+ε."""
    op = load_openpi_stats()
    out = {}
    for ours, theirs in (("observation.state", "state"), ("action", "actions")):
        s = op[theirs]
        out[ours] = {
            "q01": s["q01"][:DIM].astype(np.float32),
            "q99": (s["q99"][:DIM] + OPENPI_EPS).astype(np.float32),
            "mean": s["mean"][:DIM].astype(np.float32),
            "std": s["std"][:DIM].astype(np.float32),
        }
    return out


def openpi_normalize(x: np.ndarray, key: str) -> np.ndarray:
    s = load_openpi_stats()[key]
    q01, q99 = s["q01"][:DIM], s["q99"][:DIM]
    return (x - q01) / (q99 - q01 + OPENPI_EPS) * 2.0 - 1.0


# ---------------------------------------------------------------- images


def resize_with_pad(image: np.ndarray, height: int = HW[0], width: int = HW[1]) -> np.ndarray:
    """openpi_client.image_tools.resize_with_pad for one uint8 HWC image (PIL bilinear, black pad, centered)."""
    if image.shape[-3:-1] == (height, width):
        return image
    im = Image.fromarray(image)
    cur_w, cur_h = im.size
    ratio = max(cur_w / width, cur_h / height)
    new_h, new_w = int(cur_h / ratio), int(cur_w / ratio)
    resized = im.resize((new_w, new_h), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - new_w) / 2)), max(0, int((height - new_h) / 2))))
    return np.asarray(canvas)


def to_uint8_hwc(img: Any) -> np.ndarray:
    """Dataset image (float [0,1] CHW tensor) → uint8 HWC (as the dataset's decoded video frame)."""
    a = img.numpy() if hasattr(img, "numpy") else np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    if a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    return np.ascontiguousarray(a)


# ---------------------------------------------------------------- policy


def resolve_ckpt(ckpt: str) -> str:
    """Hub id → local snapshot dir of the pinned revision (the cache has no refs/main; PI05Policy.from_pretrained
    does not pass `revision` to its weight lookup and silently returns random weights when it fails)."""
    if Path(ckpt).is_dir():
        return ckpt
    from huggingface_hub import snapshot_download

    return snapshot_download(ckpt, revision=CKPT_SHA if ckpt == CKPT_REPO else None, local_files_only=True)


def check_weights_loaded(policy: Any, ckpt_dir: str) -> None:
    """Fail unless a few tensors equal the checkpoint's (guards against the silent random-init fallback)."""
    import torch
    from safetensors import safe_open

    sd = dict(policy.named_parameters())
    with safe_open(str(Path(ckpt_dir) / "model.safetensors"), framework="pt") as f:
        keys = [k for k in f.keys() if k in sd]
        if len(keys) < 0.9 * len(sd):
            raise RuntimeError(f"only {len(keys)}/{len(sd)} parameter names in the checkpoint")
        for k in (keys[0], keys[len(keys) // 2], keys[-1]):
            ref = f.get_tensor(k).to(sd[k].dtype)
            if not torch.equal(ref, sd[k].detach().cpu()):
                raise RuntimeError(f"weights not loaded: {k} differs from {ckpt_dir}")


def load_policy_droid(device: str = "cuda", dtype: str = "bf16", ckpt: str = CKPT_REPO) -> tuple:
    """lerobot PI05Policy with pi05_droid weights + DROID pre/post. Returns (policy, pre, post, meta).

    Config changed only in feature shapes (images base/left_wrist/right_wrist(missing), state (8,), action (8,))
    and dtype. Normalizer stats = openpi's (the checkpoint ships none). SC_TC_REPLACE hook as
    common.load_policy."""
    import torch

    import lerobot.policies  # noqa: F401
    from common import load_tokenizer
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        NormalizerProcessorStep,
        RenameObservationsProcessorStep,
        TokenizerProcessorStep,
        UnnormalizerProcessorStep,
    )
    from lerobot.processor.factory import make_policy_processor_pipelines
    from lerobot.utils.constants import ACTION, OBS_STATE

    ckpt_dir = resolve_ckpt(ckpt)
    cfg = PreTrainedConfig.from_pretrained(ckpt_dir)
    if cfg.type != "pi05":
        raise SystemExit(f"{ckpt}: type {cfg.type}, expected pi05")
    img = PolicyFeature(type=FeatureType.VISUAL, shape=(3, *HW))
    cfg.input_features = {
        BASE: img,
        WRIST: img,
        EMPTY: img,
        OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(DIM,)),
    }
    cfg.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(DIM,))}
    cfg.device = device
    cfg.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    cfg.pretrained_path = Path(ckpt_dir)
    policy = PI05Policy.from_pretrained(ckpt_dir, config=cfg)
    check_weights_loaded(policy, ckpt_dir)
    policy.eval()
    meta: dict[str, Any] = {
        "ckpt": ckpt,
        "ckpt_dir": ckpt_dir,
        "ckpt_sha": CKPT_SHA,
        "dtype": dtype,
        "chunk_size": cfg.chunk_size,
        "num_inference_steps": cfg.num_inference_steps,
        "norm_stats_sha256": NORM_STATS_SHA256,
        "param_dtype": str(next(policy.parameters()).dtype),
    }
    if spec := os.environ.get("SC_TC_REPLACE"):
        sys.path.insert(0, str(SHORTCUT / "circuit"))
        import tc_hooks

        meta.update(tc_hooks.from_env(policy, spec))
    stats = lerobot_stats()
    feats = {OBS_STATE: cfg.input_features[OBS_STATE], ACTION: cfg.output_features[ACTION]}
    norm_map = cfg.normalization_mapping
    pre, post = make_policy_processor_pipelines(
        input_steps=[
            RenameObservationsProcessorStep(rename_map={}),
            AddBatchDimensionProcessorStep(),
            NormalizerProcessorStep(features=feats, norm_map=norm_map, stats=stats),
            Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim),
            TokenizerProcessorStep(
                tokenizer=load_tokenizer(),
                max_length=cfg.tokenizer_max_length,
                padding_side="right",
                padding="max_length",
            ),
            DeviceProcessorStep(device=device),
        ],
        output_steps=[
            UnnormalizerProcessorStep(features={ACTION: feats[ACTION]}, norm_map=norm_map, stats=stats),
            DeviceProcessorStep(device="cpu"),
        ],
    )
    del torch
    return policy, pre, post, meta


def policy_input(base: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str) -> dict[str, Any]:
    """uint8 HWC images (any size; letterboxed to 224 here) + 8-D state + prompt → batch before `pre`."""
    import torch

    out: dict[str, Any] = {}
    for key, im in ((BASE, base), (WRIST, wrist)):
        im224 = resize_with_pad(np.asarray(im))
        out[key] = torch.from_numpy(im224.copy()).permute(2, 0, 1).float() / 255.0
    out["observation.state"] = torch.from_numpy(np.asarray(state, np.float32).reshape(DIM))
    out["task"] = str(prompt)
    return out


def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch of policy_input dicts → one batch (pre's AddBatch is a no-op on already-batched tensors)."""
    import torch

    out: dict[str, Any] = {k: torch.stack([it[k] for it in items]) for k in (BASE, WRIST, "observation.state")}
    out["task"] = [it["task"] for it in items]
    return out


def predict(policy: Any, pre: Any, post: Any, batch: dict[str, Any], noise: Any = None) -> np.ndarray:
    """Unnormalized (B, 15, 8) chunk. noise: (B, 15, 32) float32 or None."""
    import torch

    b = pre(batch)
    with torch.inference_mode():
        a = policy.predict_action_chunk(b, noise=noise)
    return post(a).float().numpy()


def noise_for(seed: int, n: int = 1) -> np.ndarray:
    """(n, 15, 32) standard normal float32, deterministic per seed (shared by lerobot and JAX runs)."""
    return np.random.default_rng(seed).standard_normal((n, CHUNK, 32)).astype(np.float32)


# ---------------------------------------------------------------- dataset


def episode_frames(root: str = DROID_ROOT, ep_range: tuple[int, int] | None = None) -> Any:
    """Per-frame table (no video) of the downloaded data files: episode, frame, state, GT action, instructions,
    building, success. pandas DataFrame. ep_range: only episodes a..b (other data files are skipped)."""
    import pandas as pd
    import pyarrow.parquet as pq

    files = sorted(Path(root, "data").rglob("*.parquet"))
    cols = [
        "episode_index",
        "frame_index",
        "index",
        "observation.state",
        "action.joint_velocity",
        "action.gripper_position",
        *INSTR_KEYS,
        "building",
        "is_episode_successful",
    ]
    if ep_range:
        def hit(f: Path) -> bool:
            e = pq.read_table(f, columns=["episode_index"])["episode_index"].to_numpy()
            return bool(((e >= ep_range[0]) & (e <= ep_range[1])).any())

        files = [f for f in files if hit(f)]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    ok = episodes_with_videos(root)
    if ep_range:
        ok = {e for e in ok if ep_range[0] <= e <= ep_range[1]}
    return df[df["episode_index"].isin(ok)].reset_index(drop=True)


def episodes_with_videos(root: str = DROID_ROOT) -> set[int]:
    """Episodes whose data file and every camera's video file are on disk (a data parquet holds ≈1,100
    episodes, a video file 330–510, so the data files cover more episodes than the downloaded videos)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(DROID_REPO, root=root)
    r = Path(root)
    exists: dict[str, bool] = {}
    ok = set()
    for e in range(meta.total_episodes):
        paths = [str(meta.get_data_file_path(e))] + [str(meta.get_video_file_path(e, k)) for k in meta.video_keys]
        for q in paths:
            if q not in exists:
                exists[q] = (r / q).exists()
        if all(exists[q] for q in paths):
            ok.add(e)
    return ok


def gt_chunk(ep: Any, t: int) -> np.ndarray:
    """(15, 8) GT joint velocity + gripper position for frames t … t+14 of one episode's rows (pad with last)."""
    jv = np.stack(ep["action.joint_velocity"].to_numpy())
    gp = np.stack(ep["action.gripper_position"].to_numpy()).reshape(-1, 1)
    a = np.concatenate([jv, gp], 1).astype(np.float32)
    idx = np.minimum(np.arange(t, t + CHUNK), len(a) - 1)
    return a[idx]
