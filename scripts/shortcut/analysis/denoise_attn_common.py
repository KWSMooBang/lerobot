"""T047 shared definitions: episodes, events/phases, key heads, sim projections (gripper / object / destination)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np

OUT = Path("/outputs/VLA-shortcut-exps/experiments/denoise_attention")
CACHE = Path("/data0/woosung/datasets/VLA-shortcut-exps/cache/t047_denoise_attn")
RENDER = Path("/outputs/VLA-shortcut-exps/data/hf_libero_viz_cache/render")  # T008: agentview P per task
SUITE_DIR = {
    "goal": "libero_goal",
    "spatial": "libero_spatial",
    "object": "libero_object",
    "long": "libero_10",
}
SUITES = ["goal", "spatial", "object", "long"]
TYPES = ["agentview", "wrist", "BOS", "instruction", "state", "template", "action"]
NL, NH, NS, P = 18, 8, 10, 16
HEAD_LAYERS = (0, 2, 3, 4, 7, 8, 13, 14)
STEP_T = [1 - k / NS for k in range(NS)]  # flow time of step k: velocity evaluated at t = 1 - k/10
GROUPS = [("L0–5", 0, 6), ("L6–11", 6, 12), ("L12–17", 12, 18), ("all L", 0, 18)]
# key heads (T038 roles): (layer, head, main type)
KEY_HEADS = [
    (16, 3, "instruction"),
    (3, 0, "agentview"), (4, 0, "agentview"), (7, 7, "agentview"), (8, 7, "agentview"),
    (0, 6, "wrist"), (2, 7, "wrist"), (13, 3, "wrist"), (14, 1, "wrist"),
    (6, 2, "state"), (11, 0, "template"),
]  # fmt: skip
SERIES = [g[0] for g in GROUPS] + [f"L{L}H{h}" for L, h, _ in KEY_HEADS]
AG_HEADS = [(L, h) for L, h, t in KEY_HEADS if t == "agentview"]
WR_HEADS = [(L, h) for L, h, t in KEY_HEADS if t == "wrist"]
# image maps: 4 layer groups (head mean) + 4 key heads of that camera
AG_MAPS = [g[0] for g in GROUPS] + [f"L{L}H{h}" for L, h in AG_HEADS]
WR_MAPS = [g[0] for g in GROUPS] + [f"L{L}H{h}" for L, h in WR_HEADS]
PHASES = ["before grasp", "carrying", "after release"]
REGIONS = ["gripper", "object", "destination"]
COMP = ["translation", "rotation", "gripper"]
COMP_DIMS = [slice(0, 3), slice(3, 6), slice(6, 7)]
N_EXEC = 10  # executed actions per call
SUITE_COLOR = {"goal": "#2a6fdb", "spatial": "#e07a1f", "object": "#2f9e57", "long": "#b03a8c"}
OUT_COLOR = {"new": "#2a9d8f", "trained": "#e76f51", "nothing": "#8d99ae", "train10": "#264653"}
PHASE_COLOR = {"before grasp": "#3b75af", "carrying": "#d4862a", "after release": "#5b9e4d"}


def read_episodes(out: Path = OUT) -> list[dict[str, str]]:
    with open(out / "episodes.csv", newline="") as f:
        return list(csv.DictReader(f))


def _int(x: str) -> int | None:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def events(r: dict[str, str]) -> tuple[int | None, int | None]:
    g, rl = _int(r["grasp_call"]), _int(r["release_call"])
    if g is not None and rl is not None and rl <= g:
        rl = None
    return g, rl


def phase_of_calls(r: dict[str, str], C: int) -> np.ndarray:  # noqa: N803
    """0 before grasp, 1 carrying (grasp ≤ c < release), 2 after release; −1 when the episode has no grasp event.
    Without a release event every call from the grasp on counts as carrying."""
    g, rl = events(r)
    ph = np.full(C, -1, np.int8)
    if g is None:
        return ph
    c = np.arange(C)
    ph[c < g] = 0
    ph[(c >= g) & (c < (rl if rl is not None else C))] = 1
    if rl is not None:
        ph[c >= rl] = 2
    return ph


def key_calls(r: dict[str, str], C: int) -> list[tuple[int, str]]:  # noqa: N803
    g, rl = events(r)
    if g is not None and rl is not None:
        ks = [
            (0, "start"),
            (max(g - 2, 0), "before grasp"),
            (g, "grasp"),
            ((g + rl) // 2, "carry"),
            (rl, "release"),
        ]
    elif g is not None:
        ks = [
            (0, "start"),
            (max(g - 2, 0), "before grasp"),
            (g, "grasp"),
            (min(g + 3, C - 1), "carry"),
            (C - 1, "last"),
        ]
    else:
        ks = [(0, "start"), (C // 4, "q25"), (C // 2, "q50"), (3 * C // 4, "q75"), (C - 1, "last")]
    return [(min(max(c, 0), C - 1), k) for c, k in ks]


def task_index(r: dict[str, str]) -> int:
    """LIBERO task index of the scene (cand31: the base task), from the steps path .../<suite>/taskNN/..."""
    m = re.search(r"/task(\d+)/", r["steps_path"])
    if not m:
        raise ValueError(r["steps_path"])
    return int(m.group(1))


def camera_matrix(r: dict[str, str]) -> np.ndarray:
    with np.load(RENDER / f"{SUITE_DIR[r['suite']]}_t{task_index(r)}.npz") as z:
        return z["P"].astype(np.float64)


def project(Pm: np.ndarray, xyz: np.ndarray, hw: int = 360) -> np.ndarray:  # noqa: N803
    """World points (..., 3) → (row, col) pixels of the stored hw × hw agentview frame.

    P is robosuite camera_utils' world → pixel matrix (256 × 256); its pixel frame is the raw render flipped
    vertically, and the stored frames are the raw render flipped 180°, so only the column flips. Checked by eye on
    5 scenes × 3 calls (gripper marker on the gripper; README)."""
    x = np.concatenate([xyz, np.ones((*xyz.shape[:-1], 1))], -1) @ Pm.T
    uv = x[..., :2] / x[..., 2:3]  # (col, row)
    rc = uv[..., ::-1] * (hw / 256)
    rc[..., 1] = (hw - 1) - rc[..., 1]
    return rc


WRIST_FINGER_ROWS = (13, 16)  # patch rows of the wrist frame where the gripper fingers sit (bottom band)


def wrist_finger_mask() -> np.ndarray:
    m = np.zeros((P, P), bool)
    m[WRIST_FINGER_ROWS[0] : WRIST_FINGER_ROWS[1]] = True
    return m.reshape(-1)


def disk_mask(rc: np.ndarray, radius: float, hw: int = 360) -> np.ndarray:
    """(256,) bool: SigLIP patches (16 × 16 over the frame) whose centre lies within radius (patches) of rc."""
    s = hw / P
    cen = (np.arange(P) + 0.5) * s
    rr, cc = np.meshgrid(cen, cen, indexing="ij")
    d = np.hypot(rr - rc[0], cc - rc[1]) / s
    return (d <= radius).reshape(-1)


def ci95(
    x: np.ndarray, axis: int = 0, n_boot: int = 1000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and bootstrap 95 % interval over `axis` (episodes), ignoring NaN rows."""
    x = np.moveaxis(np.asarray(x, np.float64), axis, 0)
    ok = ~np.isnan(x).reshape(len(x), -1).any(1)
    x = x[ok]
    m = x.mean(0) if len(x) else np.full(x.shape[1:], np.nan)
    if len(x) < 2:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    bs = np.stack([x[i].mean(0) for i in idx])
    return m, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)


def load_steps(r: dict[str, str]) -> dict[str, Any]:
    with np.load(r["steps_path"], allow_pickle=False) as z:
        return {k: z[k] for k in ("eef_pos", "grasped")}
