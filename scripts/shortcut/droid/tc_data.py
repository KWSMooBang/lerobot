"""DROID frames for transcoder training / evaluation (T063): frame table, openpi idle filter, policy batches.

Frame pool: successful episodes with at least one instruction, frames inside openpi's non-idle ranges
(examples/droid/compute_droid_nonidle_ranges.py: a frame is idle when every joint velocity changes by < 1e-3
from the previous step; idle runs ≥ 7 are removed, kept runs < 16 are removed, the last 10 frames of each kept
run are dropped). Per frame (deterministic in the frame's global index and seed):
- camera: exterior_1_left or exterior_2_left (`ext2_frac`), both are training cameras of pi05_droid;
- instruction: one of the episode's non-empty language_instruction{,_2,_3} (openpi samples one per example).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import droid_common as dc  # noqa: E402

MIN_IDLE, MIN_NON_IDLE, DROP_LAST = 7, 16, 10


def nonidle_mask(jv: np.ndarray) -> np.ndarray:
    """(T, 7) joint velocities → bool (T,) keep mask, as openpi compute_droid_nonidle_ranges.py."""
    T = len(jv)
    idle = np.concatenate([[False], np.all(np.abs(jv[1:] - jv[:-1]) < 1e-3, axis=1)])
    d = np.diff(np.concatenate([[False], idle, [False]]).astype(int))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    keep = np.ones(T, bool)
    for a, b in zip(s, e, strict=True):
        if b - a >= MIN_IDLE:
            keep[a:b] = False
    d = np.diff(np.concatenate([[False], keep, [False]]).astype(int))
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    out = np.zeros(T, bool)
    for a, b in zip(s, e, strict=True):
        if b - a >= MIN_NON_IDLE:
            out[a : b - DROP_LAST] = True
    return out


def frame_table(root: str = dc.DROID_ROOT, ep_range: tuple[int, int] | None = None) -> tuple[Any, dict[int, dict[str, Any]]]:
    """(frames DataFrame [episode_index, frame_index, nonidle], episode info {ep: building, success, instrs})
    for the downloaded episodes whose videos are all on disk (ep_range: only episodes a..b, skips other files)."""
    import pandas as pd
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    ok = dc.episodes_with_videos(root)
    if ep_range:
        ok = {e for e in ok if ep_range[0] <= e <= ep_range[1]}
    frames, info = [], {}
    for f in sorted(Path(root, "data").rglob("*.parquet")):
        if ep_range and not np.isin(pq.read_table(f, columns=["episode_index"])["episode_index"].to_numpy(),
                                    list(ok)).any():
            continue
        t = pq.read_table(
            f,
            columns=["episode_index", "frame_index", "action.joint_velocity", *dc.INSTR_KEYS, "building",
                     "is_episode_successful"],
        )
        ep = t["episode_index"].to_numpy()
        keep = np.isin(ep, list(ok))
        if not keep.any():
            continue
        jv = pc.list_flatten(t["action.joint_velocity"]).to_numpy().reshape(-1, 7)
        fr = t["frame_index"].to_numpy()
        firsts = np.r_[0, np.where(np.diff(ep) != 0)[0] + 1, len(ep)]
        for a, b in zip(firsts[:-1], firsts[1:], strict=True):
            e = int(ep[a])
            if e not in ok:
                continue
            ins = [str(t[k][a].as_py() or "").strip() for k in dc.INSTR_KEYS]
            info[e] = {
                "building": str(t["building"][a].as_py()),
                "success": bool(t["is_episode_successful"][a].as_py()),
                "instrs": [s for s in ins if s],
            }
            frames.append(pd.DataFrame({"episode_index": e, "frame_index": fr[a:b], "nonidle": nonidle_mask(jv[a:b])}))
    return pd.concat(frames, ignore_index=True), info


def pick_frames(
    table: Any,
    info: dict,
    ep_range: tuple[int, int],
    per_ep: int,
    seed: int,
    n_eps: int = 0,
    ext2_frac: float = 0.5,
    stride: int = 0,
) -> list[tuple[int, int, str, str]]:
    """[(episode, frame, camera key 'ext1'/'ext2', instruction)] from the non-idle frames of each successful
    instructed episode in ep_range (n_eps > 0: a random subset of episodes).
    stride > 0: every `stride`-th non-idle frame from a random offset in [0, stride) (15 = 1 s = one chunk, so
    consecutive picks predict non-overlapping action chunks; episodes contribute in proportion to their length).
    stride 0: `per_ep` evenly spaced frames."""
    rng = np.random.default_rng(seed)
    eps = sorted(e for e, v in info.items() if ep_range[0] <= e <= ep_range[1] and v["success"] and v["instrs"])
    if n_eps and len(eps) > n_eps:
        eps = sorted(rng.choice(eps, n_eps, replace=False).tolist())
    sub = table[table["episode_index"].isin(eps) & table["nonidle"]]
    out = []
    for e, g in sub.groupby("episode_index", sort=True):
        fr = g["frame_index"].to_numpy()
        if stride:
            sel = fr[int(rng.integers(stride)) :: stride]
        else:
            sel = fr[np.linspace(0, len(fr) - 1, min(per_ep, len(fr))).round().astype(int)]
        for f in sel:
            cam = "ext2" if rng.random() < ext2_frac else "ext1"
            ins = info[e]["instrs"][rng.integers(len(info[e]["instrs"]))]
            out.append((int(e), int(f), cam, ins))
    return out


class DroidFrames:
    """torch Dataset over picked frames → policy_input dicts (letterboxed 224² images, state, instruction)."""

    def __init__(self, ds: Any, picks: list[tuple[int, int, str, str]]):
        self.ds, self.picks = ds, picks
        ep = np.asarray(ds.hf_dataset["episode_index"])
        fr = np.asarray(ds.hf_dataset["frame_index"])
        pos = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ep, fr, strict=True))}
        self.pos = [pos[(e, f)] for e, f, _c, _i in picks]

    def __len__(self) -> int:
        return len(self.picks)

    def __getitem__(self, i: int) -> dict[str, Any]:
        _e, _f, cam, ins = self.picks[i]
        it = self.ds[self.pos[i]]
        return dc.policy_input(
            dc.to_uint8_hwc(it[dc.DS_CAMS[cam]]),
            dc.to_uint8_hwc(it[dc.DS_CAMS["wrist"]]),
            it["observation.state"].numpy().astype(np.float32),
            ins,
        )
