"""T047 stage 2a (CPU): per-episode reductions of the replay cache → <cache>/agg/agg.npz.

Per episode (E) / per call (N = all calls of all episodes):
  ep_mean   (E, 10, 18, 8, 7)        type shares, mean over the episode's calls
  ep_phase  (E, 3, 10, 18, 8, 7)     the same per phase (before grasp / carrying / after release), NaN if absent
  ser       (N, 10, S, 7)            per call: type shares of SERIES (4 layer groups head-mean + 11 key heads)
  phase     (N,) int8, call (N,), ep (N,)
  ag_reg    (N, 10, M, 3)            share of the agentview attention of map m inside the gripper / object /
                                     destination disk (NaN when that point is undefined), M = AG_MAPS
  ag_area   (N, 3)                   the disk area as a fraction of the 256 patches (chance level)
  ag_share  (N, 10, M)               the map's total attention on the agentview camera
  wr_fing   (N, 10, Mw)              share of the wrist attention of map m in the finger band (rows 13–15)
  wr_share  (N, 10, Mw)
  d_obj, d_dst (N,)                  gripper–object / gripper–destination distance in patches
  crop_grip (E, 3, 10, M, 11, 11)    agentview map (normalised to sum 1 over the camera) centred on the gripper
  crop_obj  (E, 10, M, 11, 11)       … centred on the object, calls before grasp
  crop_dst  (E, 10, M, 11, 11)       … centred on the destination, carrying calls
  ph_ag     (E, 3, 10, M, 256)       mean raw agentview map per phase (all calls: index 3 → shape 4)
  ph_wr     (E, 4, 10, Mw, 256)      mean raw wrist map per phase + all calls
  xd        (N, 10, 3)               RMS distance of x̂(step k) to the final chunk, translation / rotation / gripper,
                                     over the 10 executed actions (normalised action units = dataset std)
  xd50      (N, 10, 3)               the same over all 50 actions of the chunk
  xs        (N, 10, 3)               RMS change of x̂ from step k−1 to k (k = 0: NaN)
x̂(step k) = x_k − t_k · v_k, t_k = 1 − k/10 (pi05: noise at t = 1, clean at t = 0). x̂(step 9) = the final chunk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from denoise_attn_common import (  # noqa: E402
    AG_HEADS,
    CACHE,
    COMP_DIMS,
    GROUPS,
    HEAD_LAYERS,
    KEY_HEADS,
    N_EXEC,
    NS,
    OUT,
    STEP_T,
    WR_HEADS,
    P,
    camera_matrix,
    disk_mask,
    events,
    load_steps,
    phase_of_calls,
    project,
    read_episodes,
    wrist_finger_mask,
)  # fmt: skip

RADIUS = 1.5  # patches
WIN = 5  # crop half-width in patches


def _maps(img: np.ndarray, img_head: np.ndarray, cam: int, heads: list[tuple[int, int]]) -> np.ndarray:
    """(C, 10, M, 256) f32: layer-group head means + key heads of one camera."""
    sl = slice(cam * 256, (cam + 1) * 256)
    out = [img[:, :, lo:hi, sl].astype(np.float32).mean(2) for _, lo, hi in GROUPS]
    out += [img_head[:, :, HEAD_LAYERS.index(L), h, sl].astype(np.float32) for L, h in heads]
    return np.stack(out, 2)


def _crop(maps: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """maps (n, 10, M, 256) normalised, centre (n, 2) pixel rc → (n, 10, M, 2W+1, 2W+1) with NaN outside."""
    g = maps.reshape(*maps.shape[:3], P, P)
    pad = np.full((*maps.shape[:3], P + 2 * WIN, P + 2 * WIN), np.nan, np.float32)
    pad[..., WIN : WIN + P, WIN : WIN + P] = g
    out = np.full((*maps.shape[:3], 2 * WIN + 1, 2 * WIN + 1), np.nan, np.float32)
    for i, (r, c) in enumerate(np.floor(centre / (360 / P)).astype(int)):
        if 0 <= r < P and 0 <= c < P:  # window [r−W, r+W] in grid coords = [r, r+2W] in padded coords
            out[i] = pad[i][..., r : r + 2 * WIN + 1, c : c + 2 * WIN + 1]
    return out


def _nanmean0(x: np.ndarray, shape: tuple) -> np.ndarray:
    if len(x) == 0:
        return np.full(shape, np.nan, np.float32)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, 0).astype(np.float32)


def agg_one(r: dict[str, str]) -> dict[str, Any]:
    z = np.load(r["cache_path"])
    mass = z["mass"].astype(np.float32)  # (C, 10, 18, 8, 7)
    img, img_head = z["img"], z["img_head"]
    C = len(mass)  # noqa: N806
    ph = phase_of_calls(r, C)
    res: dict[str, Any] = {"C": C, "phase": ph}
    res["ep_mean"] = mass.mean(0)
    res["ep_phase"] = np.stack([mass[ph == p].mean(0) if (ph == p).any() else np.full(mass.shape[1:], np.nan, np.float32) for p in range(3)])  # fmt: skip
    ser = [mass[:, :, lo:hi].mean((2, 3)) for _, lo, hi in GROUPS] + [
        mass[:, :, L, h] for L, h, _ in KEY_HEADS
    ]
    res["ser"] = np.stack(ser, 2).astype(np.float32)

    # ---- image maps, regions
    ag = _maps(img, img_head, 0, AG_HEADS)
    wr = _maps(img, img_head, 1, WR_HEADS)
    ag_share, wr_share = ag.sum(-1), wr.sum(-1)
    agn = ag / np.maximum(ag_share[..., None], 1e-12)
    wrn = wr / np.maximum(wr_share[..., None], 1e-12)
    st = load_steps(r)
    E = st["eef_pos"].astype(np.float64)  # noqa: N806
    with np.load(r["obs_path"]) as o:
        t = o["t"]
    ti = np.minimum(t, len(E) - 1)
    Pm = camera_matrix(r)  # noqa: N806
    grip = project(Pm, E[ti])  # (C, 2)
    g, rl = events(r)
    obj = project(Pm, E[ti[g]]) if g is not None else None
    dst = project(Pm, E[ti[rl]]) if rl is not None else None
    reg = np.full((C, NS, ag.shape[2], 3), np.nan, np.float32)
    area = np.full((C, 3), np.nan, np.float32)
    for c in range(C):
        for j, pt in enumerate((grip[c], obj, dst)):
            if pt is None:
                continue
            m = disk_mask(pt, RADIUS)
            area[c, j] = m.mean()
            reg[c, :, :, j] = agn[c][..., m].sum(-1)
    res.update(
        ag_reg=reg, ag_area=area, ag_share=ag_share.astype(np.float32), wr_share=wr_share.astype(np.float32)
    )
    res["wr_fing"] = wrn[..., wrist_finger_mask()].sum(-1).astype(np.float32)
    s = 360 / P
    res["d_obj"] = np.linalg.norm(grip - obj, axis=1) / s if obj is not None else np.full(C, np.nan)
    res["d_dst"] = np.linalg.norm(grip - dst, axis=1) / s if dst is not None else np.full(C, np.nan)
    M = ag.shape[2]  # noqa: N806
    cshape = (NS, M, 2 * WIN + 1, 2 * WIN + 1)
    cg = _crop(agn, grip)
    res["crop_grip"] = np.stack([_nanmean0(cg[ph == p], cshape) for p in range(3)] + [_nanmean0(cg, cshape)])
    pre = np.where(ph == 0)[0]
    res["crop_obj"] = _nanmean0(_crop(agn[pre], np.repeat(obj[None], len(pre), 0)), cshape) if obj is not None and len(pre) else np.full(cshape, np.nan, np.float32)  # fmt: skip
    car = np.where(ph == 1)[0]
    res["crop_dst"] = _nanmean0(_crop(agn[car], np.repeat(dst[None], len(car), 0)), cshape) if dst is not None and len(car) else np.full(cshape, np.nan, np.float32)  # fmt: skip
    sel = [ph == p for p in range(3)] + [np.ones(C, bool)]
    res["ph_ag"] = np.stack([_nanmean0(ag[s_], ag.shape[1:]) for s_ in sel]).astype(np.float16)
    res["ph_wr"] = np.stack([_nanmean0(wr[s_], wr.shape[1:]) for s_ in sel]).astype(np.float16)

    # ---- denoising path of the action chunk (T028 rich_acts)
    with np.load(r["rich_path"]) as rz:
        dx, dv = rz["den_x"].astype(np.float64), rz["den_v"].astype(np.float64)
    tk = np.asarray(STEP_T)[None, :, None, None]
    xhat = dx[:, :NS] - tk * dv  # (C, 10, 50, 32)
    fin = dx[:, NS][:, None]
    out = []
    for horizon in (N_EXEC, xhat.shape[2]):
        dd = xhat[:, :, :horizon] - fin[:, :, :horizon]
        out.append(np.stack([np.sqrt((dd[..., sl] ** 2).mean((2, 3))) for sl in COMP_DIMS], -1))
    res["xd"], res["xd50"] = out[0].astype(np.float32), out[1].astype(np.float32)
    ch = np.full((C, NS, 3), np.nan)
    dd = xhat[:, 1:, :N_EXEC] - xhat[:, :-1, :N_EXEC]
    ch[:, 1:] = np.stack([np.sqrt((dd[..., sl] ** 2).mean((2, 3))) for sl in COMP_DIMS], -1)
    res["xs"] = ch.astype(np.float32)
    res["xhat9_vs_final"] = float(np.abs(xhat[:, -1] - dx[:, NS]).max())
    return res


PER_CALL = [
    "ser",
    "phase",
    "ag_reg",
    "ag_area",
    "ag_share",
    "wr_fing",
    "wr_share",
    "d_obj",
    "d_dst",
    "xd",
    "xd50",
    "xs",
]
PER_EP = ["ep_mean", "ep_phase", "crop_grip", "crop_obj", "crop_dst", "ph_ag", "ph_wr"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = read_episodes(OUT)
    if a.limit:
        rows = [r for r in rows if Path(r["cache_path"]).exists()][: a.limit]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(agg_one, rows, chunksize=2))
    out: dict[str, np.ndarray] = {}
    for k in PER_CALL:
        out[k] = np.concatenate([x[k] for x in res])
    for k in PER_EP:
        out[k] = np.stack([x[k] for x in res])
    out["ep"] = np.concatenate([np.full(x["C"], i, np.int32) for i, x in enumerate(res)])
    out["call"] = np.concatenate([np.arange(x["C"], dtype=np.int16) for x in res])
    out["dirs"] = np.array([r["dir"] for r in rows])
    d = CACHE / "agg"
    d.mkdir(parents=True, exist_ok=True)
    name = "agg.npz" if not a.limit else "agg_test.npz"
    np.savez(d / name, **out)
    info = {"episodes": len(rows), "calls": int(len(out["ep"])), "sec": round(time.time() - t0, 1),
            "xhat9_vs_final_max": max(x["xhat9_vs_final"] for x in res)}  # fmt: skip
    (d / (name + ".json")).write_text(json.dumps(info, indent=1))
    print(info, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
