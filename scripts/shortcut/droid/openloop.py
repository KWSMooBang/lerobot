"""T061: open-loop accuracy of lerobot/pi05_droid on DROID dataset frames (+ inputs for the JAX parity check).

    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/shortcut/droid/openloop.py --gpu 0 --out <dir> \
        [--n-eps 200 --frames-per-ep 5 --seeds 4 --dtype bf16 --parity-dump 50]

Frames: successful episodes with an instruction among the downloaded ones, `frames-per-ep` evenly spaced frames
with t ≤ len − 15. Input = exterior_1_left (base) + wrist_left, observation.state, language_instruction.
For every frame `seeds` fixed noises (noise_for(seed)) → `preds` (F, S, 15, 8) unnormalized.

Metrics are in openpi's quantile-normalized action space (so joint dims are comparable; ≈ [−1, 1]):
- err: mean over chunk and joint dims of (pred − gt)² (joint 0–6), also per step;
- spread: the same between two noise seeds of the same frame (how much the policy itself varies);
- baselines: zero velocity, GT at t−1 held over the chunk;
- gripper: decision agreement (> 0.5) step 0 and over the chunk.
`--parity-dump N` writes the first N frames' exact model inputs (224² uint8 images, state, prompt, noise) and
the predictions so parity_jax.py can run openpi on the same inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import droid_common as dc  # noqa: E402


def select_frames(table, n_eps: int, per_ep: int, seed: int, ep_range: tuple[int, int] | None):
    """[(episode, t, prompt, building)] from successful episodes with an instruction."""
    eps = []
    for e, g in table.groupby("episode_index", sort=True):
        if ep_range and not (ep_range[0] <= e <= ep_range[1]):
            continue
        g = g.sort_values("frame_index")
        instr = str(g["language_instruction"].iloc[0]).strip()
        if not bool(g["is_episode_successful"].iloc[0]) or not instr or len(g) < dc.CHUNK + 5:
            continue
        eps.append((e, g, instr))
    rng = np.random.default_rng(seed)
    if len(eps) > n_eps:
        eps = [eps[i] for i in sorted(rng.choice(len(eps), n_eps, replace=False))]
    out = []
    for e, g, instr in eps:
        ts = np.linspace(0, len(g) - dc.CHUNK, per_ep + 2)[1:-1].round().astype(int)
        for t in ts:
            out.append((int(e), int(t), instr, str(g["building"].iloc[0]), g))
    return out


def norm_act(a: np.ndarray) -> np.ndarray:
    return dc.openpi_normalize(a.astype(np.float64), "actions")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--n-eps", type=int, default=200)
    ap.add_argument("--frames-per-ep", type=int, default=5)
    ap.add_argument("--ep-range", default=None, help="a-b: only these episode indices")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sel-seed", type=int, default=0)
    ap.add_argument("--parity-dump", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0, help="keep only the first N selected frames")
    ap.add_argument("--camera", default="ext1", choices=["ext1", "ext2"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch

    sys.path.insert(0, str(dc.SHORTCUT / "train"))
    from sc_train import acquire_gpu_locks, gpu_inventory

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    stack = ExitStack()
    acquire_gpu_locks(stack, [args.gpu], gpu_inventory())
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    t0 = time.time()
    ep_range = tuple(int(x) for x in args.ep_range.split("-")) if args.ep_range else None
    table = dc.episode_frames(ep_range=ep_range)
    frames = select_frames(table, args.n_eps, args.frames_per_ep, args.sel_seed, ep_range)
    if args.max_frames:
        frames = frames[: args.max_frames]
    eps_needed = sorted({f[0] for f in frames})
    ds = LeRobotDataset(dc.DROID_REPO, root=dc.DROID_ROOT, episodes=eps_needed)
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    fr_col = np.asarray(ds.hf_dataset["frame_index"])
    pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep_col, fr_col, strict=True))}
    print(f"{len(frames)} frames from {len(eps_needed)} episodes, table {time.time() - t0:.0f}s", flush=True)

    policy, pre, post, meta = dc.load_policy_droid(device=device, dtype=args.dtype)
    print(f"policy loaded {time.time() - t0:.0f}s {meta}", flush=True)

    F, S = len(frames), args.seeds
    preds = np.zeros((F, S, dc.CHUNK, dc.DIM), np.float32)
    gts = np.zeros((F, dc.CHUNK, dc.DIM), np.float32)
    prev = np.zeros((F, dc.DIM), np.float32)
    states = np.zeros((F, dc.DIM), np.float32)
    dump: dict[str, list] = {"base": [], "wrist": [], "state": [], "prompt": [], "episode": [], "t": []}
    cam = dc.DS_CAMS[args.camera]
    for i0 in range(0, F, args.batch):
        chunk = frames[i0 : i0 + args.batch]
        items = []
        for j, (e, t, instr, _b, g) in enumerate(chunk):
            it = ds[pos[(e, t)]]
            base = dc.to_uint8_hwc(it[cam])
            wrist = dc.to_uint8_hwc(it[dc.DS_CAMS["wrist"]])
            state = it["observation.state"].numpy().astype(np.float32)
            items.append(dc.policy_input(base, wrist, state, instr))
            k = i0 + j
            gts[k] = dc.gt_chunk(g, t)
            prev[k] = dc.gt_chunk(g, max(t - 1, 0))[0]
            states[k] = state
            if k < args.parity_dump:
                dump["base"].append(dc.resize_with_pad(base))
                dump["wrist"].append(dc.resize_with_pad(wrist))
                dump["state"].append(state)
                dump["prompt"].append(instr)
                dump["episode"].append(e)
                dump["t"].append(t)
        batch = dc.collate(items)
        for s in range(S):
            noise = torch.from_numpy(np.concatenate([dc.noise_for(1000 * (i0 + j) + s) for j in range(len(chunk))]))
            preds[i0 : i0 + len(chunk), s] = dc.predict(policy, pre, post, dict(batch), noise=noise.to(device))
        if i0 % (args.batch * 10) == 0:
            print(f"{i0 + len(chunk)}/{F} {time.time() - t0:.0f}s", flush=True)

    # ---- metrics (normalized action space)
    pn, gn = norm_act(preds), norm_act(gts)
    jn = slice(0, 7)
    err = ((pn[..., jn] - gn[:, None, :, jn]) ** 2).mean(axis=(-1, -2))  # (F, S)
    err_step = ((pn[..., jn] - gn[:, None, :, jn]) ** 2).mean(axis=(0, 1, 3))  # (15,)
    spread = np.mean(
        [((pn[:, a, :, jn] - pn[:, b, :, jn]) ** 2).mean(axis=(-1, -2)) for a in range(S) for b in range(a + 1, S)],
        axis=0,
    ) if S > 1 else np.full(F, np.nan)
    zero = norm_act(np.zeros_like(gts))
    err_zero = ((zero[..., jn] - gn[..., jn]) ** 2).mean(axis=(-1, -2))
    hold = norm_act(np.repeat(prev[:, None], dc.CHUNK, 1))
    err_hold = ((hold[..., jn] - gn[..., jn]) ** 2).mean(axis=(-1, -2))
    gp, gg = preds[..., 7] > dc.GRIPPER_THRESHOLD, gts[:, None, :, 7] > dc.GRIPPER_THRESHOLD
    agree0 = (gp[..., 0] == gg[..., 0]).mean()
    agree_all = (gp == gg).mean()
    # direction agreement per joint, step 0, only where GT moves noticeably
    cos = []
    for k in range(F):
        for s in range(S):
            a, b = pn[k, s, :, jn].ravel(), gn[k, :, jn].ravel()
            cos.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)))
    buildings = [f[3] for f in frames]
    per_b = {}
    for b in sorted(set(buildings)):
        m = np.array([x == b for x in buildings])
        per_b[b] = {"n": int(m.sum()), "err": float(err[m].mean()), "err_hold": float(err_hold[m].mean())}
    summary = {
        "frames": F,
        "episodes": len(eps_needed),
        "seeds": S,
        "camera": args.camera,
        "meta": meta,
        "err_mean": float(err.mean()),
        "err_median": float(np.median(err)),
        "spread_mean": float(np.nanmean(spread)),
        "err_zero_mean": float(err_zero.mean()),
        "err_hold_mean": float(err_hold.mean()),
        "err_by_step": err_step.round(4).tolist(),
        "cos_chunk_mean": float(np.mean(cos)),
        "grip_agree_step0": float(agree0),
        "grip_agree_chunk": float(agree_all),
        "grip_closed_frac_gt": float(gg[:, 0, 0].mean()),
        "per_building": per_b,
        "wall_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(
        out / "preds.npz",
        preds=preds,
        gts=gts,
        prev=prev,
        states=states,
        episode=np.array([f[0] for f in frames]),
        t=np.array([f[1] for f in frames]),
        prompt=np.array([f[2] for f in frames]),
        building=np.array(buildings),
        err=err,
        spread=spread,
    )
    if args.parity_dump:
        n = len(dump["prompt"])
        np.savez_compressed(
            out / "parity_inputs.npz",
            base=np.stack(dump["base"]),
            wrist=np.stack(dump["wrist"]),
            state=np.stack(dump["state"]),
            prompt=np.array(dump["prompt"]),
            episode=np.array(dump["episode"]),
            t=np.array(dump["t"]),
            noise=np.stack([dc.noise_for(1000 * k + s)[0] for k in range(n) for s in range(S)]).reshape(
                n, S, dc.CHUNK, 32
            ),
            preds=preds[:n],
        )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_building", "meta")}, indent=1))


if __name__ == "__main__":
    main()
