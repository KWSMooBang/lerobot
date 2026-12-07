"""T062: does the generalist pi05_droid listen to the instruction? Instruction counterfactuals on DROID frames.

    HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/shortcut/droid/instr_cf.py --gpu 0 --out <dir> \
        [--n-eps 150 --frames-per-ep 3 --seeds 4]

Same frame (exterior_1 + wrist + state), same noises; only the prompt's task text changes:
  orig      language_instruction
  para      language_instruction_2 / _3 (paraphrase by another annotator; the first one that differs)
  same_bld  instruction of another episode from the same building (other first verb if possible) — same lab,
            usually a different task in a similar scene
  other     instruction of a random episode from another building
  empty     ""
Metrics (openpi-normalized action space, joints 0–6; paired by noise seed):
  d(c)      mean (pred_c − pred_orig)²  vs  spread = mean (pred_orig,s − pred_orig,s')²
  err(c)    mean (pred_c − gt)²  (does the true instruction fit the demonstration better?)
  grip flip fraction of chunk steps whose gripper decision (> 0.5) differs from orig (vs noise flips)
Per frame we also keep progress t / len, so early (before grasp) vs late frames can be compared.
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
from openloop import norm_act, select_frames  # noqa: E402

CONDS = ("orig", "para", "same_bld", "other", "empty")


def first_verb(s: str) -> str:
    w = s.strip().lower().split()
    return w[0] if w else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--n-eps", type=int, default=150)
    ap.add_argument("--frames-per-ep", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sel-seed", type=int, default=1)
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
    table = dc.episode_frames()
    frames = select_frames(table, args.n_eps, args.frames_per_ep, args.sel_seed, None)

    # instruction pools (successful episodes with an instruction, all downloaded)
    ep_info = []
    for e, g in table.groupby("episode_index", sort=True):
        ins = str(g["language_instruction"].iloc[0]).strip()
        if ins and bool(g["is_episode_successful"].iloc[0]):
            ep_info.append((int(e), str(g["building"].iloc[0]), ins))
    rng = np.random.default_rng(args.sel_seed + 100)
    prompts: list[dict[str, str]] = []
    for e, _t, instr, bld, g in frames:
        paras = [str(g[k].iloc[0]).strip() for k in dc.INSTR_KEYS[1:]]
        para = next((p for p in paras if p and p.lower() != instr.lower()), "")
        same = [x for x in ep_info if x[1] == bld and x[0] != e and x[2].lower() != instr.lower()]
        diffv = [x for x in same if first_verb(x[2]) != first_verb(instr)]
        pool = diffv or same
        same_bld = pool[rng.integers(len(pool))][2] if pool else ""
        others = [x for x in ep_info if x[1] != bld]
        other = others[rng.integers(len(others))][2]
        prompts.append({"orig": instr, "para": para, "same_bld": same_bld, "other": other, "empty": ""})

    eps_needed = sorted({f[0] for f in frames})
    ds = LeRobotDataset(dc.DROID_REPO, root=dc.DROID_ROOT, episodes=eps_needed)
    ep_col = np.asarray(ds.hf_dataset["episode_index"])
    fr_col = np.asarray(ds.hf_dataset["frame_index"])
    pos = {(int(e), int(f)): i for i, (e, f) in enumerate(zip(ep_col, fr_col, strict=True))}
    policy, pre, post, meta = dc.load_policy_droid(device=device, dtype=args.dtype)
    print(f"{len(frames)} frames, policy loaded {time.time() - t0:.0f}s", flush=True)

    F, S, C = len(frames), args.seeds, len(CONDS)
    preds = np.full((F, C, S, dc.CHUNK, dc.DIM), np.nan, np.float32)
    gts = np.zeros((F, dc.CHUNK, dc.DIM), np.float32)
    prog = np.zeros(F, np.float32)
    for i0 in range(0, F, args.batch):
        chunk = frames[i0 : i0 + args.batch]
        imgs = []
        for j, (e, t, _instr, _b, g) in enumerate(chunk):
            it = ds[pos[(e, t)]]
            imgs.append(
                (
                    dc.to_uint8_hwc(it[dc.DS_CAMS["ext1"]]),
                    dc.to_uint8_hwc(it[dc.DS_CAMS["wrist"]]),
                    it["observation.state"].numpy().astype(np.float32),
                )
            )
            gts[i0 + j] = dc.gt_chunk(g, t)
            prog[i0 + j] = t / len(g)
        for c, cond in enumerate(CONDS):
            idx = [j for j in range(len(chunk)) if cond in ("orig", "empty") or prompts[i0 + j][cond]]
            if not idx:
                continue
            batch = dc.collate([dc.policy_input(*imgs[j], prompts[i0 + j][cond]) for j in idx])
            for s in range(S):
                noise = torch.from_numpy(np.concatenate([dc.noise_for(1000 * (i0 + j) + s) for j in idx]))
                p = dc.predict(policy, pre, post, dict(batch), noise=noise.to(device))
                for k, j in enumerate(idx):
                    preds[i0 + j, c, s] = p[k]
        if i0 % (args.batch * 5) == 0:
            print(f"{i0 + len(chunk)}/{F} {time.time() - t0:.0f}s", flush=True)

    pn, gn = norm_act(preds), norm_act(gts)
    J = slice(0, 7)
    orig = pn[:, 0]
    pairs = [(a, b) for a in range(S) for b in range(a + 1, S)]
    spread = np.mean([((orig[:, a, :, J] - orig[:, b, :, J]) ** 2).mean(axis=(-1, -2)) for a, b in pairs], axis=0)
    gflip_noise = np.mean(
        [((preds[:, 0, a, :, 7] > 0.5) != (preds[:, 0, b, :, 7] > 0.5)).mean(-1) for a, b in pairs], axis=0
    )
    res: dict[str, dict[str, float]] = {}
    per_frame = {"spread": spread, "progress": prog, "grip_flip_noise": gflip_noise}
    err_orig = ((orig[..., J] - gn[:, None, :, J]) ** 2).mean(axis=(-1, -2)).mean(1)
    for c, cond in enumerate(CONDS):
        ok = ~np.isnan(pn[:, c, 0, 0, 0])
        d = ((pn[:, c, :, :, J] - orig[..., J]) ** 2).mean(axis=(-1, -2)).mean(1)
        err = ((pn[:, c, :, :, J] - gn[:, None, :, J]) ** 2).mean(axis=(-1, -2)).mean(1)
        flip = ((preds[:, c, :, :, 7] > 0.5) != (preds[:, 0, :, :, 7] > 0.5)).mean(axis=(-1, -2))
        per_frame[f"d_{cond}"] = d
        per_frame[f"err_{cond}"] = err
        per_frame[f"flip_{cond}"] = flip
        m = ok
        early = m & (prog < 0.33)
        res[cond] = {
            "n": int(m.sum()),
            "d_mean": float(np.nanmean(d[m])),
            "d_over_spread_median": float(np.nanmedian(d[m] / spread[m])),
            "frac_d_gt_spread": float(np.mean(d[m] > spread[m])),
            "err_mean": float(np.nanmean(err[m])),
            "err_minus_orig_mean": float(np.nanmean(err[m] - err_orig[m])),
            "frac_err_worse_than_orig": float(np.mean(err[m] > err_orig[m])),
            "grip_flip_mean": float(np.nanmean(flip[m])),
            "d_over_spread_median_early": float(np.nanmedian(d[early] / spread[early])) if early.any() else None,
        }
    summary = {
        "frames": F,
        "seeds": S,
        "spread_mean": float(spread.mean()),
        "grip_flip_noise_mean": float(gflip_noise.mean()),
        "conditions": res,
        "meta": meta,
        "wall_s": time.time() - t0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "prompts.json").write_text(json.dumps(prompts, indent=0))
    np.savez_compressed(
        out / "preds.npz",
        preds=preds,
        gts=gts,
        episode=np.array([f[0] for f in frames]),
        t=np.array([f[1] for f in frames]),
        building=np.array([f[3] for f in frames]),
        **per_frame,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "meta"}, indent=1))


if __name__ == "__main__":
    main()
