"""Open-loop flow-matching loss of checkpoints on the same training-store frames (no augmentation, no mask).

Compares e.g. the official pi05_libero against kvmask runs' saved EMA weights (openpi:kvmask=<dir>): same frames,
same noise and τ per frame for every checkpoint, loss over the 7 action dims (lerobot PI05FlowMatching.forward).

Usage: python ckpt_loss.py --gpu 7 --ckpts openpi:pi05_libero,openpi:kvmask=/path/a,... [--frames 512] [--bs 16]
Output: --out json (per checkpoint: mean loss, mean by τ, per-frame losses).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "libero_ckpt"), str(HERE.parent / "vlabench"), str(HERE)]

CHUNK = 10


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--frames", type=int, default=512)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--taus", default="0.9,0.6,0.3,0.1")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import torch

    import openpi_libero
    from train_kvmask import FrameData

    st = openpi_libero.norm_stats()
    data = FrameData(st["q01"][:7], st["q99"][:7])
    ids = np.random.default_rng(a.seed).choice(len(data), size=a.frames, replace=False)
    taus = [float(x) for x in a.taus.split(",")]
    g = torch.Generator().manual_seed(a.seed)
    noise_all = torch.randn(a.frames, len(taus), CHUNK, 32, generator=g)
    res = {}
    for ck in a.ckpts.split(","):
        policy, *_ = openpi_libero.load(ck, "libero_goal", 5, "cuda")
        model = policy.model.eval()
        L = np.zeros((a.frames, len(taus)))
        for s in range(0, a.frames, a.bs):
            b = torch.utils.data.default_collate([data[int(i)] for i in ids[s: s + a.bs]])
            B = len(b["tokens"])
            ims = [b["image"].cuda().float() / 255 * 2 - 1, b["image2"].cuda().float() / 255 * 2 - 1]
            ims.append(torch.full_like(ims[0], -1))
            ms = [torch.ones(B, dtype=torch.bool, device="cuda")] * 2 + [torch.zeros(B, dtype=torch.bool, device="cuda")]
            act = torch.zeros(B, CHUNK, model.config.max_action_dim, device="cuda")
            act[..., :7] = b["actions"].cuda()
            for ti, tau in enumerate(taus):
                noise = noise_all[s: s + B, ti, :, : model.config.max_action_dim].cuda()
                tm = torch.full((B,), tau, device="cuda")
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    l = model.forward(ims, ms, b["tokens"].cuda(), b["masks"].cuda(), act, noise, tm)
                L[s: s + B, ti] = l[..., :7].float().mean((1, 2)).cpu().numpy()
        res[ck] = {"mean": float(L.mean()), "by_tau": dict(zip(map(str, taus), L.mean(0).round(5).tolist())),
                   "per_frame": L.mean(1).round(6).tolist()}
        print(ck, round(float(L.mean()), 5), res[ck]["by_tau"], flush=True)
        del policy, model
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps({"frames": ids.tolist(), "taus": taus, "res": res}, indent=1))


if __name__ == "__main__":
    main()
