"""T083: train a cross-layer transcoder (clt.py) over a window of VLM layers, collecting on the fly.

Same data, frame order, chunking, LR schedule and held-out set as tc_train.py (T049), so the per-layer transcoders
of phase1/full are the baseline at the same token count. Every training token gives (x_i, y_i) for all window
layers at once; one optimizer step uses `--bs` tokens of every layer.

Memory (RTX 4090, 24 GB): window 10–13 at 32k features per layer is ~0.94 B parameters (~15 GB with grads and
Adam), so the policy is moved to the CPU while the CLT trains on a chunk and the CLT's grads are freed while the
policy collects the next one.

Usage (detached):
  PYTHONPATH=src setsid nohup <venv>/bin/python scripts/shortcut/circuit/clt_train.py --gpu 0 \
      --layers 10-13 --out <dir> > <log> 2>&1 &
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402
from tc_train import GROUP_NAMES, Collector, libero_setup  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="10-13", help="contiguous VLM layer window a-b")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--frames-per-ep", type=int, default=40)
    ap.add_argument("--eval-frames", type=int, default=10)
    ap.add_argument("--n-eval-eps", type=int, default=20)
    ap.add_argument("--chunk-frames", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-feat", type=int, default=32768, help="features per layer")
    ap.add_argument("--k", type=int, default=64, help="TopK per layer")
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: cap the training frames")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    a, b = (int(v) for v in args.layers.split("-"))
    layers = list(range(a, b + 1))

    import torch
    from clt import CLT, CLTConfig
    from collect import gpu_lock

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        policy, pre, train_frames, eval_frames, loader, meta = libero_setup(args)
        meta["gpu"] = torch.cuda.get_device_name(0)
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        log(f"train frames {len(train_frames)} ({meta['train_episodes']} episodes), eval frames {len(eval_frames)}")
        col = Collector(policy, "pg", layers)
        col.pre = pre
        chunk = args.chunk_frames
        n_chunks = (len(train_frames) + chunk - 1) // chunk
        ev = col.run(loader(eval_frames))
        ev_x = [ev[L]["x"] for L in layers]
        ev_y = [ev[L]["y"] for L in layers]
        ev_var = [float(ev[L]["y"].float().var(0).sum()) for L in layers]
        ev_g = ev[layers[0]]["g"].long()
        d = ev_x[0].shape[1]
        clt = CLT(CLTConfig(layers=layers, d=d, n_feat=args.n_feat, k=args.k), seed=args.seed).cuda()
        n_par = sum(p.numel() for p in clt.parameters())
        opt = torch.optim.Adam(clt.parameters(), lr=args.lr)
        start = 0
        ck = out / "ckpt.pt"
        if ck.exists():
            s = torch.load(ck, map_location="cuda")
            clt.load_state_dict(s["clt"])
            opt.load_state_dict(s["opt"])
            start = s["chunks_done"]
        log(f"CLT layers {layers}: {n_par / 1e9:.3f} B parameters; {n_chunks} chunks of {chunk} frames, "
            f"resume at chunk {start}")
        n = len(layers)
        for c in range(start, n_chunks):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)  # free the grads while the policy is on the GPU
            policy.to("cuda")
            torch.cuda.reset_peak_memory_stats()
            idx = train_frames[c * chunk : (c + 1) * chunk]
            data = col.run(loader(idx))
            policy.to("cpu")
            torch.cuda.empty_cache()
            t_col = time.time() - t0
            if c == 0:
                sub = torch.randperm(data[layers[0]]["x"].shape[0])[:200_000]
                clt.init_stats([data[L]["x"][sub] for L in layers], [data[L]["y"][sub] for L in layers])
            xs = [data[L]["x"].pin_memory() for L in layers]
            ys = [data[L]["y"].pin_memory() for L in layers]
            del data
            perm = torch.randperm(xs[0].shape[0])
            nb = xs[0].shape[0] // args.bs
            prog = c / n_chunks
            acc: list[list[float]] = [[] for _ in range(n)]
            mm: dict[str, float] = {}
            lr = args.lr
            for bi in range(nb):
                frac = prog + (bi / nb) / n_chunks
                g_step = c * nb + bi
                lr = args.lr * min(1.0, (g_step + 1) / 300) * min(1.0, (1 - frac) / 0.3)
                for pg_ in opt.param_groups:
                    pg_["lr"] = lr
                ii = perm[bi * args.bs : (bi + 1) * args.bs]
                loss, mm = clt.loss([x[ii].cuda(non_blocking=True) for x in xs],
                                    [y[ii].cuda(non_blocking=True) for y in ys])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                for j in range(n):
                    acc[j].append(mm[f"nmse{j}"])
            row: dict[str, Any] = dict(chunk=c, frames=len(idx), tokens=int(xs[0].shape[0]), steps=nb,
                                       sec_collect=t_col, lr=lr)
            for j, L in enumerate(layers):
                row[f"pg{L:02d}_train_nmse"] = float(np.mean(acc[j]))
                row[f"pg{L:02d}_dead"] = mm.get(f"dead{j}", 0.0)
            if (c + 1) % args.eval_every == 0 or c + 1 == n_chunks:
                e = clt.evaluate(ev_x, ev_y)
                for j, L in enumerate(layers):
                    row[f"pg{L:02d}_eval_nmse"] = float(e["se"][j].mean() / ev_var[j])
                    row[f"pg{L:02d}_eval_nmse_own"] = float(e["se_own"][j].mean() / ev_var[j])
            if (c + 1) % args.ckpt_every == 0 and c + 1 < n_chunks:
                tmp = out / "ckpt.pt.tmp"
                torch.save({"clt": clt.state_dict(), "opt": opt.state_dict(), "chunks_done": c + 1}, tmp)
                tmp.replace(ck)
            del xs, ys
            row["sec"] = time.time() - t0
            row["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
        e = clt.evaluate(ev_x, ev_y)
        res: dict[str, Any] = dict(layers=layers, n_params=n_par, n_train_frames=len(train_frames),
                                   cross_share=dict(zip([f"pg{L:02d}" for L in layers], clt.cross_share(),
                                                        strict=True)), per_layer={})
        for j, L in enumerate(layers):
            res["per_layer"][f"pg{L:02d}"] = dict(
                eval_nmse=float(e["se"][j].mean() / ev_var[j]),
                eval_nmse_own_decoder_only=float(e["se_own"][j].mean() / ev_var[j]),
                l0=float(e["l0"][j].float().mean()),
                dead_frac=float((clt.since_fired[j] > clt.cfg.dead_tokens).float().mean()),
                eval_nmse_by_group={GROUP_NAMES[g]: float(e["se"][j][ev_g == g].mean() / ev_var[j])
                                    for g in ev_g.unique().tolist()})
        clt.save(out, {"result": res})
        ck.unlink(missing_ok=True)
        log(f"final {json.dumps(res)}")


if __name__ == "__main__":
    main()
