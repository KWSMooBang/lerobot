"""Circuit tracing phase 17 (T077): action-expert transcoders whose Jacobian matches the MLP's.

Why: in the graphs, an error node receives (J_mlpᵀ g − J_tcᵀ g)·δx̃ from upstream features — the MLP response the
transcoder misses. At the last denoising step (k=9) this takes 0.34 of feature output mass (0.22 at k=0) and the
action-expert graph explains 0.59 of feature effects (1.03 at k=0, T053). Reconstruction (nMSE) is trained, the
Jacobian is not. Here the T049 action-expert transcoders are fine-tuned with

    loss = nMSE + AuxK + λ · E_u ‖((J_tc − J_mlp)ᵀ u) ⊙ σ_x‖² / E_u ‖(J_mlpᵀ u) ⊙ σ_x‖²      (u ~ N(0, I) in y space)

(J_tc with its TopK active set as selected at x̃; ⊙ σ_x = per unit of typical input variation, so channels with tiny
input variance do not dominate). The MLP Jacobian comes from the real GeGLU MLP in fp32 on the collected inputs.

  --variants "l0.3:0.3;l1:1;s1:1:skip"   several λ per layer from one collection pass (pilot); each goes to
                <out>/<name>/aeXX. ":skip" adds a linear skip connection ŷ += W_skip (x̃ − μ)/σ (zero-init, T070) that
                can carry the input-independent part of the Jacobian (TopK features give a rank ≤ 64 local Jacobian)
Every run first evaluates the source transcoders, then the fine-tuned ones, on the held-out frames (T049 eval set):
nMSE and VJP fidelity (‖Δ‖/‖J_mlpᵀu‖ ⊙ σ_x, cosine) by denoising time t. A ready-to-use tc root (VLM transcoders
linked from --src) is written to <out>/<name>/.

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase17_tcjac.py --gpu 0 --out <dir> --layers 0-17
"""

from __future__ import annotations

import argparse
import copy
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

SRC = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"


def parse_layers(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def vjp_pair(tc: Any, mlp: Any, x: Any, t: Any, u: Any, create_graph: bool) -> tuple:
    """(J_tcᵀu, J_mlpᵀu) at x (rows), both scaled by the transcoder's input sd."""
    import torch

    with torch.enable_grad():
        xm = x.detach().clone().requires_grad_(True)
        gm = torch.autograd.grad((mlp(xm) * u).sum(), xm)[0]
        xt = x.detach().clone().requires_grad_(True)
        gt = torch.autograd.grad((tc(xt, t) * u).sum(), xt, create_graph=create_graph)[0]
    return gt * tc.x_sd, gm.detach() * tc.x_sd


def jac_loss(tc: Any, mlp: Any, x: Any, t: Any) -> Any:
    import torch

    u = torch.randn(x.shape[0], tc.cfg.d_out, device=x.device)
    gt, gm = vjp_pair(tc, mlp, x, t, u, create_graph=True)
    return (gt - gm).pow(2).sum(-1).mean() / gm.pow(2).sum(-1).mean().clamp_min(1e-30)


def evaluate(tc: Any, mlp: Any, ev: dict, var: Any, n_tok: int = 20000, n_u: int = 2, seed: int = 0) -> dict:
    """nMSE (whole eval set) and VJP fidelity (a fixed token subsample, n_u random cotangents) by t."""
    import torch

    e = tc.evaluate(ev["x"], ev["y"], ev["t"], bs=2048)
    tv = ev["t"]
    res: dict[str, Any] = dict(nmse=float(e["se"].mean() / var),
                               nmse_by_t={f"{v:.1f}": float(e["se"][tv == v].mean() / var) for v in sorted(set(tv.tolist()))})
    g = torch.Generator().manual_seed(seed)
    sub = torch.randperm(ev["x"].shape[0], generator=g)[:n_tok]
    dev = tc.W_enc.device
    num: dict[float, float] = {}
    den: dict[float, float] = {}
    cs: dict[float, list] = {}
    for i in range(0, len(sub), 2048):
        ii = sub[i : i + 2048]
        x = ev["x"][ii].to(dev).float()
        t = ev["t"][ii].to(dev)
        for j in range(n_u):
            u = torch.randn(len(ii), tc.cfg.d_out, generator=g).to(dev)
            gt, gm = vjp_pair(tc, mlp, x, t, u, create_graph=False)
            d2 = (gt - gm).pow(2).sum(-1)
            m2 = gm.pow(2).sum(-1)
            cos = (gt * gm).sum(-1) / (gt.norm(dim=-1) * gm.norm(dim=-1) + 1e-30)
            for v in t.unique().tolist():
                mk = t == v
                num[v] = num.get(v, 0.0) + float(d2[mk].sum())
                den[v] = den.get(v, 0.0) + float(m2[mk].sum())
                cs.setdefault(v, []).append(cos[mk].cpu())
    res["vjp_rel_by_t"] = {f"{v:.1f}": float(np.sqrt(num[v] / den[v])) for v in sorted(num)}
    res["vjp_cos_by_t"] = {f"{v:.1f}": float(torch.cat(cs[v]).median()) for v in sorted(cs)}
    res["vjp_rel"] = float(np.sqrt(sum(num.values()) / sum(den.values())))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--layers", default="0-17")
    ap.add_argument("--variants", default="l1:1", help="name:λ;name:λ …")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=8, help="training chunks of --chunk-frames frames")
    ap.add_argument("--chunk-frames", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--jac-sub", type=int, default=1024, help="tokens of each batch used for the Jacobian term")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--skip-lr-mult", type=float, default=10.0, help="W_skip starts at 0: larger step size")
    ap.add_argument("--seed", type=int, default=1, help="frame order (differs from T049's seed 0 order)")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import gpu_lock
    from tc_train import Collector, libero_setup
    from transcoder import Transcoder

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    layers = parse_layers(args.layers)
    variants = [(v.split(":")[0], float(v.split(":")[1]), "skip" in v.split(":")[2:]) for v in args.variants.split(";")
                if v]
    t0 = time.time()
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        sargs = argparse.Namespace(n_eval_eps=20, seed=0, model=args.model, out_root=args.out_root, frames_per_ep=40,
                                   max_frames=0, batch=16, eval_frames=10)
        policy, pre, train_frames, eval_frames, loader, meta = libero_setup(sargs)  # T049 frames and eval set
        order = np.random.default_rng(args.seed).permutation(len(train_frames))
        train_frames = [train_frames[i] for i in order[: args.chunks * args.chunk_frames]]
        mods = policy.model.paligemma_with_expert.gemma_expert.model.layers
        mlps = {L: copy.deepcopy(mods[L].mlp).float().requires_grad_(False) for L in layers}
        col = Collector(policy, "ae", layers)
        col.pre = pre
        ev = col.run(loader(eval_frames))
        var = {L: ev[L]["y"].float().var(0).sum() for L in layers}
        log(f"eval tokens {ev[layers[0]]['x'].shape[0]} per layer; {len(train_frames)} training frames")
        res: dict[str, Any] = {"args": vars(args), "base": {}, **{vn: {} for vn, _, _ in variants}}
        tcs: dict[tuple, Any] = {}
        opts: dict[tuple, Any] = {}
        for L in layers:
            base = Transcoder.load(Path(args.src) / f"ae{L:02d}", "cuda").eval()
            res["base"][L] = evaluate(base, mlps[L], ev[L], var[L])
            log(f"ae{L:02d} base {json.dumps({k: round(v, 4) for k, v in res['base'][L].items() if not isinstance(v, dict)})}")
            for vn, _lam, sk in variants:
                if sk:
                    from dataclasses import replace
                    tc = Transcoder(replace(base.cfg, skip=True)).cuda()
                    miss = tc.load_state_dict(base.state_dict(), strict=False)
                    assert list(miss.missing_keys) == ["W_skip"], miss
                    tc.train()
                else:
                    tc = copy.deepcopy(base).train()
                tc.requires_grad_(True)
                tc.since_fired.zero_()
                tcs[(L, vn)] = tc
                sk_p = [p_ for n_, p_ in tc.named_parameters() if n_ == "W_skip"]
                rest_p = [p_ for n_, p_ in tc.named_parameters() if n_ != "W_skip"]
                opts[(L, vn)] = torch.optim.Adam([{"params": rest_p, "mult": 1.0},
                                                  {"params": sk_p, "mult": args.skip_lr_mult}], lr=args.lr)
            del base
        n_chunks = args.chunks
        step = 0
        for c in range(n_chunks):
            tc0 = time.time()
            data = col.run(loader(train_frames[c * args.chunk_frames : (c + 1) * args.chunk_frames]))
            t_col = time.time() - tc0
            row: dict[str, Any] = dict(chunk=c, sec_collect=t_col)
            for L in layers:
                d = data[L]
                x, y, tt = d["x"].pin_memory(), d["y"].pin_memory(), d["t"]
                perm = torch.randperm(x.shape[0])
                nb = x.shape[0] // args.bs
                for vn, lam, _sk in variants:
                    tc, opt = tcs[(L, vn)], opts[(L, vn)]
                    acc_r, acc_j = [], []
                    for b in range(nb):
                        frac = (c + b / nb) / n_chunks
                        lr = args.lr * min(1.0, (c * nb + b + 1) / 100) * min(1.0, (1 - frac) / 0.3)
                        for pg_ in opt.param_groups:
                            pg_["lr"] = lr * pg_["mult"]
                        ii = perm[b * args.bs : (b + 1) * args.bs]
                        xb = x[ii].cuda(non_blocking=True)
                        yb = y[ii].cuda(non_blocking=True)
                        tb = tt[ii].cuda(non_blocking=True)
                        loss, mm = tc.loss(xb, yb, tb)
                        jl = jac_loss(tc, mlps[L], xb[: args.jac_sub].float(), tb[: args.jac_sub])
                        tot = loss + lam * jl
                        opt.zero_grad(set_to_none=True)
                        tot.backward()
                        opt.step()
                        acc_r.append(mm["nmse"])
                        acc_j.append(float(jl))
                    row[f"ae{L:02d}_{vn}_nmse"] = round(float(np.mean(acc_r)), 4)
                    row[f"ae{L:02d}_{vn}_jac"] = round(float(np.mean(acc_j)), 4)
                step += nb
            del data
            row["sec"] = time.time() - tc0
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            log(json.dumps(row))
        for vn, lam, _sk in variants:
            vdir = out / vn
            vdir.mkdir(parents=True, exist_ok=True)
            for L in layers:
                tc = tcs[(L, vn)].eval()
                r = evaluate(tc, mlps[L], ev[L], var[L])
                res[vn][L] = r
                tc.save(vdir / f"ae{L:02d}", {"result": {"layer": f"ae{L:02d}", "variant": vn, "lambda": lam,
                                                          "src": args.src, **r}})
                log(f"ae{L:02d} {vn} {json.dumps({k: round(v, 4) for k, v in r.items() if not isinstance(v, dict)})}")
            src = Path(args.src)  # a usable tc root: VLM transcoders and missing AE layers linked from --src
            for p_ in src.iterdir():
                if (p_.name.startswith("pg") or p_.name.startswith("ae")) and not (vdir / p_.name).exists():
                    (vdir / p_.name).symlink_to(p_.resolve())
            for mf in src.glob("meta_gpu*.json"):
                if not (vdir / mf.name).exists():
                    (vdir / mf.name).write_text(mf.read_text())
        res["wall_s"] = time.time() - t0
        (out / "results.json").write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
