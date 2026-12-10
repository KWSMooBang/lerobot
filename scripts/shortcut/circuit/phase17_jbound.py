"""Circuit tracing phase 17 (T077): how much of an action-expert MLP's local Jacobian can a transcoder carry at all?

A TopK transcoder with its active set fixed has the local Jacobian W_decᵀ[A] W_enc[A] diag((1+γ)/σ): rank ≤ k = 64.
A skip connection adds one input-independent linear map. For the GeGLU MLP y = W_down (act(W_g x) ⊙ W_u x),
    J(x) = W_down [diag(act'(g) ⊙ u) W_g + diag(act(g)) W_u],
so the token-average Jacobian is J̄ = W_down [diag(E[act'(g) ⊙ u]) W_g + diag(E[act(g)]) W_u] (exact, no per-token
matrices). In σ-scaled input units (J_s = J diag(σ), the transcoder's input sd), on held-out tokens, by step t:
  share_const   = ‖J̄_s‖²_F / E‖J_s(x)‖²_F              part a constant linear map (skip) can carry
  resid_const   = E‖J_s(x) − J̄_s‖²_F / E‖J_s(x)‖²_F    → best possible relative VJP error of a skip alone, sqrt
  top64         = E[Σ_{i≤64} s_i² / Σ s_i²]  (s = singular values of J_s(x), sampled tokens)
  top64_dev     = same for J_s(x) − J̄_s                  what 64 features could add on top of a skip
E‖J_s(x)‖²_F is estimated with Gaussian probes (Hutchinson), the rest is exact.

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase17_jbound.py --gpu 0 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

SRC = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-tok", type=int, default=4000, help="tokens per (layer, t) for the Hutchinson estimate")
    ap.add_argument("--n-svd", type=int, default=12, help="tokens per (layer, t) for the singular values")
    ap.add_argument("--ts", default="1.0,0.5,0.1")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import pandas as pd
    import torch
    from collect import gpu_lock
    from tc_train import Collector, libero_setup
    from transcoder import Transcoder

    t0 = time.time()
    rows = []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)
        sargs = argparse.Namespace(n_eval_eps=20, seed=0, model=args.model, out_root=args.out_root, frames_per_ep=40,
                                   max_frames=0, batch=16, eval_frames=10)
        policy, pre, _tr, eval_frames, loader, _meta = libero_setup(sargs)
        layers = list(range(18))
        col = Collector(policy, "ae", layers)
        col.pre = pre
        ev = col.run(loader(eval_frames))
        mods = policy.model.paligemma_with_expert.gemma_expert.model.layers
        g = torch.Generator(device="cuda").manual_seed(0)
        for L in layers:
            mlp = mods[L].mlp
            Wg, Wu, Wd = (m.weight.float() for m in (mlp.gate_proj, mlp.up_proj, mlp.down_proj))
            sd = Transcoder.load(Path(args.src) / f"ae{L:02d}", "cuda").x_sd.float()
            for tv in [float(s) for s in args.ts.split(",")]:
                mk = (ev[L]["t"] - tv).abs() < 1e-4
                x = ev[L]["x"][mk].cuda().float()
                x = x[torch.randperm(x.shape[0], generator=g, device="cuda")[: args.n_tok]]
                gg = (x @ Wg.T).requires_grad_(True)
                with torch.enable_grad():
                    a = mlp.act_fn(gg)
                    da = torch.autograd.grad(a.sum(), gg)[0]
                a = a.detach()
                u = x @ Wu.T
                s_g, s_u = da * u, a  # J(x) = Wd [diag(s_g) Wg + diag(s_u) Wu]
                Jbar = Wd @ (s_g.mean(0)[:, None] * Wg + s_u.mean(0)[:, None] * Wu) * sd[None]
                # Hutchinson: E‖J_s(x)‖² = E_r ‖J_s(x)ᵀ r‖², r ~ N(0, I) in y space
                tot = 0.0
                for _ in range(4):
                    r = torch.randn(x.shape[0], Wd.shape[0], device="cuda", generator=g)
                    h = r @ Wd  # (n, 4096)
                    v = ((h * s_g) @ Wg + (h * s_u) @ Wu) * sd[None]
                    tot += float(v.pow(2).sum(1).mean()) / 4
                jb2 = float(Jbar.pow(2).sum())
                top, topd = [], []
                for i in range(min(args.n_svd, x.shape[0])):
                    J = Wd @ (s_g[i][:, None] * Wg + s_u[i][:, None] * Wu) * sd[None]
                    for M, acc in ((J, top), (J - Jbar, topd)):
                        sv = torch.linalg.svdvals(M).pow(2)
                        acc.append(float(sv[:64].sum() / sv.sum()))
                rows.append(dict(layer=L, t=tv, n=int(x.shape[0]), share_const=jb2 / tot,
                                 resid_const=max(0.0, 1 - jb2 / tot), top64=sum(top) / len(top),
                                 top64_dev=sum(topd) / len(topd)))
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}),
                      flush=True)
    d = pd.DataFrame(rows)
    d["best_rel_skip"] = d.resid_const ** 0.5
    d["best_rel_feat64"] = (1 - d.top64) ** 0.5
    d["best_rel_skip_feat64"] = (d.resid_const * (1 - d.top64_dev)) ** 0.5
    d.round(4).to_csv(out / "jbound.csv", index=False)
    print(d.pivot_table(index="layer", columns="t", values=["share_const", "top64", "top64_dev"]).round(2).to_string())
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), wall_s=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
