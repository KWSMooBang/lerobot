"""KV-masking stage 1 diagnostic: what replacing the action expert's reads of image KV does, by kind of replacement.

Before training with a softer intervention than the −inf column mask (M0), measure open-loop on the training data
(kvmask_store, all 4 suites, official pi05_libero) the flow-matching loss change ΔL = L(intervened) − L(clean) of
  ko        −inf on the cell's columns in the action expert's attention (= M0 / the stage-0 knockout)
  meanV     the cell's values ← their mean over a reference set (per layer and token position); keys kept
  meanKV    keys and values ← the mean
  resV      values ← another frame's (the next frame in the batch; random frames, mostly other episodes)
  resKV     keys and values ← another frame's
  resU32    values move by (v_other − v) inside U32 only (the dominant 32-dim image-value subspace of stage 0-b:
            the goal subspace, where camera perturbations put ~76 % of their value change)
  resU32h   half of it (v + ½ (v_other − v) U Uᵀ: ¼ of the energy, about the camera perturbations' size)
  resRest   the same outside U32 ((v_other − v)(I − U Uᵀ))
  resR32    the same inside a random 32-dim subspace (control for resU32)
  meanU32   the U32 component ← the mean's
  noiseCam  v + ε, ε ~ N(0, Σ_cam) i.i.d. per token, Σ_cam = the camera perturbations' twin Δv second moment per
            layer (stage 0-b rec: pitch/yaw variants): a synthetic camera-like value shift of the real size
on cells W = wrist (cam2) × L8–15 (M0's cell), A = agentview (cam1) × L8–15, I = both cameras × L8–17 (stage 0-b's
read band; U32 is defined there). Per intervention also the value change energy per image token ‖Δv‖² (mean over the
cell's tokens and layers), next to the camera perturbations' twin Δv energy recorded in stage 0-b (b_twin/run/*/rec,
same region: valid image tokens of both cameras, layers 8–17), so the resampling strength can be read against the
real OOD shift.

Output <OUT>/rows.csv (frame × τ × cell × op), summary.json, README-ready table on stdout.

Usage: python mt1_ablate.py --gpu 7 [--frames 384] [--ref 256] [--bs 16]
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

OUT = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt1_ablate")
TWIN = Path("/outputs/VLA-shortcut-exps/analysis/kvmask/mt0/b_twin")
CHUNK = 10
N_LAYERS = 18
CELLS = {"W": ("cam2", range(8, 16)), "A": ("cam1", range(8, 16)), "I": ("img", range(8, 18))}
OPS = ["ko", "meanV", "meanKV", "resV", "resKV", "resU32", "resU32h", "resRest", "resR32", "meanU32", "noiseCam"]
K_SUB = 32


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=7)
    ap.add_argument("--frames", type=int, default=384)
    ap.add_argument("--ref", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--taus", default="0.9,0.6,0.3,0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--tag", default="", help="output dir suffix")
    ap.add_argument("--partner", choices=["random", "same_task"], default="random",
                    help="where res* take the other values from: the next random frame in the batch (mostly another "
                         "task), or a random frame of the same task from another episode (goal kept, scene varies)")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    import pandas as pd
    import torch

    import openpi_libero
    from ko_hooks import region_masks
    from train_kvmask import FrameData

    from lerobot.policies.common.flow_matching import FlowConvention, make_flow_matching_inputs
    from lerobot.policies.common.vla_utils import OPENPI_ATTENTION_MASK_VALUE, make_att_2d_masks

    out = OUT if a.partner == "random" else OUT.with_name(OUT.name + "_" + a.partner)
    if a.tag:
        out = out.with_name(out.name + "_" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    policy, *_rest, tk, _meta = openpi_libero.load("openpi:pi05_libero", "libero_goal", 5, "cuda")
    model = policy.model.eval()
    expert = model.paligemma_with_expert.gemma_expert.model.layers
    st = openpi_libero.norm_stats()
    data = FrameData(st["q01"][:7], st["q99"][:7])
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(len(data), size=a.ref + a.frames, replace=False)
    ref_ids, ev_ids = pick[: a.ref], pick[a.ref:]
    taus = [float(x) for x in a.taus.split(",")]
    z = data.z
    task_of = z["task"][data.idx]
    ep_of = z["episode"][data.idx]
    by_task = {t: np.nonzero(task_of == t)[0] for t in np.unique(task_of)}

    def same_task_partner(i: int) -> int:
        c = by_task[task_of[i]]
        c = c[ep_of[c] != ep_of[i]]
        return int(rng.choice(c))

    U = np.load(TWIN / "basis" / "U.npz")
    Uk = {L: torch.from_numpy(U[f"U{L}"][:, :K_SUB].astype(np.float32)).cuda() for L in range(8, 18)}
    g = torch.Generator().manual_seed(a.seed)
    cam = sorted((TWIN / "run").glob("*/*/rec/dv.npz"))
    Ck = {}
    for L in range(8, 18):
        m2 = sum(np.load(f)[f"m2_{L}"] for f in cam) / sum(int(np.load(f)[f"n_{L}"]) for f in cam)
        w, V = np.linalg.eigh(m2)
        Ck[L] = torch.from_numpy((V * np.sqrt(np.clip(w, 0, None))).astype(np.float32)).cuda()  # ε = z Ckᵀ
    Rk = {L: torch.linalg.qr(torch.randn(256, K_SUB, generator=g))[0].cuda() for L in range(8, 18)}

    def batch_of(ids):
        b = torch.utils.data.default_collate([data[int(i)] for i in ids])
        B = len(ids)
        ims = [b["image"].cuda().float() / 255 * 2 - 1, b["image2"].cuda().float() / 255 * 2 - 1]
        ims.append(torch.full_like(ims[0], -1))
        ms = [torch.ones(B, dtype=torch.bool, device="cuda")] * 2 + [torch.zeros(B, dtype=torch.bool, device="cuda")]
        return ims, ms, b["tokens"].cuda(), b["masks"].cuda(), b["actions"].cuda()

    lm = model.paligemma_with_expert.paligemma.model.language_model
    lm.config._attn_implementation = "eager"

    @torch.no_grad()
    def prefix(ims, ms, tokens, masks):
        pe, ppad, patt = model.embed_prefix(ims, ms, tokens, masks)
        m4 = model._prepare_attention_masks_4d(make_att_2d_masks(ppad, patt),
                                               dtype=pe.dtype if model.use_typed_attention_masks else None)
        _, cache = model.paligemma_with_expert.forward(attention_mask=m4, position_ids=torch.cumsum(ppad, 1) - 1,
                                                       past_key_values=None, inputs_embeds=[pe, None], use_cache=True)
        return cache, ppad, region_masks(tk, tokens, masks, ppad)

    # ---- reference means (per layer, per image position) of keys and values
    n_img = 2 * 256
    sk = {L: 0.0 for L in range(N_LAYERS)}
    sv = {L: 0.0 for L in range(N_LAYERS)}
    n = 0
    for s in range(0, len(ref_ids), a.bs):
        ims, ms, tokens, masks, _ = batch_of(ref_ids[s: s + a.bs])
        cache, ppad, reg = prefix(ims, ms, tokens, masks)
        assert bool(reg["img"][:, :n_img].all()) and not bool(reg["img"][:, n_img:].any())
        for L in range(N_LAYERS):
            sk[L] = sk[L] + cache.layers[L].keys[:, :, :n_img].float().sum(0)
            sv[L] = sv[L] + cache.layers[L].values[:, :, :n_img].float().sum(0)
        n += ims[0].shape[0]
    mk = {L: sk[L] / n for L in sk}  # (1, 512, 256)
    mv = {L: sv[L] / n for L in sv}
    print(f"reference means from {n} frames", flush=True)

    S: dict = {"ko": None}

    def hook(L):
        def h(_m, args, kwargs):
            if S["ko"] is not None and L in S["ko"][1]:
                m = kwargs["attention_mask"].clone()
                P = S["P"]
                col = S["ko"][0]
                sub = m[..., :P]
                sub[col[:, None, None, :].expand_as(sub)] = OPENPI_ATTENTION_MASK_VALUE
                m[..., :P] = sub
                kwargs["attention_mask"] = m
            return args, kwargs
        return h

    hs = [expert[L].self_attn.register_forward_pre_hook(hook(L), with_kwargs=True) for L in range(N_LAYERS)]

    def project(d, B_):  # d (..., 256) → inside span(B_)
        return (d @ B_) @ B_.T

    rows = []
    for s in range(0, len(ev_ids), a.bs):
        ids = ev_ids[s: s + a.bs]
        ims, ms, tokens, masks, act = batch_of(ids)
        B = len(ids)
        cache, ppad, reg = prefix(ims, ms, tokens, masks)
        S["P"] = ppad.shape[1]
        perm = torch.roll(torch.arange(B, device="cuda"), 1)
        if a.partner == "same_task":
            pc, _, _ = prefix(*batch_of([same_task_partner(int(i)) for i in ids])[:4])
            PV = {L: pc.layers[L].values for L in range(8, 18)}
            PK = {L: pc.layers[L].keys for L in range(8, 18)}
            del pc
        a32 = torch.zeros(B, CHUNK, model.config.max_action_dim, device="cuda")
        a32[..., :7] = act
        noise = torch.randn(a32.shape, device="cuda")
        K0 = {L: cache.layers[L].keys for L in range(N_LAYERS)}
        V0 = {L: cache.layers[L].values for L in range(N_LAYERS)}
        for tau in taus:
            tm = torch.full((B,), tau, device="cuda")
            x_t, u_t, _ = make_flow_matching_inputs(a32, noise, tm, convention=FlowConvention.NOISE_AT_ONE)

            @torch.no_grad()
            def loss():
                v = model.denoise_step(prefix_pad_masks=ppad, past_key_values=cache, x_t=x_t, timestep=tm)
                return ((v[..., :7].float() - u_t[..., :7]) ** 2).mean((1, 2))

            l0 = loss()
            for cname, (region, layers) in CELLS.items():
                col = reg[region]
                ci = torch.nonzero(col[0]).squeeze(1)
                assert bool((col == col[0]).all())
                for op in a.ops.split(","):
                    energy = []
                    if op == "ko":
                        S["ko"] = (col, set(layers))
                    else:
                        for L in layers:
                            k, v = K0[L].clone(), V0[L].clone()
                            vc, kc = v[:, :, ci].float(), k[:, :, ci].float()
                            mvc, mkc = mv[L][:, ci][None], mk[L][:, ci][None]
                            if a.partner == "same_task":
                                vo, ko_ = PV[L][:, :, ci].float(), PK[L][:, :, ci].float()
                            else:
                                vo, ko_ = vc[perm], kc[perm]
                            if op == "meanV":
                                nv = mvc.expand_as(vc)
                            elif op == "meanKV":
                                nv = mvc.expand_as(vc)
                                k[:, :, ci] = mkc.expand_as(kc).to(k.dtype)
                            elif op == "resV":
                                nv = vo
                            elif op == "resKV":
                                nv = vo
                                k[:, :, ci] = ko_.to(k.dtype)
                            elif op == "resU32":
                                nv = vc + project(vo - vc, Uk[L])
                            elif op == "resU32h":
                                nv = vc + 0.5 * project(vo - vc, Uk[L])
                            elif op == "resRest":
                                nv = vc + (vo - vc) - project(vo - vc, Uk[L]) if L in Uk else vo
                            elif op == "resR32":
                                nv = vc + project(vo - vc, Rk[L])
                            elif op == "noiseCam":
                                nv = vc + torch.randn_like(vc) @ Ck[L].T
                            elif op == "meanU32":
                                nv = vc + project(mvc - vc, Uk[L])
                            v[:, :, ci] = nv.to(v.dtype)
                            energy.append(((v[:, :, ci].float() - vc) ** 2).sum(-1).mean((1, 2)))  # (B,)
                            cache.layers[L].keys, cache.layers[L].values = k, v
                    li = loss()
                    S["ko"] = None
                    for L in layers:
                        cache.layers[L].keys, cache.layers[L].values = K0[L], V0[L]
                    en = torch.stack(energy).mean(0) if energy else torch.zeros(B, device="cuda")
                    for i in range(B):
                        rows.append(dict(frame=int(ids[i]), tau=tau, cell=cname, op=op, L0=float(l0[i]),
                                         dL=float(li[i] - l0[i]), energy=float(en[i])))
        print(f"frames {s + B}/{len(ev_ids)}", flush=True)
    for h in hs:
        h.remove()
    OPS[:] = a.ops.split(",")
    df = pd.DataFrame(rows)
    df.to_csv(out / "rows.csv", index=False)

    # camera perturbations' twin Δv energy per image token (stage 0-b), layers 8–17
    twin = {}
    for f in sorted((TWIN / "run").glob("*/*/rec/dv.npz")):
        z = np.load(f)
        e = [float(np.trace(z[f"m2_{L}"]) / z[f"n_{L}"]) for L in range(8, 18)]
        twin[f"{f.parts[-4]}/{f.parts[-3]}"] = round(float(np.mean(e)), 2)
    summ = {"n_frames": len(ev_ids), "taus": taus, "twin_energy_per_img_token_L8-17": twin, "cells": {}}
    l0m = float(df.drop_duplicates(["frame", "tau"]).L0.mean())
    summ["L0_mean"] = round(l0m, 5)
    print(f"\nclean loss mean {l0m:.5f} ({len(ev_ids)} frames × {len(taus)} τ)")
    for cname in CELLS:
        d = df[df.cell == cname]
        t = d.groupby("op").agg(dL=("dL", "mean"), dL_med=("dL", "median"), frac_worse=("dL", lambda x: (x > 0).mean()),
                                energy=("energy", "mean")).reindex(OPS)
        t["dL_rel"] = t.dL / l0m
        by_tau = d.groupby(["op", "tau"]).dL.mean().unstack().reindex(OPS)
        summ["cells"][cname] = {"table": t.round(5).to_dict(orient="index"), "dL_by_tau": by_tau.round(5).to_dict()}
        print(f"\n== cell {cname} {CELLS[cname][0]} × L{min(CELLS[cname][1])}-{max(CELLS[cname][1])}")
        print(t.round(4).to_string())
        print(by_tau.round(4).to_string())
    print("\ntwin Δv energy per image token (L8–17):", json.dumps(twin))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
