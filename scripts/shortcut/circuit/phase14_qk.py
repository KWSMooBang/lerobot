"""Circuit tracing T074 (3–4): QK attribution of the grasp-decision heads — query component × key component.

T074 (1–2, phase14_heads.py) ranked the action-expert heads of layers 12–17 whose attention patterns carry the grasp
decision (L15h4, L15h2, L14h1, L16h6, ...). Here each head's score change S → B is split into pairs of components.

Score. For head (L, h) of the action expert at the first denoising step, query i (action token), key j (prefix token
or action token): s_ij = σ q_i·k_j (σ = 1/√256, RoPE applied). With the RMSNorm scales frozen, q_i is linear in the
action expert's residual stream at layer L, and k_j is linear in the VLM residual at layer L (prefix keys) or in the
action expert's residual at layer L (action-token keys). Each residual is a sum of components:
  input embedding; every earlier attention output (action expert: per layer × head × key region it read; VLM: per
  layer × key region); every earlier MLP output = transcoder features (phase-1 transcoders) + error + bias; and, for
  the action expert, the adaRMS shift (a constant query / key part). So s_ij = Σ_a Σ_b σ q_a,i · k_b,j exactly.

Output weights. The band's scores (layers 12–17) are interpolated s(α) = s_S + α Δs (Δs = s_B − s_S) with the rest of
the network live (all MLPs, norms); integrating ∂j0/∂s along α gives w̄ with Σ_heads Σ_ij w̄_ij Δs_ij = the j0 change
of the band score swap (exact up to the midpoint quadrature). inject: S cache, S → B; remove: B cache, B → S (signed
as B − S). w̄ = mean of the two. j0 = −mean gripper velocity over chunk positions 0–9 at the first denoising step.

Parts (per head; all exact identities):
  attr = Σ w̄ Δs = Q + K,   Q = σ Σ w̄_ij Δq_i·k̄_j  (the query moved),   K = σ Σ w̄_ij q̄_i·Δk_j  (the keys moved)
  bars = means of S and B; Q is split over (Δq component a) × (k̄ component b), K over (q̄ a) × (Δk b);
  st = σ Σ w_B,ij q_B,i·k_B,j with w_B = ∂j0/∂s at B: B's own (static) pattern split the same way.
Outputs per head and part: component marginals (fine: features / heads; summed over the 160 pairs), a group × group
pair matrix per key region (exact), the top fine pairs per pair, and checks (components sum to q, k; parts sum).

Verification (4). For each head, the head's score at the first step is replaced by
  full: s_B;  Qfull: s_S + σ Δq k̄ᵀ;  Kfull: s_S + σ q̄ Δkᵀ;  Qtop5/Qtop20: Δq of the top query components only;
  Qnorm20: the 20 components with the largest ‖Δq_a‖ (unweighted);  Qrand20: 20 random components with Δq_a ≠ 0;
  K… likewise;  P10/P50: the top fine pairs of Q and K
in two contexts — single (every other score natural S) and band (every other band score at B) — and the change of
j0 and of the head's attention pattern (exec queries) is compared with full.

Usage: python phase14_qk.py --out <dir> --gpu 0 [--limit N] [--heads 15.4,15.2,...]
       python phase14_qk.py --summarize <dir>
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

P13 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13")
TC_ROOT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full")
GRIP, EXEC, TXT0 = 6, 10, 768
BAND = range(12, 18)
REGIONS = ("cam1", "cam2", "cam3", "txt0", "text", "act_exec", "act_rest")
PRE_REG = REGIONS[:5]
NL = 17  # layers that can precede a head (0..16)
PARTS = ("Q", "K", "st")
SIDES = {"Q": ("d", "m"), "K": ("m", "d"), "st": ("B", "B")}  # (query condition, key condition)
CW = {"d": (-1.0, 1.0), "m": (0.5, 0.5), "B": (0.0, 1.0), "S": (1.0, 0.0)}  # weights of (S, B)
QG = (["emb"] + [f"a{l}.{r}" for l in range(NL) for r in REGIONS]
      + [f"m{l}.{t}" for l in range(NL) for t in ("feat", "err", "bias")] + ["shift"])
KG = (["v.emb"] + [f"v.a{l}.{r}" for l in range(NL) for r in PRE_REG]
      + [f"v.m{l}.{t}" for l in range(NL) for t in ("feat", "err", "bias")] + ["e." + n for n in QG])
VARIANTS = ("base", "full", "Qfull", "Kfull", "Qtop5", "Qtop20", "Qnorm20", "Qrand20",
            "Ktop5", "Ktop20", "Knorm20", "Krand20", "P10", "P50")


def cname(c: tuple) -> str:
    """Readable name of a fine component."""
    side, kind = c[0], c[1]
    pre = {"q": "q:", "e": "k:e.", "v": "k:v."}[side]
    if kind in ("emb", "shift"):
        return pre + kind
    if kind == "att":
        return pre + (f"a{c[2]}h{c[3]}.{REGIONS[c[4]]}" if side != "v" else f"a{c[2]}.{PRE_REG[c[3]]}")
    if kind == "feat":
        return pre + f"m{c[2]}.f{c[3]}"
    return pre + f"m{c[2]}.{kind}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--heads", default="15.4,15.2,14.1,16.6,14.4,16.0,16.7")
    ap.add_argument("--limit", type=int, default=0, help="this many pairs per suite")
    ap.add_argument("--ig-steps", type=int, default=16)
    ap.add_argument("--topn", type=int, default=24, help="fine components per side in the pair tables")
    ap.add_argument("--cand", type=int, default=48, help="feature candidates kept per layer")
    ap.add_argument("--noise-batch", type=int, default=8, help="batch size of phase14_heads (noise seeds)")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, gpu_lock, resolve_model
    from common import load_policy
    from lrm import _heads, _inv_rms, _merge, _modulation, _norm_ada, Frozen, Parts, suffix_masks, trace_forward
    from lrm import trace_step
    from lrm_tc import freeze_tc
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv, rotate_half

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda"

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    heads = [tuple(int(v) for v in s.split(".")) for s in args.heads.split(",")]
    HL = sorted({L for L, _ in heads})
    LMAX = max(HL)
    hname = {hd: f"L{hd[0]}h{hd[1]}" for hd in heads}

    t0 = time.time()
    pairs = pd.read_csv(P13 / "run_a" / "pairs.csv")
    n_all = len(pairs)
    pairs["pair"] = np.arange(n_all)
    if args.limit:
        pairs = pd.concat([g.head(args.limit) for _, g in pairs.groupby("suite")]).sort_values("pair")
    pairs = pairs.reset_index(drop=True)

    # ------------------------------------------------------------------------------------------- accumulators
    acc: dict[tuple, torch.Tensor] = {}  # (head, part, name) -> summed marginal (fine, over pairs)
    acc_abs: dict[tuple, torch.Tensor] = {}
    gmat = {(hd, p): torch.zeros(len(QG), len(KG), len(REGIONS), device=dev) for hd in heads for p in PARTS}
    gmat_abs = {k: torch.zeros_like(v) for k, v in gmat.items()}
    pair_acc: dict[tuple, list] = {}  # (head, part, qname, kname) -> [sum, count]
    rows, vrows = [], []

    def add(key: tuple, val: torch.Tensor) -> None:
        if key not in acc:
            acc[key] = torch.zeros_like(val)
            acc_abs[key] = torch.zeros_like(val)
        acc[key] += val
        acc_abs[key] += val.abs()

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        parts = Parts.from_model(model)
        lm, ae = parts.lm, parts.ae
        tc_pre = {l: Transcoder.load(TC_ROOT / f"pg{l:02d}", "cpu").eval().requires_grad_(False)
                  for l in range(LMAX)}
        tc_suf = {l: Transcoder.load(TC_ROOT / f"ae{l:02d}", dev).eval().requires_grad_(False) for l in range(LMAX)}
        resident: list = []

        def R(tc: Transcoder) -> Transcoder:
            if tc in resident:
                return tc
            tc.to(dev)
            resident.append(tc)
            while len(resident) > 2:
                resident.pop(0).to("cpu")
            return tc

        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        shape = (model.config.chunk_size, model.config.max_action_dim)
        noise_cache: dict[int, torch.Tensor] = {}

        def noise_of(p: int) -> torch.Tensor:  # the noise phase14_heads used for this pair
            nb_ = args.noise_batch
            bi = p // nb_
            if bi not in noise_cache:
                g = torch.Generator(device="cpu").manual_seed(bi)
                noise_cache.clear()
                noise_cache[bi] = torch.randn((min(nb_, n_all - bi * nb_), *shape), generator=g)
            return noise_cache[bi][p % nb_ : p % nb_ + 1].to(dev)

        # ------------------------------------------------------------------------------------------- forward
        def ae0(fz: Frozen, x: torch.Tensor, over: dict | None = None, rec: dict | None = None) -> torch.Tensor:
            """j0 of the first denoising step (live network), optionally with band scores replaced."""
            b = x.shape[0]
            t = torch.full((b,), fz.times[0], dtype=torch.float32, device=x.device)
            se, spad, satt, cond = parts.embed_suffix(x, t)
            mask4d, pos = suffix_masks(fz.prefix_pad.expand(b, -1), spad, satt)
            h = se.float()
            cos, sin = ae.rotary_emb(h, pos)
            for i, layer in enumerate(ae.layers):
                att = layer.self_attn
                m1 = _modulation(layer.input_layernorm, cond)
                xx = _norm_ada(h, _inv_rms(h, layer.input_layernorm.eps), m1)
                q = _heads(att.q_proj, xx, att.head_dim)
                kk = _heads(att.k_proj, xx, att.head_dim)
                vv = _heads(att.v_proj, xx, att.head_dim)
                q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
                kall = torch.cat([fz.pre_K[i].expand(b, -1, -1, -1), kk], dim=2)
                vall = torch.cat([fz.pre_V[i].expand(b, -1, -1, -1), vv], dim=2)
                s = torch.matmul(q, repeat_kv(kall, att.num_key_value_groups).transpose(2, 3)) * att.scaling
                if rec is not None and i in BAND:
                    rec[i] = (q.detach(), kall.detach(), s.detach(), mask4d)
                if over is not None and i in over:
                    s = over[i]
                p_ = torch.softmax(s + mask4d, dim=-1, dtype=torch.float32)
                h = h + att.o_proj(_merge(torch.matmul(p_, repeat_kv(vall, att.num_key_value_groups)))) * m1[2]
                m2 = _modulation(layer.post_attention_layernorm, cond)
                y = layer.mlp(_norm_ada(h, _inv_rms(h, layer.post_attention_layernorm.eps), m2))
                h = h + y * m2[2]
            mf = _modulation(ae.norm, cond)
            v = parts.action_out_proj(_norm_ada(h, _inv_rms(h, ae.norm.eps), mf)[:, -parts.chunk_size :].float())
            return -v[:, :EXEC, GRIP].mean(1)

        def ig(fz: Frozen, x: torch.Tensor, s0: dict, s1: dict, n: int) -> tuple[dict, float, float]:
            """w̄ = ∫ ∂j0/∂s dα along s0 + α (s1 − s0) on the band; j0 at both ends."""
            a = ((torch.arange(n, device=dev) + 0.5) / n).view(-1, 1, 1, 1)
            over = {L: (s0[L] + a * (s1[L] - s0[L])).detach().requires_grad_(True) for L in BAND}
            with torch.enable_grad():
                j = ae0(fz, x.expand(n, -1, -1), over)
                g = torch.autograd.grad(j.sum(), [over[L] for L in BAND])
            w = {L: gi.mean(0, keepdim=True) for L, gi in zip(BAND, g, strict=True)}
            with torch.no_grad():
                j0, j1 = float(ae0(fz, x, s0)), float(ae0(fz, x, s1))
            return w, j0, j1

        def row_of(fz: Frozen, r: int) -> Frozen:
            g = Frozen(prefix_embs=fz.prefix_embs[r : r + 1], prefix_pad=fz.prefix_pad[r : r + 1],
                       pre_mask4d=fz.pre_mask4d[r : r + 1], pre_pos=fz.pre_pos[r : r + 1])
            g.pre_K = [k[r : r + 1] for k in fz.pre_K]
            g.pre_V = [v[r : r + 1] for v in fz.pre_V]
            g.times, g.dt = fz.times, fz.dt
            return g

        # ------------------------------------------------------------------------------------------- loop
        dl = DataLoader(Subset(ds, [int(x) for ab in zip(pairs.idx_A, pairs.idx_B, strict=True) for x in ab]),
                        batch_size=2, num_workers=4)
        for pi, batch in enumerate(dl):
            tp = time.time()
            pr = pairs.iloc[pi]
            P = int(pr.pair)
            x = noise_of(P)
            with torch.no_grad():
                ob = pre(batch)
                images, img_masks = policy._preprocess_images(ob)
                states, smask = policy._prepare_memory_states(ob)
                pe, ppad, patt = model.embed_prefix(images, img_masks, ob[OBS_LANGUAGE_TOKENS],
                                                    ob[OBS_LANGUAGE_ATTENTION_MASK], states, smask)
                fz2 = trace_forward(parts, pe, ppad, patt, x.expand(2, -1, -1), steps=0)  # rows A, B
            Lp = pe.shape[1]
            nk = Lp + parts.chunk_size
            img = torch.arange(Lp, device=dev) < TXT0
            # image positions (where S takes A's keys) have the same RoPE positions in A and B; text lengths may
            # differ (the state is tokenized into the prompt), and S and B share B's text, so B's row is used
            assert torch.equal(fz2.pre_pos[0, :TXT0], fz2.pre_pos[1, :TXT0])
            fzB = row_of(fz2, 1)
            fzS = row_of(fz2, 1)
            fzS.pre_K = [torch.where(img[None, None, :, None], k[0:1], k[1:2]) for k in fz2.pre_K]
            fzS.pre_V = [torch.where(img[None, None, :, None], v[0:1], v[1:2]) for v in fz2.pre_V]
            for f in (fzS, fzB):
                trace_step(parts, f, 0, x)
            reg = torch.zeros(nk, len(REGIONS), device=dev)
            for r_, (a0, a1) in enumerate(((0, 256), (256, 512), (512, TXT0), (TXT0, TXT0 + 1), (TXT0 + 1, Lp),
                                           (Lp, Lp + EXEC), (Lp + EXEC, nk))):
                reg[a0:a1, r_] = 1.0
            rec = {"S": {}, "B": {}}
            with torch.no_grad():
                jS = float(ae0(fzS, x, rec=rec["S"]))
                jB = float(ae0(fzB, x, rec=rec["B"]))
            jS_tr = float(-fzS.v[0][0, :EXEC, GRIP].mean())
            sS = {L: rec["S"][L][2] for L in BAND}
            sB = {L: rec["B"][L][2] for L in BAND}
            mask = rec["S"][BAND[0]][3][0, 0]  # (50, nk) additive
            w_inj, jS0, jS1 = ig(fzS, x, sS, sB, args.ig_steps)
            w_rem, jB0, jB1 = ig(fzB, x, sB, sS, args.ig_steps)
            eff_inj, eff_rem = jS1 - jS0, jB0 - jB1  # both as B − S
            wbar = {L: (w_inj[L] + w_rem[L]) / 2 for L in BAND}
            over = {L: sB[L].clone().requires_grad_(True) for L in BAND}
            with torch.enable_grad():
                gB = torch.autograd.grad(ae0(fzB, x, over).sum(), [over[L] for L in BAND])
            wB = dict(zip(BAND, gB, strict=True))
            dS = {L: sB[L] - sS[L] for L in BAND}
            a48 = {k: torch.stack([(w[L][0] * dS[L][0]).sum((1, 2)) for L in BAND]).cpu().numpy()
                   for k, w in (("inj", w_inj), ("rem", w_rem), ("bar", wbar))}  # (6, 8)
            base = dict(pair=P, suite=pr.suite, episode_index=int(pr.episode_index), jS=jS, jB=jB,
                        jS_trace_err=abs(jS - jS_tr), eff_inj=eff_inj, eff_rem=eff_rem,
                        ig_inj=float(a48["inj"].sum()), ig_rem=float(a48["rem"].sum()),
                        ig_bar=float(a48["bar"].sum()))

            # --- per head: q, k (S and B), the weights and the dual vectors κ (query side), ρ (key side)
            att_of = {L: ae.layers[L].self_attn for L in HL}
            sig = {L: float(att_of[L].scaling) for L in HL}
            Hd = {}
            for hd in heads:
                L, h = hd
                qS, qB = rec["S"][L][0][0, h], rec["B"][L][0][0, h]
                kS, kB = rec["S"][L][1][0, 0], rec["B"][L][1][0, 0]
                qv = {"d": qB - qS, "m": (qS + qB) / 2, "B": qB, "S": qS}
                kv = {"d": kB - kS, "m": (kS + kB) / 2, "B": kB, "S": kS}
                W = {"Q": wbar[L][0, h], "K": wbar[L][0, h], "st": wB[L][0, h]}
                kap = {p_: sig[L] * W[p_] @ kv[SIDES[p_][1]] for p_ in PARTS}
                rho = {p_: sig[L] * W[p_].T @ qv[SIDES[p_][0]] for p_ in PARTS}
                tot = {p_: float((qv[SIDES[p_][0]] * kap[p_]).sum()) for p_ in PARTS}
                tot_k = {p_: float((kv[SIDES[p_][1]] * rho[p_]).sum()) for p_ in PARTS}
                attr = float((wbar[L][0, h] * dS[L][0, h]).sum())
                Hd[hd] = dict(qv=qv, kv=kv, W=W, kap=kap, rho=rho, tot=tot, attr=attr,
                              rec_err=float((sig[L] * qS @ kS.T - sS[L][0, h]).abs().max()),
                              dual_err=max(abs(tot[p_] - tot_k[p_]) for p_ in PARTS))

            # --- VLM key side (prefix), per key layer L: projector x ↦ rot(W_K (x·inv ⊙ (1+w)))
            vcos, vsin = {}, {}
            effK, invK = {}, {}
            for L in HL:
                at = lm.layers[L].self_attn
                effK[L] = at.k_proj.weight.float() * (1.0 + lm.layers[L].input_layernorm.weight.float())[None]
                invK[L] = fz2.pre_inv[L][0][:, :, 0]  # (2, Lp)
            c_, s_ = lm.rotary_emb(fz2.prefix_embs, fz2.pre_pos)
            vcos, vsin = c_.float(), s_.float()  # (2, Lp, 256)

            def vrot(y: torch.Tensor, r: int) -> torch.Tensor:
                return y * vcos[r] + rotate_half(y) * vsin[r]

            def vunrot(y: torch.Tensor, r: int) -> torch.Tensor:
                return y * vcos[r] - rotate_half(y) * vsin[r]

            def vproj(L: int, r: int, res: torch.Tensor) -> torch.Tensor:  # res (..., Lp, 2048) of row r
                return vrot((res * invK[L][r][:, None]) @ effK[L].T, r)

            kvec = {L: ({}, {}) for L in HL}  # L -> (row A, row B): name -> (Lp, 256)
            vfeat = {}  # l -> (idx (2, Lp, k), val (2, Lp, k))
            vcand = {}  # (hd, part) -> list of (value, l, a); rows of KD in kdrow[(L, l, a)]
            vnorm = {L: [] for L in HL}  # L -> list of (norm, l, a) (‖Δk_a‖, top per layer)
            vrand = {L: [] for L in HL}  # L -> list of (weight, l, a) reservoir of Δ ≠ 0 features
            kdrow: dict[tuple, torch.Tensor] = {}
            R5 = torch.zeros(Lp, 5, device=dev)
            for r_, (a0, a1) in enumerate(((0, 256), (256, 512), (512, TXT0), (TXT0, TXT0 + 1), (TXT0 + 1, Lp))):
                R5[a0:a1, r_] = 1.0
            gen = torch.Generator(device=dev).manual_seed(1000 + P)
            with torch.no_grad():
                for L in HL:
                    for r in (0, 1):
                        kvec[L][r][("v", "emb")] = vproj(L, r, fz2.prefix_embs[r].float())
                for l in range(LMAX):
                    at = lm.layers[l].self_attn
                    for r in (0, 1):
                        Pm, Vm = fz2.pre_P[l][r], fz2.pre_V[l][r, 0]  # (8, Lp, Lp), (Lp, 256)
                        u = torch.einsum("gij,jc,jd->cgid", Pm, R5, Vm)  # (5, 8, Lp, 256)
                        res = at.o_proj(u.permute(0, 2, 1, 3).reshape(5, Lp, -1))  # (5, Lp, 2048)
                        for L in HL:
                            if L > l:
                                pv = vproj(L, r, res)
                                for c in range(5):
                                    kvec[L][r][("v", "att", l, c)] = pv[c]
                        del u, res
                    tc = R(tc_pre[l])
                    tf1 = freeze_tc(parts, fz2, {l: tc}, {}, [])
                    idx, val, err = tf1.pre_idx[l], tf1.pre_act[l], tf1.pre_err[l]
                    vfeat[l] = (idx, val)
                    for L in HL:
                        if L <= l:
                            continue
                        for r in (0, 1):
                            kvec[L][r][("v", "err", l)] = vproj(L, r, err[r])
                            kvec[L][r][("v", "bias", l)] = vproj(L, r, tc.b_dec.float().expand(Lp, -1))
                        KD = tc.W_dec.float() @ effK[L].T  # (n_feat, 256)
                        coef = val * invK[L][:, :, None]  # (2, Lp, k)
                        for r in (0, 1):
                            kvec[L][r][("v", "featgrp", l)] = vrot((coef[r][..., None] * KD[idx[r]]).sum(1), r)
                        # conditions S (A at image positions, B elsewhere) and B
                        idxS = torch.where(img[:, None], idx[0], idx[1])
                        coefS = torch.where(img[:, None], coef[0], coef[1])
                        nf = KD.shape[0]
                        CS = torch.zeros(Lp, nf, device=dev).scatter_(1, idxS, coefS)
                        CB = torch.zeros(Lp, nf, device=dev).scatter_(1, idx[1], coef[1])
                        dn = (CB - CS).norm(dim=0) * KD.norm(dim=1)  # ‖Δk_a‖ (rotation keeps norms)
                        nz = torch.nonzero(dn > 0)[:, 0]
                        top = torch.topk(dn, args.cand).indices
                        vnorm[L] += [(float(dn[a]), l, int(a)) for a in top]
                        pick = nz[torch.randperm(len(nz), generator=gen, device=dev)[: args.cand]]
                        vrand[L] += [(len(nz) / max(len(pick), 1), l, int(a)) for a in pick]
                        keep = set(top.tolist()) | set(pick.tolist())
                        for hd in heads:
                            if hd[0] != L:
                                continue
                            for p_ in PARTS:
                                ws, wb = CW[SIDES[p_][1]]
                                tau = Hd[hd]["rho"][p_][:Lp]
                                M = vunrot(tau, 1) @ KD.T  # (Lp, nf); positions share RoPE in A and B rows
                                f = ws * (M * CS).sum(0) + wb * (M * CB).sum(0)
                                add((hd, p_, "k:v.m", l), f)
                                ti = torch.topk(f.abs(), args.cand).indices
                                vcand.setdefault((hd, p_), []).extend((float(f[a]), l, int(a)) for a in ti)
                                keep |= set(ti.tolist())
                                del M
                        for a in keep:
                            kdrow[(L, l, a)] = KD[a].clone()
                        del CS, CB, KD
                    del tf1, err
            fz2.pre_P, fz2.pre_hin, fz2.pre_mlp = [], [], []  # free what the key side no longer needs
            while resident:
                resident.pop(0).to("cpu")
            torch.cuda.empty_cache()

            # --- action-expert sides (queries of each head; keys of action tokens), conditions S, B
            aef = {"S": fzS, "B": fzB}
            src = {}
            with torch.no_grad():
                for X, fz in aef.items():
                    d = {"emb": fz.suf_hin[0][0][0][0], "u": {}, "g1": {}, "g2": {}, "idx": {}, "val": {}, "P": {}, "V": {},
                         "err": {}}
                    for l in range(LMAX):
                        layer = ae.layers[l]
                        at = layer.self_attn
                        (m1, m2) = fz.suf_mod[0][l]
                        vv = _heads(at.v_proj, _norm_ada(fz.suf_hin[0][l][0], fz.suf_inv[0][l][0], m1), at.head_dim)
                        V = torch.cat([fz.pre_V[l][0, 0], vv[0, 0]], 0)  # (nk, 256)
                        d["u"][l] = torch.einsum("gij,jr,jd->grid", fz.suf_P[0][l][0], reg, V)  # (8, 7, 50, 256)
                        d["P"][l], d["V"][l] = fz.suf_P[0][l][0], V
                        d["g1"][l], d["g2"][l] = m1[2][0, 0], m2[2][0, 0]
                        tf1 = freeze_tc(parts, fz, {}, {l: tc_suf[l]}, [0])
                        d["idx"][l], d["val"][l] = tf1.suf_idx[(0, l)][0], tf1.suf_act[(0, l)][0]
                        d["err"][l] = tf1.suf_err[(0, l)][0]
                    src[X] = d
            c_, s_ = ae.rotary_emb(fzS.suf_hin[0][0][0], fzS.suf_pos[0])
            acos, asin = c_[0].float(), s_[0].float()  # (50, 256)

            def arot(y: torch.Tensor) -> torch.Tensor:
                return y * acos + rotate_half(y) * asin

            def aunrot(y: torch.Tensor) -> torch.Tensor:
                return y * acos - rotate_half(y) * asin

            class AESide:
                """Action-expert residual at layer L seen through W (256 × 1024): a query head or the key."""

                def __init__(self, L: int, Wt: torch.Tensor, tag: str):
                    self.L, self.tag = L, tag
                    mod = fzS.suf_mod[0][L][0]
                    self.eff = Wt * (1.0 + mod[0][0, 0])[None]
                    self.shift = arot((mod[1][0, 0] @ Wt.T).expand(parts.chunk_size, -1))
                    self.inv = {X: aef[X].suf_inv[0][L][0][0] for X in aef}  # (50, 1)
                    self.vec = {X: {} for X in aef}  # name -> (50, 256)
                    self.att = {X: {} for X in aef}  # l -> (8, 7, 50, 256)
                    self.FD, self.A = {}, {}
                    W_O = {l: ae.layers[l].self_attn.o_proj.weight.float() for l in range(L)}
                    for X, d in src.items():
                        iv = self.inv[X]
                        self.vec[X][("emb",)] = arot((d["emb"] * iv) @ self.eff.T)
                        for l in range(L):
                            A = (self.eff @ (d["g1"][l][:, None] * W_O[l])).view(256, 8, 256)
                            self.A[l] = A
                            self.att[X][l] = arot(torch.einsum("egd,grid->grie", A, d["u"][l]) * iv)
                            g2 = d["g2"][l]
                            self.vec[X][("err", l)] = arot(((g2 * d["err"][l]) * iv) @ self.eff.T)
                            self.vec[X][("bias", l)] = arot(((g2 * tc_suf[l].b_dec.float()).expand(
                                parts.chunk_size, -1) * iv) @ self.eff.T)
                    for l in range(L):
                        self.FD[l] = (tc_suf[l].W_dec.float() * src["S"]["g2"][l][None]) @ self.eff.T
                        for X, d in src.items():
                            coef = d["val"][l] * self.inv[X]
                            self.vec[X][("featgrp", l)] = arot((coef[..., None] * self.FD[l][d["idx"][l]]).sum(1))

                def total(self, X: str) -> torch.Tensor:
                    return (sum(self.vec[X][k] for k in self.vec[X] if k[0] != "featgrp")
                            + sum(v.sum((0, 1)) for v in self.att[X].values())
                            + sum(self.vec[X][k] for k in self.vec[X] if k[0] == "featgrp") + self.shift)

                def coefmat(self, X: str, l: int) -> torch.Tensor:
                    d = src[X]
                    nf = self.FD[l].shape[0]
                    return torch.zeros(parts.chunk_size, nf, device=dev).scatter_(1, d["idx"][l],
                                                                                   d["val"][l] * self.inv[X])

                def marginals(self, tau: torch.Tensor, cond: str, side: str, hd: tuple, p_: str) -> list:
                    """Fine-component values Σ_i vec_i·τ_i with condition weights; returns dense list, adds feats."""
                    ws, wb = CW[cond]
                    outl = []
                    for k in self.vec["S"]:
                        if k[0] == "featgrp":
                            continue
                        v = ws * (self.vec["S"][k] * tau).sum() + wb * (self.vec["B"][k] * tau).sum()
                        outl.append((float(v), (side, *k)))
                    if cond != "d":
                        outl.append((float((ws + wb) * (self.shift * tau).sum()), (side, "shift")))
                    for l in range(self.L):
                        v = ws * torch.einsum("grie,ie->gr", self.att["S"][l], tau) + \
                            wb * torch.einsum("grie,ie->gr", self.att["B"][l], tau)
                        add((hd, p_, f"{side}:a", l), v)
                        outl += [(float(v[g, r]), (side, "att", l, g, r)) for g in range(8) for r in range(7)]
                        if cond == "d":  # exact split of Δ(inv · P V): pattern ΔP V̄, value P̄ ΔV, norm Δinv · P̄V̄-part
                            dS_, dB_ = src["S"], src["B"]
                            Pb, Pd = (dS_["P"][l] + dB_["P"][l]) / 2, dB_["P"][l] - dS_["P"][l]
                            Vb, Vd = (dS_["V"][l] + dB_["V"][l]) / 2, dB_["V"][l] - dS_["V"][l]
                            ib, idf = (self.inv["S"] + self.inv["B"]) / 2, self.inv["B"] - self.inv["S"]
                            ub = (dS_["u"][l] + dB_["u"][l]) / 2
                            for nm, uu, iv in (("aP", torch.einsum("gij,jr,jd->grid", Pd, reg, Vb), ib),
                                               ("aV", torch.einsum("gij,jr,jd->grid", Pb, reg, Vd), ib),
                                               ("aN", ub, idf)):
                                vec = arot(torch.einsum("egd,grid->grie", self.A[l], uu) * iv)
                                add((hd, p_, f"{side}:{nm}", l), torch.einsum("grie,ie->gr", vec, tau))
                    M = aunrot(tau)
                    for l in range(self.L):
                        Ml = M @ self.FD[l].T  # (50, nf)
                        f = ws * (Ml * self.coefmat("S", l)).sum(0) + wb * (Ml * self.coefmat("B", l)).sum(0)
                        add((hd, p_, f"{side}:m", l), f)
                        ti = torch.topk(f.abs(), args.cand).indices
                        outl += [(float(f[a]), (side, "feat", l, int(a))) for a in ti]
                    return outl

                def fine(self, c: tuple, cond: str) -> torch.Tensor:
                    ws, wb = CW[cond]
                    kind = c[1]
                    if kind == "shift":
                        return (ws + wb) * self.shift
                    if kind == "att":
                        l, g, r = c[2:]
                        return ws * self.att["S"][l][g, r] + wb * self.att["B"][l][g, r]
                    if kind == "feat":
                        l, a = c[2:]
                        cs = ws * self.coefmat("S", l)[:, a] + wb * self.coefmat("B", l)[:, a]
                        return arot(cs[:, None] * self.FD[l][a][None])
                    k = c[1:]
                    return ws * self.vec["S"][k] + wb * self.vec["B"][k]

                def groups(self, cond: str) -> torch.Tensor:
                    ws, wb = CW[cond]
                    G = torch.zeros(len(QG), parts.chunk_size, 256, device=dev)
                    G[0] = ws * self.vec["S"][("emb",)] + wb * self.vec["B"][("emb",)]
                    for l in range(self.L):
                        a_ = ws * self.att["S"][l].sum(0) + wb * self.att["B"][l].sum(0)  # (7, 50, 256)
                        G[1 + l * 7 : 1 + l * 7 + 7] = a_
                        o = 1 + NL * 7 + l * 3
                        for j, kk in enumerate(("featgrp", "err", "bias")):
                            G[o + j] = ws * self.vec["S"][(kk, l)] + wb * self.vec["B"][(kk, l)]
                    G[-1] = (ws + wb) * self.shift
                    return G

                def norms(self) -> list:
                    """‖Δ vec‖ of every fine component (for the unweighted control)."""
                    outl = [(float((self.vec["B"][k] - self.vec["S"][k]).norm()), ("x", *k))
                            for k in self.vec["S"] if k[0] != "featgrp"]
                    for l in range(self.L):
                        dn = (self.att["B"][l] - self.att["S"][l]).flatten(2).norm(dim=-1)
                        outl += [(float(dn[g, r]), ("x", "att", l, g, r)) for g in range(8) for r in range(7)]
                        dc = (self.coefmat("B", l) - self.coefmat("S", l)).norm(dim=0) * self.FD[l].norm(dim=1)
                        ti = torch.topk(dc, args.cand).indices
                        outl += [(float(dc[a]), ("x", "feat", l, int(a))) for a in ti]
                    return outl

                def nonzero(self) -> list:
                    """(weight, component) pool of components with Δ ≠ 0 (features: per-layer sample, weighted)."""
                    outl = [(1.0, ("x", *k)) for k in self.vec["S"]
                            if k[0] != "featgrp" and float((self.vec["B"][k] - self.vec["S"][k]).abs().max()) > 0]
                    for l in range(self.L):
                        dn = (self.att["B"][l] - self.att["S"][l]).flatten(2).abs().amax(-1)
                        outl += [(1.0, ("x", "att", l, g, r)) for g in range(8) for r in range(7) if dn[g, r] > 0]
                        dc = (self.coefmat("B", l) - self.coefmat("S", l)).abs().amax(0)
                        nz = torch.nonzero(dc > 0)[:, 0]
                        pick = nz[torch.randperm(len(nz), generator=gen, device=dev)[: args.cand]]
                        outl += [(len(nz) / max(len(pick), 1), ("x", "feat", l, int(a))) for a in pick]
                    return outl

            with torch.no_grad():
                kside = {L: AESide(L, ae.layers[L].self_attn.k_proj.weight.float(), "e") for L in HL}

                def vfine(L: int, c: tuple, cond: str) -> torch.Tensor:  # VLM key component (Lp, 256)
                    ws, wb = CW[cond]
                    if c[1] == "feat":
                        l, a = c[2:]
                        idx, val = vfeat[l]
                        coef = val * invK[L][:, :, None]
                        cA = (coef[0] * (idx[0] == a)).sum(1)
                        cB = (coef[1] * (idx[1] == a)).sum(1)
                        cS = torch.where(img, cA, cB)
                        return vrot((ws * cS + wb * cB)[:, None] * kdrow[(L, l, a)][None], 1)
                    k = c[1:]
                    vA, vB = kvec[L][0][(c[0], *k)], kvec[L][1][(c[0], *k)]
                    return ws * torch.where(img[:, None], vA, vB) + wb * vB

                def kfine(L: int, c: tuple, cond: str) -> torch.Tensor:  # any key component (nk, 256)
                    o = torch.zeros(nk, 256, device=dev)
                    if c[0] == "v":
                        o[:Lp] = vfine(L, c, cond)
                    else:
                        o[Lp:] = kside[L].fine(c, cond)
                    return o

                def kgroups(L: int, cond: str) -> torch.Tensor:  # (len(KG), nk, 256)
                    ws, wb = CW[cond]
                    G = torch.zeros(len(KG), nk, 256, device=dev)

                    def vv_(k: tuple) -> torch.Tensor:
                        vA, vB = kvec[L][0][k], kvec[L][1][k]
                        return ws * torch.where(img[:, None], vA, vB) + wb * vB

                    G[0, :Lp] = vv_(("v", "emb"))
                    for l in range(L):
                        for c in range(5):
                            G[1 + l * 5 + c, :Lp] = vv_(("v", "att", l, c))
                        o = 1 + NL * 5 + l * 3
                        for j, kk in enumerate(("featgrp", "err", "bias")):
                            G[o + j, :Lp] = vv_(("v", kk, l))
                    G[1 + NL * 5 + NL * 3 :, Lp:] = kside[L].groups(cond)
                    return G

                # checks: components reproduce the actual q (per head, below) and k
                chk = {}
                for L in HL:
                    kt = {X: kgroups(L, "B" if X == "B" else "S").sum(0) for X in ("S", "B")}  # "S": (1,0)
                    for X in ("S", "B"):
                        ref = rec[X][L][1][0, 0]
                        chk[f"k_{X}"] = max(chk.get(f"k_{X}", 0.0), float((kt[X] - ref).abs().max() / ref.abs().max()))

                for hd in heads:
                    L, h = hd
                    H = Hd[hd]
                    qs = AESide(L, ae.layers[L].self_attn.q_proj.weight.float()[h * 256 : (h + 1) * 256], "q")
                    for X in ("S", "B"):
                        chk[f"q_{X}"] = max(chk.get(f"q_{X}", 0.0), float(
                            (qs.total(X) - H["qv"][X]).abs().max() / H["qv"][X].abs().max()))
                    hrow = dict(base, head=hname[hd], attr=H["attr"], attr_inj=float(a48["inj"][L - 12, h]),
                                attr_rem=float(a48["rem"][L - 12, h]), rec_err=H["rec_err"], dual_err=H["dual_err"],
                                **{f"tot_{p_}": H["tot"][p_] for p_ in PARTS}, **chk)
                    top_sets, pair_list = {}, []
                    for p_ in PARTS:
                        qc, kc = SIDES[p_]
                        qm = qs.marginals(H["kap"][p_], qc, "q", hd, p_)
                        km = (kside[L].marginals(H["rho"][p_][Lp:], kc, "e", hd, p_)
                              + [(float(CW[kc][0] * (torch.where(img[:, None], kvec[L][0][k], kvec[L][1][k])
                                                     * H["rho"][p_][:Lp]).sum()
                                        + CW[kc][1] * (kvec[L][1][k] * H["rho"][p_][:Lp]).sum()), k)
                                 for k in kvec[L][0] if k[1] != "featgrp"]
                              + [(v_, ("v", "feat", l_, a_)) for v_, l_, a_ in vcand[(hd, p_)]])
                        # dense VLM key marginals into the accumulators
                        for k_ in kvec[L][0]:
                            if k_[1] in ("emb", "att", "err", "bias"):
                                v = (CW[kc][0] * (torch.where(img[:, None], kvec[L][0][k_], kvec[L][1][k_])
                                                  * H["rho"][p_][:Lp]).sum()
                                     + CW[kc][1] * (kvec[L][1][k_] * H["rho"][p_][:Lp]).sum())
                                add((hd, p_, cname(k_)), v.reshape(1))
                        for v, c in qm:
                            if c[1] in ("emb", "err", "bias", "shift"):
                                add((hd, p_, cname(c)), torch.tensor([v], device=dev))
                        for v, c in km:
                            if c[0] == "e" and c[1] in ("emb", "err", "bias", "shift"):
                                add((hd, p_, cname(c)), torch.tensor([v], device=dev))
                        qtop = sorted({c: v for v, c in qm}.items(), key=lambda t: -abs(t[1]))[: args.topn]
                        ktop = sorted({c: v for v, c in km}.items(), key=lambda t: -abs(t[1]))[: args.topn]
                        top_sets[p_] = (qtop, ktop)
                        # pair table: top fine components + rest, exact
                        Qv = torch.stack([qs.fine(c, qc) for c, _ in qtop])
                        Kv = torch.stack([kfine(L, c, kc) for c, _ in ktop])
                        Qv = torch.cat([Qv, (H["qv"][qc] - Qv.sum(0))[None]])
                        Kv = torch.cat([Kv, (H["kv"][kc] - Kv.sum(0))[None]])
                        T = torch.einsum("ij,bje->bie", H["W"][p_], Kv)
                        Mp = sig[L] * torch.einsum("aie,bie->ab", Qv, T)
                        hrow[f"pairsum_err_{p_}"] = abs(float(Mp.sum()) - H["tot"][p_])
                        hrow[f"qtop_share_{p_}"] = float(Mp[:-1].sum()) / H["tot"][p_] if H["tot"][p_] else 0.0
                        hrow[f"ktop_share_{p_}"] = float(Mp[:, :-1].sum()) / H["tot"][p_] if H["tot"][p_] else 0.0
                        qn = [cname(c) for c, _ in qtop] + ["q:rest"]
                        kn = [cname(c) for c, _ in ktop] + ["k:rest"]
                        Mc = Mp.cpu().numpy()
                        ia = [*range(min(12, len(qtop))), len(qn) - 1]
                        ib = [*range(min(12, len(ktop))), len(kn) - 1]
                        for a_ in ia:
                            for b_ in ib:
                                e = pair_acc.setdefault((hname[hd], p_, qn[a_], kn[b_]), [0.0, 0])
                                e[0] += float(Mc[a_, b_])
                                e[1] += 1
                        if p_ in ("Q", "K"):
                            for a_ in range(len(qtop)):
                                for b_ in range(len(ktop)):
                                    pair_list.append((abs(float(Mc[a_, b_])), p_, Qv[a_], Kv[b_]))
                        # group matrix per key region (exact)
                        Gq = qs.groups(qc)
                        Gk = kgroups(L, kc)
                        gsum = 0.0
                        for r_ in range(len(REGIONS)):
                            sel = reg[:, r_] > 0
                            Tr = torch.einsum("ij,bje->bie", H["W"][p_][:, sel], Gk[:, sel])
                            Mg = sig[L] * torch.einsum("aie,bie->ab", Gq, Tr)
                            gmat[(hd, p_)][:, :, r_] += Mg
                            gmat_abs[(hd, p_)][:, :, r_] += Mg.abs()
                            gsum += float(Mg.sum())
                        hrow[f"groupsum_err_{p_}"] = abs(gsum - H["tot"][p_])
                        del Gk, Gq, T

                    # ---------------------------------------------------------------- verification (4)
                    qS, kS = H["qv"]["S"], H["kv"]["S"]
                    qd, kd, qb, kb = H["qv"]["d"], H["kv"]["d"], H["qv"]["m"], H["kv"]["m"]
                    sSh, sBh = sS[L][0, h], sB[L][0, h]

                    def qsum(cs: list) -> torch.Tensor:
                        return sum((qs.fine(c, "d") for c in cs), torch.zeros_like(qd))

                    def ksum(cs: list) -> torch.Tensor:
                        return sum((kfine(L, c, "d") for c in cs), torch.zeros_like(kd))

                    def pick(pool: list, n: int) -> list:
                        wts = torch.tensor([w_ for w_, _ in pool], device=dev)
                        ii = torch.multinomial(wts, min(n, len(pool)), replacement=False, generator=gen)
                        return [pool[i][1] for i in ii.tolist()]

                    def relabel(c: tuple, side: str) -> tuple:
                        return (side, *c[1:])

                    qtopQ = [c for c, _ in top_sets["Q"][0]]
                    ktopK = [c for c, _ in top_sets["K"][1]]
                    qn20 = [relabel(c, "q") for _, c in sorted(qs.norms(), key=lambda t: -t[0])[:20]]
                    kn_pool = ([(n_, relabel(c, "e")) for n_, c in kside[L].norms()]
                               + [(n_, ("v", "feat", l, a)) for n_, l, a in vnorm[L]]
                               + [(float((torch.where(img[:, None], kvec[L][0][k], kvec[L][1][k])
                                          - kvec[L][1][k]).norm()), k) for k in kvec[L][0] if k[1] != "featgrp"])
                    kn20 = [c for _, c in sorted(kn_pool, key=lambda t: -t[0])[:20]]
                    qr20 = [relabel(c, "q") for c in pick(qs.nonzero(), 20)]
                    kr_pool = ([(w_, relabel(c, "e")) for w_, c in kside[L].nonzero()]
                               + [(w_, ("v", "feat", l, a)) for w_, l, a in vrand[L]]
                               + [(1.0, k) for k in kvec[L][0] if k[1] != "featgrp" and float(
                                   (torch.where(img[:, None], kvec[L][0][k], kvec[L][1][k])
                                    - kvec[L][1][k]).abs().max()) > 0])
                    kr20 = pick(kr_pool, 20)
                    pair_list.sort(key=lambda t: -t[0])

                    def pscore(n: int) -> torch.Tensor:
                        o = torch.zeros_like(sSh)
                        for _, p_, qa, kb_ in pair_list[:n]:
                            o += sig[L] * qa @ kb_.T
                        return o

                    sv = {"base": sSh, "full": sBh,
                          "Qfull": sSh + sig[L] * qd @ kb.T, "Kfull": sSh + sig[L] * qb @ kd.T,
                          "Qtop5": sSh + sig[L] * qsum(qtopQ[:5]) @ kb.T,
                          "Qtop20": sSh + sig[L] * qsum(qtopQ[:20]) @ kb.T,
                          "Qnorm20": sSh + sig[L] * qsum(qn20) @ kb.T,
                          "Qrand20": sSh + sig[L] * qsum(qr20) @ kb.T,
                          "Ktop5": sSh + sig[L] * qb @ ksum(ktopK[:5]).T,
                          "Ktop20": sSh + sig[L] * qb @ ksum(ktopK[:20]).T,
                          "Knorm20": sSh + sig[L] * qb @ ksum(kn20).T,
                          "Krand20": sSh + sig[L] * qb @ ksum(kr20).T,
                          "P10": sSh + pscore(10), "P50": sSh + pscore(50)}
                    Sv = torch.stack([sv[v] for v in VARIANTS])  # (nv, 50, nk)
                    nv = len(VARIANTS)
                    Pv = torch.softmax(Sv[:, :EXEC] + mask[:EXEC], dim=-1)
                    PS, PB = Pv[0], Pv[1]
                    tv0 = 0.5 * (PS - PB).abs().sum(-1)  # (10,)
                    tvv = 0.5 * (Pv - PB[None]).abs().sum(-1)  # (nv, 10)
                    shift = (1 - tvv.sum(-1) / tv0.sum().clamp_min(1e-12)).cpu().numpy()
                    mass = (Pv @ reg).mean(1).cpu().numpy()  # (nv, 7)
                    for ctx in ("single", "band"):
                        ov = {}
                        if ctx == "band":
                            ov = {M_: sB[M_].expand(nv, -1, -1, -1) for M_ in BAND if M_ != L}
                            lay = sB[L].expand(nv, -1, -1, -1).clone()
                        else:
                            lay = sS[L].expand(nv, -1, -1, -1).clone()
                        lay[:, h] = Sv
                        ov[L] = lay
                        jv = ae0(fzS, x.expand(nv, -1, -1), ov).cpu().numpy()
                        for vi, vn in enumerate(VARIANTS):
                            vrows.append(dict(pair=P, suite=pr.suite, head=hname[hd], context=ctx, variant=vn,
                                              j0=float(jv[vi]), dj=float(jv[vi] - jv[0]), shift=float(shift[vi]),
                                              **{f"m_{r}": float(mass[vi, i]) for i, r in enumerate(REGIONS)}))
                    rows.append(hrow)
            del kvec, kdrow, src, qs, kside, pair_list, fz2, fzS, fzB
            torch.cuda.empty_cache()
            log(f"pair {pi + 1}/{len(pairs)} ({P}, {pr.suite}): j0 S {jS:.3f} B {jB:.3f}; band inj {eff_inj:.3f} "
                f"(IG {base['ig_inj']:.3f}) rem {eff_rem:.3f} (IG {base['ig_rem']:.3f}); "
                f"checks q {chk['q_S']:.1e}/{chk['q_B']:.1e} k {chk['k_S']:.1e}/{chk['k_B']:.1e}; "
                f"{time.time() - tp:.1f}s")
            if (pi + 1) % 20 == 0 or pi + 1 == len(pairs):
                save(out, rows, vrows, acc, acc_abs, gmat, gmat_abs, pair_acc, heads, hname, pi + 1)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), pairs=len(pairs), wall_s=time.time() - t0),
                                             indent=1))
    summarize(out)


def save(out: Path, rows: list, vrows: list, acc: dict, acc_abs: dict, gmat: dict, gmat_abs: dict, pair_acc: dict,
         heads: list, hname: dict, n: int) -> None:
    """Write per-pair tables and the accumulated marginals / matrices (means over the n pairs done)."""
    pd.DataFrame(rows).to_csv(out / "heads_qk.csv", index=False)
    pd.DataFrame(vrows).to_csv(out / "verify.csv", index=False)
    recs = []
    for (hd, p_, name, *rest), v in acc.items():
        vv, va = (v / n).cpu().numpy(), (acc_abs[(hd, p_, name, *rest)] / n).cpu().numpy()
        if rest:  # per-layer blocks: features ("q:m", "e:m", "k:v.m"), attention heads ("q:a", "e:a") and the
            l = rest[0]  # split of their Δ into pattern / value / norm ("q:aP", "q:aV", "q:aN", ...)
            pre_, kind = name.split(":")
            side = {"q": "q:", "e": "k:e.", "k": "k:v."}[pre_]
            kind = kind.removeprefix("v.")
            if kind.startswith("a"):
                sfx = "" if kind == "a" else "/" + kind[1]
                for g in range(8):
                    for r in range(7):
                        recs.append((hname[hd], p_, f"{side}a{l}h{g}.{REGIONS[r]}{sfx}", vv[g, r], va[g, r]))
            else:
                ti = np.argsort(-va)[:64]
                recs += [(hname[hd], p_, f"{side}m{l}.f{a}", vv[a], va[a]) for a in ti if va[a] > 0]
                recs.append((hname[hd], p_, f"{side}m{l}.feat", vv.sum(), np.nan))
        else:
            recs.append((hname[hd], p_, name, float(vv.sum()), float(va.sum())))
    pd.DataFrame(recs, columns=["head", "part", "comp", "mean", "mean_abs"]).to_csv(out / "comps.csv", index=False)
    np.savez_compressed(out / "groups.npz", qg=np.array(QG), kg=np.array(KG), regions=np.array(REGIONS),
                        heads=np.array([hname[hd] for hd in heads]), parts=np.array(PARTS),
                        mean=np.stack([np.stack([(gmat[(hd, p_)] / n).cpu().numpy() for p_ in PARTS])
                                       for hd in heads]),
                        mean_abs=np.stack([np.stack([(gmat_abs[(hd, p_)] / n).cpu().numpy() for p_ in PARTS])
                                           for hd in heads]))
    pr = [(h, p_, a, b, s / n, c) for (h, p_, a, b), (s, c) in pair_acc.items()]
    pt = pd.DataFrame(pr, columns=["head", "part", "q", "k", "mean", "n_top"])
    pt = pt.reindex(pt["mean"].abs().sort_values(ascending=False).index)
    pt.groupby(["head", "part"]).head(60).to_csv(out / "pairs_top.csv", index=False)


def summarize(out: Path) -> None:
    df = pd.read_csv(out / "heads_qk.csv")
    pd.set_option("display.width", 250)
    one = df.drop_duplicates("pair")
    lines = [f"pairs {one.pair.nunique()}; heads {df['head'].nunique()}"]
    lines.append(
        f"== band score swap (first step): j0 change inj {one.eff_inj.mean():.3f} (IG Σ {one.ig_inj.mean():.3f}), "
        f"rem {one.eff_rem.mean():.3f} (IG Σ {one.ig_rem.mean():.3f}); mean of both {(one.eff_inj + one.eff_rem).mean() / 2:.3f}"
        f" (IG w̄ Σ {one.ig_bar.mean():.3f}); j0 S {one.jS.mean():.3f} B {one.jB.mean():.3f}; trace check "
        f"{one.jS_trace_err.max():.1e}")
    ck = [c for c in df.columns if "_err" in c or c in ("q_S", "q_B", "k_S", "k_B")]
    lines.append("== checks (max over pairs/heads)\n" + df[ck].abs().max().to_frame("max").T.to_string())
    g = df.groupby("head")
    tab = g[["attr", "attr_inj", "attr_rem", "tot_Q", "tot_K", "tot_st"]].mean()
    gap = (one.eff_inj + one.eff_rem).mean() / 2
    tab["share"] = tab.attr / gap
    tab["Q/attr"] = tab.tot_Q / tab.attr
    tab["K/attr"] = tab.tot_K / tab.attr
    tab = tab.sort_values("attr", ascending=False)
    lines.append("== per head (means over pairs): attr = Σ w̄ Δs = Q (query moved) + K (keys moved); share of the band"
                 " swap; st = static B\n" + tab.round(4).to_string())
    sh = g[[c for c in df.columns if c.startswith(("qtop_share", "ktop_share"))]].mean()
    lines.append(f"== share of each part carried by the top fine components (pair tables)\n{sh.round(3).to_string()}")
    cp = pd.read_csv(out / "comps.csv")
    for p_ in ("Q", "K"):
        for side in ("q:", "k:"):
            sub = cp[(cp.part == p_) & cp.comp.str.startswith(side) & ~cp.comp.str.endswith(".feat")
                     & ~cp.comp.str.contains("/")]
            sub = sub.reindex(sub["mean"].abs().sort_values(ascending=False).index).groupby("head").head(8)
            lines.append(f"== part {p_}, {side[0]}-side: top fine components per head (mean over pairs)\n"
                         + sub.round(4).to_string(index=False))
    z = np.load(out / "groups.npz")
    M, qg, kg, regs, hs = z["mean"], list(z["qg"]), list(z["kg"]), list(z["regions"]), list(z["heads"])
    for hi, hn in enumerate(hs):
        for pi_, p_ in enumerate(("Q", "K")):
            A = M[hi, pi_]  # (qg, kg, region)
            q_tot, k_tot = A.sum((1, 2)), A.sum((0, 2))
            r_tot = A.sum((0, 1))
            qi = np.argsort(-np.abs(q_tot))[:5]
            ki = np.argsort(-np.abs(k_tot))[:5]
            flat = np.argsort(-np.abs(A.ravel()))[:6]
            top = [f"{qg[i // (len(kg) * len(regs))]} × {kg[(i // len(regs)) % len(kg)]} @{regs[i % len(regs)]} "
                   f"{A.ravel()[i]:+.4f}" for i in flat]
            lines.append(f"== {hn} part {p_} groups: total {A.sum():+.4f}; by key region "
                         + ", ".join(f"{r} {v:+.4f}" for r, v in zip(regs, r_tot, strict=True) if abs(v) > 1e-5)
                         + "\n  query groups: " + ", ".join(f"{qg[i]} {q_tot[i]:+.4f}" for i in qi)
                         + "\n  key groups: " + ", ".join(f"{kg[i]} {k_tot[i]:+.4f}" for i in ki)
                         + "\n  top pairs: " + "; ".join(top))
    v = pd.read_csv(out / "verify.csv")
    rr = []
    for (hn, ctx), s in v.groupby(["head", "context"]):
        piv = s.pivot_table(index="pair", columns="variant", values="dj")
        full = piv["full"].sum()
        sp = s.pivot_table(index="pair", columns="variant", values="shift").mean()
        rr.append(dict(head=hn, context=ctx, dj_full=piv["full"].mean(),
                       **{f"j_{c}": piv[c].sum() / full for c in piv.columns if c not in ("base", "full")},
                       **{f"p_{c}": sp[c] for c in sp.index if c not in ("base", "full")}))
    vt = pd.DataFrame(rr)
    vt.to_csv(out / "verify_summary.csv", index=False)
    vb = vt[vt.context == "band"].set_index("head")
    lines.append("== verification, j0: change as a share of the head's full score swap, band context (every other band"
                 " score at B)\n" + vb[["dj_full"] + [c for c in vb if c.startswith("j_")]].round(3).to_string())
    lines.append("== verification, pattern: share of the head's pattern change S → B reproduced (exec queries, "
                 "1 − TV/TV0)\n" + vb[[c for c in vb if c.startswith("p_")]].round(3).to_string())
    lines.append("== single-head context (every other score natural S): mean j0 change of the full swap per head "
                 "(near 0: the band acts jointly, so shares are not shown)\n"
                 + vt[vt.context == "single"].set_index("head")[["dj_full"]].round(4).T.to_string())
    sp_ = cp[cp.comp.str.contains("/")].copy()
    if len(sp_):
        sp_["base"] = sp_.comp.str[:-2]
        sp_["kind"] = sp_.comp.str[-1]
        tw = sp_.pivot_table(index=["head", "part", "base"], columns="kind", values="mean").reset_index()
        tw = tw.merge(cp[["head", "part", "comp", "mean"]].rename(columns={"comp": "base"}), on=["head", "part", "base"])
        err_ = float((tw.P + tw.V + tw.N - tw["mean"]).abs().max())
        tw = tw.reindex(tw["mean"].abs().sort_values(ascending=False).index).groupby(["head", "part"]).head(5)
        lines.append("== attention components whose change moves the query (part Q) / the action-token keys (part K):"
                     f" split of Δ into pattern (P), value (V) and norm (N), mean over pairs (P+V+N check {err_:.1e})\n"
                     + tw.sort_values(["head", "part"]).round(4).to_string(index=False))
    pt = pd.read_csv(out / "pairs_top.csv")
    lines.append("== top fine pairs (mean over pairs; n_top = pairs where both were in the top lists)\n"
                 + pt.groupby(["head", "part"]).head(5).round(4).to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
