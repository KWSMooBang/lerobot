"""Circuit tracing phase 3 (option A): attribution graphs of π0.5 from the REAL model's gradients.

Why: T052 showed the frozen-attention / frozen-error LRM mispredicts VLM feature effects (QK path + transcoder
Jacobian), while the real model's first-order gradient predicts single-feature removals at Spearman 0.97–0.99.

Nodes (one observation, one denoising step k, one target J):
  features   the top --n-feat active transcoder features a_u by |TE| (VLM sites 0–16, action expert 0–17 at step k)
  error      one aggregated node per site: ε = y − TC(x̃) at every position
  rest       one aggregated node per site: all active features not selected
  inputs     top --n-in prefix tokens by |TE|, one "other tokens" node, x_t
Node effect   TE_u = first-order contribution of u to J through the real model (everything live):
              a_u W_dec[u] · ∂J/∂y   (error: Σ ε · ∂J/∂y, inputs: e · ∂J/∂e)
Direct edges  in the "MLP-frozen" real model (attention + RMSNorm live, every MLP output held at its value, so a
              path through an MLP must go through that MLP's nodes):
              w(u→v) = (source vector of u) · ∂s_v/∂(u's slot), where the target scalar s_v is in units of J
              (g = ∂J/∂y real, held constant; g_proj[p] = W_dec[v] · g[p], the per-unit effect of v on J):
                feature v:  Σ_{p∈v} g_proj[p] · a_v(x̃_p)   (= TE_v at the current point)
                error:      Σ_p g·mlp(x̃)[p] − Σ_{p,slot} a(x̃)·g_proj   (the MLP response the transcoder misses)
                rest:       Σ_{unselected} a(x̃)·g_proj
              D(u) = direct effect on J (MLP-frozen) — edge to the output
Graph effect  T_g(u) = D(u) + Σ_v w(u→v)  (all edges in J units). Splitting the total derivative at the first MLP
              a path meets makes T_g ≡ TE exactly (identity check). "Explained" = the
              same recursion through feature nodes only (error/rest per-unit effect set to 0): the share of each node's
              real effect carried by paths through selected, interpretable features.
Mechanism split (--mech, T073): every direct edge and D is also computed with gradients stopped through
              (1) action-expert attention probabilities, (2) also VLM attention probabilities, (3) also the RMSNorm
              scales. Telescoping gives an exact split of each first-order edge:
                qk_ae  = live − (1)      the source moves action-expert attention scores (QK)
                qk_vlm = (1) − (2)       ... moves VLM attention scores
                size   = (2) − (3)       ... changes a token's RMS (the norm's scale term)
                frozen = (3)             frozen attention + frozen norm scales: the local-replacement edge of
                                         prior work (what is carried, OV / residual), with the same transcoders
              Mixed paths are assigned in that order.
Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/graph_a.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np  # noqa: E402

from phase2b import DIMS, TC_ROOT, spearman, targets  # noqa: E402

P2B = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2b/run1"
N_PRE_SITES = 17  # VLM layer 17's MLP output never reaches the action expert


def fwd(parts: Any, fz: Any, k: int, x_t: Any, *, mlp: str = "live", fix_suf: bool = False,
        prefix_in: Any = None, edit: dict | None = None, grad: dict | None = None, record: dict | None = None,
        record_p: dict | None = None, det: tuple = (), skip: dict | None = None, kv: dict | None = None,
        chain: bool = False) -> Any:
    """π0.5 prefix + denoising step k from x_t.

    chain (T085): x_t is the initial noise x_0 and every denoising step runs from it (x ← x + dt · v, gradients
    flow through x); the final action chunk x_N is returned. Action-expert site keys become ("suf", step · 18 + L)
    (edit / grad / record / skip / record_p), so each step's MLPs are separate sites; k is ignored.

    mlp="live": real MLPs; mlp="frozen": every MLP output is the recorded value fz.pre_mlp / fz.suf_mlp[k] (a
    constant). fix_suf: action-expert attention patterns frozen to fz.suf_P[k]. edit: {("pre"|"suf", L): fn(y)}.
    grad: receives a zero leaf added to every MLP output (keys ("pre", L), ("suf", L)). record: MLP inputs x̃.
    record_p: action-expert attention probabilities per layer.
    skip: {("pre"|"suf", L): (W_eff, x̃₀)} skip transcoders (T077): with mlp="frozen" the MLP output becomes
    frozen + (x̃ − x̃₀) W_effᵀ, i.e. the skip map stays live and linear (paths through it are edges).
    det: stop gradients (values unchanged) through "suf_p" (action-expert attention probabilities), "pre_p" (VLM
    attention probabilities), "rms" (every RMSNorm scale).
    kv: KV-boundary target (T078) {"layers": [...], "pos": (a, b), "d": {L: (b − a, heads·head_dim)} | None,
    "rec": dict | None}: VLM values at those layers and positions are recorded ("rec") and / or projected on "d";
    the forward stops after the last of those layers and returns [[Σ_L ⟨v_L, d_L⟩]] (the action expert never runs).
    """
    import torch
    from lrm import _heads, _inv_rms, _merge, _modulation, _norm_ada, _norm_plain, suffix_masks
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

    lm, ae = parts.lm, parts.ae
    edit = edit or {}

    def inv(h_: Any, eps: float) -> Any:
        r = _inv_rms(h_, eps)
        return r.detach() if "rms" in det else r

    h = fz.prefix_embs if prefix_in is None else prefix_in
    cos, sin = lm.rotary_emb(h, fz.pre_pos)
    ks, vs = [], []
    acc = torch.zeros((), device=h.device)
    for i, layer in enumerate(lm.layers):
        att = layer.self_attn
        x = _norm_plain(layer.input_layernorm, h, inv(h, layer.input_layernorm.eps))
        q, kk, v = (_heads(pj, x, att.head_dim) for pj in (att.q_proj, att.k_proj, att.v_proj))
        q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
        s = torch.matmul(q, repeat_kv(kk, att.num_key_value_groups).transpose(2, 3)) * att.scaling
        p = torch.softmax(s + fz.pre_mask4d, dim=-1, dtype=torch.float32)
        if "pre_p" in det:
            p = p.detach()
        h = h + att.o_proj(_merge(torch.matmul(p, repeat_kv(v, att.num_key_value_groups))))
        ks.append(kk)
        vs.append(v)
        if kv is not None and i in kv["layers"]:
            a_, b_ = kv["pos"]
            vv_ = v[0].transpose(0, 1)[a_:b_].reshape(b_ - a_, -1)  # (positions, heads · head_dim)
            if kv.get("rec") is not None:
                kv["rec"][i] = vv_
            if kv.get("d") is not None:
                acc = acc + (vv_ * kv["d"][i]).sum()
            if i == max(kv["layers"]):
                return acc.reshape(1, 1)
        ln2 = layer.post_attention_layernorm
        xt = _norm_plain(ln2, h, inv(h, ln2.eps))
        if record is not None:
            record[("pre", i)] = xt
        y = layer.mlp(xt) if mlp == "live" else fz.pre_mlp[i]
        if mlp != "live" and skip and ("pre", i) in skip:
            y = y + (xt - skip[("pre", i)][1]) @ skip[("pre", i)][0].T
        if ("pre", i) in edit:
            y = edit[("pre", i)](y)
        if grad is not None:
            d = torch.zeros_like(y, requires_grad=True)
            grad[("pre", i)] = d
            y = y + d
        h = h + y

    def step(kk: int, x_in: Any, off: int) -> Any:
        """one denoising step kk of the action expert from x_in; site keys ("suf", off + L)."""
        b = x_in.shape[0]
        t = torch.full((b,), fz.times[kk], dtype=torch.float32, device=x_in.device)
        suf_embs, suf_pad, suf_att, cond = parts.embed_suffix(x_in, t)
        mask4d, pos = suffix_masks(fz.prefix_pad, suf_pad, suf_att)
        h = suf_embs.float()
        cos, sin = ae.rotary_emb(h, pos)
        for i, layer in enumerate(ae.layers):
            key = ("suf", off + i)
            att = layer.self_attn
            m1 = _modulation(layer.input_layernorm, cond)
            xx = _norm_ada(h, inv(h, layer.input_layernorm.eps), m1)
            q, kq, vv = (_heads(pj, xx, att.head_dim) for pj in (att.q_proj, att.k_proj, att.v_proj))
            q, kq = apply_rotary_pos_emb(q, kq, cos, sin)
            vall = repeat_kv(torch.cat([vs[i], vv], dim=2), att.num_key_value_groups)
            if fix_suf:
                p = fz.suf_P[kk][i]
            else:
                kall = repeat_kv(torch.cat([ks[i], kq], dim=2), att.num_key_value_groups)
                p = torch.softmax(torch.matmul(q, kall.transpose(2, 3)) * att.scaling + mask4d, dim=-1,
                                  dtype=torch.float32)
                if "suf_p" in det:
                    p = p.detach()
            if record_p is not None:
                record_p[off + i] = p
            h = h + att.o_proj(_merge(torch.matmul(p, vall))) * m1[2]
            m2 = _modulation(layer.post_attention_layernorm, cond)
            xt = _norm_ada(h, inv(h, layer.post_attention_layernorm.eps), m2)
            if record is not None:
                record[key] = xt
            y = layer.mlp(xt) if mlp == "live" else fz.suf_mlp[kk][i]
            if mlp != "live" and skip and key in skip:
                y = y + (xt - skip[key][1]) @ skip[key][0].T
            if key in edit:
                y = edit[key](y)
            if grad is not None:
                d = torch.zeros_like(y, requires_grad=True)
                grad[key] = d
                y = y + d
            h = h + y * m2[2]
        mf = _modulation(ae.norm, cond)
        out = _norm_ada(h, inv(h, ae.norm.eps), mf)[:, -parts.chunk_size :]
        return parts.action_out_proj(out.float())

    if not chain:
        return step(k, x_t, 0)
    x = x_t
    for kk in range(len(fz.times)):
        x = x + fz.dt * step(kk, x, kk * len(ae.layers))
    return x


def prune(adj: np.ndarray, out_row: np.ndarray, cand: np.ndarray, node_frac: float = 0.8,
          edge_frac: float = 0.98) -> tuple:
    """Influence pruning. adj[t, s]: direct edge s→t among nodes (DAG, topological order); out_row[s]: s→output.
    Candidates (feature nodes) are kept up to node_frac of their cumulative influence; other nodes always kept.
    Returns (node influence on the output, kept-node mask, edge scores (n+1, n), kept-edge mask)."""
    n = adj.shape[0]
    a = np.zeros((n + 1, n + 1))
    a[:n, :n] = np.abs(adj)
    a[n, :n] = np.abs(out_row)
    rs = a.sum(1, keepdims=True)
    an = np.divide(a, rs, out=np.zeros_like(a), where=rs > 0)
    infl = (an @ np.linalg.inv(np.eye(n + 1) - an))[n, :n]  # Σ_paths of normalized weights to the output
    ci = np.nonzero(cand)[0]
    order = ci[np.argsort(-infl[ci])]
    cum = np.cumsum(infl[order]) / max(infl[ci].sum(), 1e-12)
    keep = ~cand.copy()
    keep[order[: int(np.searchsorted(cum, node_frac)) + 1]] = True
    score = an[:, :n] * np.append(infl, 1.0)[:, None]
    score[~np.append(keep, True), :] = 0
    score[:, ~keep] = 0
    flat = np.sort(score[score > 0])[::-1]
    if not len(flat):
        return infl, keep, score, score > 0
    thr = flat[min(int(np.searchsorted(np.cumsum(flat) / flat.sum(), edge_frac)), len(flat) - 1)]
    return infl, keep, score, score >= thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--p2b", default=P2B, help="phase2b run dir (observations)")
    ap.add_argument("--obs", default="0,3,6,9", help="phase2b observation ids (one per suite by default)")
    ap.add_argument("--steps", default="0", help="denoising steps; 'f' = the final action chunk through all steps "
                    "(T085 chain graph: J on x_N, gradients through every step)")
    ap.add_argument("--targets", default="grip@mean,z@mean")
    ap.add_argument("--n-feat", type=int, default=500)
    ap.add_argument("--group", choices=("region", "pos"), default="region",
                    help="feature node = (site, feature, region) [cam1/cam2/text | all actions] or (site, feature, position)")
    ap.add_argument("--n-in", type=int, default=40)
    ap.add_argument("--n-check", type=int, default=40, help="edges and output effects checked by removal")
    ap.add_argument("--n-qk", type=int, default=5, help="top VLM features analysed for attention changes")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--tc-gpu", type=int, default=2)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--frames", default="", help="csv (obs, ep, frame, suite): custom observations instead of phase2b")
    ap.add_argument("--mech", action="store_true", help="split edges / D into qk_ae, qk_vlm, size, frozen parts")
    ap.add_argument("--wire", default="", help="csv (obs, file, call, instr, label, noise_key): rollout wire "
                    "observations (npz of image / image2 / state per policy call) with a given sentence (T076)")
    ap.add_argument("--wire-axes", default="", help="npz o<obs> -> (50, 7) unit direction for target 'axis': "
                    "J = -<v[:, :7], U> (+ = the action moves along U)")
    ap.add_argument("--check-scales", default="1", help="removal sizes α for the edge / output checks (T077): the "
                    "source is scaled by (1 − α); prediction = α · first-order edge")
    ap.add_argument("--kv-target", default="", help="T078 KV-boundary graph, 'L1,L2,..:a-b' (e.g. '12,13,14:256-512' "
                    "= wrist image tokens at VLM layers 12–14): target J = Σ ⟨v, d⟩ with d = unit(mean v_B − v_A) of "
                    "the wire columns instr_a / instr_b ('|'-separated B sentences) on the same observation; the "
                    "graph covers VLM sites below the last layer and the inputs only")
    ap.add_argument("--out-per-obs", action="store_true",
                    help="each observation's files go to <out>/o<obs:03d>/ (one process, several observations)")
    ap.add_argument("--save-te", type=int, default=0, help="T085: keep the top-N feature groups' TE per stream (VLM, "
                    "action expert) of every graph (te/<graph>.npz)")
    ap.add_argument("--tc-device", default="gpu", choices=("gpu", "cpu"),
                    help="cpu: transcoders live on the CPU and are moved to the model GPU one site at a time")
    args = ap.parse_args()
    kv_layers: list = []
    if args.kv_target:
        lay_, pos_ = args.kv_target.split(":")
        kv_layers = [int(x) for x in lay_.split(",")]
        kv_pos = tuple(int(x) for x in pos_.split("-"))
        args.n_qk = 0
        args.targets = "kv"
    out = Path(args.out)
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    single = args.tc_device == "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu) if single else f"{args.gpu},{args.tc_gpu}"  # cuda:0 model

    import pandas as pd
    import torch
    from collect import dataset_source, gpu_lock, noise_for, resolve_model
    from types import SimpleNamespace

    from lrm import Parts, prefix_masks, trace_forward
    from lrm_tc import freeze_tc, load_transcoders
    from transcoder import time_embedding
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    tg_all = {n: fn for n, _, fn in targets()}
    tg_all["close@exec"] = lambda v: -v[:10, 6].mean()  # velocity ≈ noise − action: + = toward closing (T073)
    tg_all["kv"] = lambda v: v.sum()  # T078: fwd already returns [[J]]
    # T085: the executed part (the first 10 of 50 chunk positions, --n-action-steps 10 in run_eval). Per step k the
    # velocity with the sign flipped (+ = the action grows: x ← x − 0.1 v); on the chain graph the final action itself
    tg_chain: dict = {}
    for dn_, d_ in DIMS.items():
        tg_all[f"{dn_}@exec"] = lambda v, d_=d_: -v[:10, d_].mean()
        tg_chain[f"{dn_}@exec"] = lambda a, d_=d_: a[:10, d_].mean()
    tnames = args.targets.split(",")
    steps = [-1 if s == "f" else int(s) for s in args.steps.split(",")]
    scales = [float(s) for s in args.check_scales.split(",")]
    axes = np.load(args.wire_axes) if args.wire_axes else None
    if args.wire:
        obs_tab = pd.read_csv(args.wire).set_index("obs")
        obs_tab["suite"] = obs_tab["label"]
        obs_tab["ep"] = obs_tab["noise_key"]
        obs_tab["frame"] = obs_tab["call"]
        args.obs = ",".join(str(i) for i in obs_tab.index) if args.obs == "0,3,6,9" else args.obs
    elif args.frames:
        obs_tab = pd.read_csv(args.frames).set_index("obs")
        args.obs = ",".join(str(i) for i in obs_tab.index) if args.obs == "0,3,6,9" else args.obs
    else:
        obs_tab = pd.read_csv(Path(args.p2b) / "interventions.csv", usecols=["obs", "ep", "frame", "suite"]) \
            .drop_duplicates("obs").set_index("obs")
    meta = json.loads((Path(args.tc_root) / "meta_gpu1.json").read_text())
    summary, edge_checks, d_checks, mech_checks = [], [], [], []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu] if single else [args.gpu, args.tc_gpu], allow_any=True)  # explicit instruction
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _post, _ep, _epo, tokenizer, _ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda",
                                                                 m["adapter"])
        if not args.wire:
            repo, root, rev = dataset_source(Path(args.out_root))
            ds_eps = sorted(int(e) for e in obs_tab.ep.unique()) if args.frames else meta["eval_episodes"]
            ds = LeRobotDataset(repo, root=root, revision=rev, episodes=ds_eps)
            cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        # GPU memory (T085 chain graphs): both lm_heads are never used here, and the vision tower / token embedding
        # only inside embed_prefix, so they live on the CPU outside it (embed_tokens is a separate copy of lm_head)
        pw = model.paligemma_with_expert
        for mod_ in (pw.paligemma.lm_head, getattr(pw.gemma_expert, "lm_head", None)):
            if mod_ is not None:
                mod_.to("cpu")
        emb_mods = [pw.paligemma.model.vision_tower, pw.paligemma.model.language_model.embed_tokens]

        def embed_prefix(*a_: Any) -> Any:
            for mod_ in emb_mods:
                mod_.to("cuda:0")
            # _preprocess_images puts images on the first parameter's device (the vision tower, parked on the CPU)
            a_ = tuple([t_.to("cuda:0") for t_ in x_] if isinstance(x_, list) else x_.to("cuda:0") for x_ in a_)
            r_ = model.embed_prefix(*a_)
            for mod_ in emb_mods:
                mod_.to("cpu")
            torch.cuda.empty_cache()
            return r_
        parts = Parts.from_model(model)
        tc_pre, tc_suf = load_transcoders(Path(args.tc_root), "cpu" if single else "cuda:1")
        tcs_step = {"pre": tc_pre, "suf": tc_suf}
        NL, NS = len(parts.ae.layers), parts.num_steps
        tcs_chain = {"pre": tc_pre, "suf": {kk * NL + L: tc for kk in range(NS) for L, tc in tc_suf.items()}}
        tcs = tcs_step
        steps = [NS if s_ < 0 else s_ for s_ in steps]  # k = NS: the chain graph on x_NS (the action chunk)
        resident: list = []

        def R(tc: Any) -> Any:
            """cpu mode: move this transcoder to the model GPU (keeping at most 2 there); else a no-op."""
            if not single or tc in resident:
                return tc
            tc.to("cuda:0")
            resident.append(tc)
            while len(resident) > 2:
                resident.pop(0).to("cpu")
            return tc

        def freeze_all(k: int) -> Any:
            ks_ = list(range(NS)) if k >= NS else [k]
            if not single:
                return freeze_tc(parts, fz, tc_pre, tc_suf, ks_)
            tf = freeze_tc(parts, fz, {}, {}, [])
            for L, tc in tc_pre.items():
                t1 = freeze_tc(parts, fz, {L: R(tc)}, {}, [])
                for f in ("pre_idx", "pre_on", "pre_act", "pre_err"):
                    getattr(tf, f).update(getattr(t1, f))
            for L, tc in tc_suf.items():
                t1 = freeze_tc(parts, fz, {}, {L: R(tc)}, ks_)
                for f in ("suf_idx", "suf_on", "suf_act", "suf_err"):
                    getattr(tf, f).update(getattr(t1, f))
            return tf
        cfg = policy.config

        for oi in [int(s) for s in args.obs.split(",")]:
            if args.out_per_obs:
                out = Path(args.out) / f"o{oi:03d}"
                (out / "graphs").mkdir(parents=True, exist_ok=True)
            o = obs_tab.loc[oi]
            ep, fr = int(o.ep), int(o.frame)
            if args.wire:  # rollout wire observation (as the policy server got it) + the given sentence
                wz = np.load(o.file)
                batch = {"observation.images.image": torch.from_numpy(wz["image"][fr]).permute(2, 0, 1).float()
                         .div(255)[None],
                         "observation.images.image2": torch.from_numpy(wz["image2"][fr]).permute(2, 0, 1).float()
                         .div(255)[None],
                         "observation.state": torch.from_numpy(wz["state"][fr]).float()[None], "task": [str(o.instr)]}
            else:
                idx = int(cols.index[(cols.episode_index == ep) & (cols.frame_index == fr)][0])
                batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
            task = batch["task"][0] if "task" in batch else ""
            KV: dict | None = None
            kv_info: dict = {}
            if kv_layers:  # d = unit(mean_B v − v_A) at the KV layers / positions, same observation, other sentences
                def pre_vals(instr: str) -> dict:
                    b2 = dict(batch)
                    b2["task"] = [instr]
                    rec_: dict = {}
                    with torch.no_grad():
                        ob2 = pre(b2)
                        im2, ma2 = policy._preprocess_images(ob2)
                        pe2, pp2, pa2 = embed_prefix(im2, ma2, ob2["observation.language.tokens"],
                                                           ob2["observation.language.attention_mask"])
                        m4, ps = prefix_masks(pp2, pa2)
                        fwd(parts, SimpleNamespace(prefix_embs=pe2.float(), pre_mask4d=m4, pre_pos=ps), 0, None,
                            kv=dict(layers=kv_layers, pos=kv_pos, rec=rec_))
                    return rec_
                vA = pre_vals(str(o.instr_a))
                vBs = [pre_vals(s_) for s_ in str(o.instr_b).split("|")]
                dv = {L: torch.stack([vb[L] for vb in vBs]).mean(0) - vA[L] for L in kv_layers}
                nrm = float(torch.sqrt(sum((dv[L] ** 2).sum() for L in kv_layers)))
                KV = dict(layers=kv_layers, pos=kv_pos, d={L: dv[L] / nrm for L in kv_layers})
                vX = pre_vals(task)
                proj = {nm_: float(sum((vv_[L] * KV["d"][L]).sum() for L in kv_layers))
                        for nm_, vv_ in (("A", vA), ("X", vX), *((f"B{j_}", vb) for j_, vb in enumerate(vBs)))}
                jB = float(np.mean([proj[f"B{j_}"] for j_ in range(len(vBs))]))
                kv_info = dict(J_A=proj["A"], J_B=jB, J_X=proj["X"], norm_dBA=nrm,
                               wp=(proj["X"] - proj["A"]) / (jB - proj["A"]))
            if axes is not None:
                U_ = torch.tensor(axes[f"o{oi}"], dtype=torch.float32, device="cuda:0")
                tg_all["axis"] = lambda v, U_=U_: -(v[:, :7] * U_).sum()
            noise = noise_for(np.array([ep]), np.array([fr]), (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
            with torch.no_grad():
                ob = pre(batch)
                images, img_masks = policy._preprocess_images(ob)
                tokens = ob["observation.language.tokens"]
                pe, ppad, patt = embed_prefix(images, img_masks, tokens,
                                                    ob["observation.language.attention_mask"])
            fz = trace_forward(parts, pe, ppad, patt, noise)
            lp = pe.shape[1]
            valid = fz.prefix_pad[0].cpu().numpy()
            text_off = lp - tokens.shape[1]
            tok_ids = tokens[0].tolist()

            def pos_label(stream: str, pos: int) -> tuple[str, str]:
                if stream == "suf":
                    return "action", f"a{pos}"
                if pos < text_off:
                    cam, r = divmod(pos, 256)
                    return f"cam{cam + 1}", f"cam{cam + 1} r{r // 16} c{r % 16}"
                return "text", repr(tokenizer.decode([tok_ids[pos - text_off]]))

            if args.group == "pos":
                grp_pre, grp_suf = np.array([str(p_) for p_ in range(lp)]), np.array([f"a{p_}" for p_ in range(cfg.chunk_size)])
            else:
                grp_pre = np.array([f"cam{p_ // 256 + 1}" if p_ < text_off else "text" for p_ in range(lp)])
                grp_suf = np.array(["act"] * cfg.chunk_size)
            for k in steps:
                chain = k >= NS
                if all((out / "graphs" / f"o{oi}_k{k}_{tn_}.json").exists() for tn_ in tnames):
                    log(f"obs {oi} k{k}: graphs exist, skipped")
                    continue
                tcs = tcs_chain if chain else tcs_step
                tf = freeze_all(k)
                acts = {("pre", L): (tf.pre_idx[L][0], tf.pre_act[L][0]) for L in range(N_PRE_SITES)}
                errs = {("pre", L): tf.pre_err[L][0] for L in range(N_PRE_SITES)}
                for kk_ in (range(NS) if chain else [k]):  # chain: AE site key = step · NL + layer
                    off_ = kk_ * NL if chain else 0
                    acts |= {("suf", off_ + L): (tf.suf_idx[(kk_, L)][0], tf.suf_act[(kk_, L)][0]) for L in range(NL)}
                    errs |= {("suf", off_ + L): tf.suf_err[(kk_, L)][0] for L in range(NL)}
                if KV is not None:  # only VLM sites below the last KV layer reach the target
                    acts = {kk: vv for kk, vv in acts.items() if kk[0] == "pre" and kk[1] < max(kv_layers)}
                    errs = {kk: vv for kk, vv in errs.items() if kk in acts}
                FW = partial(fwd, chain=True) if chain else (fwd if KV is None else partial(fwd, kv=KV))
                x_k = fz.x[0] if chain else fz.x[k]
                with torch.no_grad():  # exactness of the re-implementation
                    v0 = fz.x[NS][0] if chain else (fz.v[k][0] if KV is None else FW(parts, fz, k, x_k)[0])
                    ex_live = float((FW(parts, fz, k, x_k)[0] - v0).abs().max())
                    if KV is not None:
                        ex_live = abs(float(v0.sum()) - kv_info["J_X"])
                    fz_rec0: dict = {}
                    FW(parts, fz, k, x_k, mlp="frozen", record=fz_rec0)
                    SK = {(s_, L): ((R(tcs[s_][L]).W_skip / tcs[s_][L].x_sd[None]).to("cuda:0"), fz_rec0[(s_, L)])
                          for s_ in ("pre", "suf") for L in tcs[s_] if tcs[s_][L].cfg.skip and (s_, L) in fz_rec0}
                    F = partial(FW, skip=SK)
                    ex_froz = float((F(parts, fz, k, x_k, mlp="frozen")[0] - v0).abs().max())
                for tname in tnames:
                    fn = tg_chain[tname] if chain else tg_all[tname]
                    tt = time.time()
                    n_ec0, n_dc0 = len(edge_checks), len(d_checks)
                    # ---------------- node effects: real model, everything live
                    leaves: dict = {}
                    pin = fz.prefix_embs.clone().requires_grad_(True)
                    xin = x_k.clone().requires_grad_(True)
                    with torch.enable_grad():
                        v = FW(parts, fz, k, xin, prefix_in=pin, grad=leaves)[0]
                        J = fn(v)
                        keys = [kk for kk in leaves if kk in acts]
                        gs = torch.autograd.grad(J, [leaves[kk] for kk in keys] + [pin, xin], allow_unused=True)
                    g_site = {kk: g[0] for kk, g in zip(keys, gs[: len(keys)], strict=True)}
                    g_in, g_x = gs[len(keys)][0], gs[len(keys) + 1]
                    if g_x is None:  # KV target: x_t never reached
                        g_x = torch.zeros_like(x_k)
                    # ---------------- per-slot node effects; features grouped into nodes (feature × region)
                    gproj: dict = {}  # site -> (n_pos, k) W_dec[f] · ∂J/∂y at each active slot (cuda:1)
                    rows = []
                    for (s_, L), (fidx, fact) in acts.items():
                        tc = R(tcs[s_][L])
                        gp = torch.gather(g_site[(s_, L)].to(tc.W_dec.device) @ tc.W_dec.T, 1, fidx) * (fact > 0)
                        gproj[(s_, L)] = gp.to("cuda:0") if single else gp
                        pp, ss = np.nonzero(fact.cpu().numpy() > 0)
                        rows.append(pd.DataFrame(dict(
                            stream=s_, layer=L, pos=pp, slot=ss, feature=fidx.cpu().numpy()[pp, ss],
                            act=fact.cpu().numpy()[pp, ss], te=(gp * fact).cpu().numpy()[pp, ss],
                            group=(grp_pre if s_ == "pre" else grp_suf)[pp])))
                    allf = pd.concat(rows, ignore_index=True)
                    # basis-free site totals per region (T076): Σ all active features and the error, per (site, region)
                    site_region = []
                    for (s_, L) in acts:
                        gr_ = grp_pre if s_ == "pre" else grp_suf
                        fe_ = allf[(allf.stream == s_) & (allf.layer == L)].groupby("group").te.sum()
                        ee_ = (errs[(s_, L)] * g_site[(s_, L)]).sum(-1).cpu().numpy()
                        for gname in np.unique(gr_):
                            site_region.append(dict(stream=s_, layer=L, group=str(gname),
                                                    te_feat=float(fe_.get(gname, 0.0)),
                                                    te_err=float(ee_[gr_[: len(ee_)] == gname].sum())))
                    gkeys = ["stream", "layer", "feature", "group"]
                    grp = allf.groupby(gkeys, sort=False).agg(te=("te", "sum"), act=("act", "sum"),
                                                              n_pos=("pos", "size")).reset_index()
                    selF = grp.assign(a=grp.te.abs()).nlargest(args.n_feat, "a").drop(columns="a")
                    selF["kind"] = "feat"
                    agg = []
                    for (s_, L) in acts:
                        agg.append(dict(kind="err", stream=s_, layer=L, te=float((errs[(s_, L)] * g_site[(s_, L)]).sum())))
                        agg.append(dict(kind="rest", stream=s_, layer=L))  # te filled below
                    ite = (fz.prefix_embs[0] * g_in).sum(-1).cpu().numpy()
                    vin = np.nonzero(valid)[0]
                    top_in = vin[np.argsort(-np.abs(ite[vin]))][: args.n_in]
                    other_in = np.setdiff1d(vin, top_in)
                    ins = [dict(kind="in", stream="pre", layer=-1, pos=int(p_), te=float(ite[p_])) for p_ in top_in]
                    ins.append(dict(kind="inrest", stream="pre", layer=-1, te=float(ite[other_in].sum())))
                    xte = float((x_k * g_x).sum())
                    sel = pd.concat([selF, pd.DataFrame(agg), pd.DataFrame(ins),
                                     pd.DataFrame([dict(kind="x", stream="suf", layer=-1, te=xte)])], ignore_index=True)
                    sel["order"] = np.where(sel.stream == "pre", sel.layer, 100 + sel.layer)
                    sel.loc[sel.kind == "x", "order"] = 99
                    sel = sel.sort_values(["order", "kind", "pos", "group"]).reset_index(drop=True)
                    sel["node"] = np.arange(len(sel))
                    n = len(sel)
                    kinds = sel.kind.to_numpy()
                    feats = np.nonzero(kinds == "feat")[0]
                    allf = allf.merge(sel.loc[feats, [*gkeys, "node"]].astype({"feature": int, "layer": int}),
                                      on=gkeys, how="left")
                    allf["node"] = allf.node.fillna(-1).astype(int)
                    nid = {(r.kind, r.stream, int(r.layer)): int(r.node) for r in sel.itertuples() if r.kind in ("err", "rest")}

                    # per-site structures: selected-node decoder rows (M: node × position weights), unselected mask
                    site_st: dict = {}
                    for (s_, L), (fidx, fact) in acts.items():
                        tc = R(tcs[s_][L])
                        here = allf[(allf.stream == s_) & (allf.layer == L)]
                        hs = here[here.node >= 0]
                        ids = np.sort(hs.node.unique())
                        loc = {v_: i_ for i_, v_ in enumerate(ids)}
                        M = torch.zeros(len(ids), fidx.shape[0], device="cuda:0")
                        if len(ids):
                            M[torch.tensor([loc[v_] for v_ in hs.node], device="cuda:0"),
                              torch.tensor(hs.pos.to_numpy(), device="cuda:0")] = \
                                torch.tensor(hs.act.to_numpy(), dtype=torch.float32, device="cuda:0")
                        fsel = sel.loc[ids, "feature"].astype(int).to_numpy() if len(ids) else np.zeros(0, int)
                        unsel = fact > 0
                        if len(hs):
                            unsel[torch.tensor(hs.pos.to_numpy(), device=unsel.device),
                                  torch.tensor(hs.slot.to_numpy(), device=unsel.device)] = False
                        z = torch.zeros(fidx.shape[0], tc.cfg.n_feat, device=tc.W_dec.device)
                        z.scatter_(1, fidx, fact)
                        site_st[(s_, L)] = dict(
                            ids=ids, M=M, feat=fsel, W=tc.W_dec[torch.tensor(fsel, device=tc.W_dec.device)].to("cuda:0"),
                            Yf=(z @ tc.W_dec).to("cuda:0"), unsel=unsel, rest=nid[("rest", s_, L)], err=nid[("err", s_, L)])
                        sel.loc[nid[("rest", s_, L)], "te"] = float((gproj[(s_, L)].to(fact.device) * fact * unsel).sum())
                    in_ids = sel.index[kinds == "in"].to_numpy()
                    in_pos = torch.tensor(sel.loc[in_ids, "pos"].astype(int).to_numpy(), device="cuda:0")
                    inrest_id = int(np.nonzero(kinds == "inrest")[0][0])
                    x_id = int(np.nonzero(kinds == "x")[0][0])
                    other_t = torch.tensor(other_in, device="cuda:0")
                    emb = fz.prefix_embs[0]

                    def contrib(grads: dict) -> np.ndarray:
                        """first-order contribution of every node (as a source) given gradients at MLP outputs / inputs."""
                        row = np.zeros(n)
                        for key, st in site_st.items():
                            if key not in grads:
                                continue
                            G = grads[key]
                            tot = float((G * st["Yf"]).sum(dtype=torch.float64))
                            if len(st["ids"]):
                                c = ((st["M"] @ G) * st["W"]).sum(-1).double().cpu().numpy()
                                row[st["ids"]] = c
                                tot -= float(c.sum())
                            row[st["rest"]] = tot
                            row[st["err"]] = float((G * errs[key]).sum(dtype=torch.float64))
                        if "in" in grads:
                            row[in_ids] = (grads["in"][in_pos] * emb[in_pos]).sum(-1).double().cpu().numpy()
                            row[inrest_id] = float((grads["in"][other_t] * emb[other_t]).sum(dtype=torch.float64))
                        if "x" in grads:
                            row[x_id] = float((grads["x"] * x_k).sum(dtype=torch.float64))
                        return row

                    te_real = sel.te.to_numpy().astype(float)
                    te_chk = contrib({**g_site, "in": g_in, "x": g_x})  # same formula on the live gradients
                    te_chk_err = float(np.abs(te_chk - te_real).max() / np.abs(te_real).max())

                    # ---------------- linear target scalars s_t (J-projected, per-unit effect on J = 1)
                    def enc_eff(tc: Any, kk_: int) -> Any:  # ∂pre_acts/∂x̃ = W_enc · diag(scale), at step kk_
                        sc = 1 / tc.x_sd
                        if tc.cfg.film:
                            tv = torch.full((1,), fz.times[kk_], device=tc.W_enc.device)
                            sc = sc * (1 + tc.film(time_embedding(tv, tc.cfg.t_dim)).chunk(2, dim=-1)[0][0])
                        return sc

                    cot: dict = {}  # node -> (site, positions tensor | None, cotangent on x̃ rows)
                    cot_y: dict = {}  # SAE nodes (T079): node -> cotangent on the MLP-output rows (for removal checks)
                    site_jac: list = []  # T077: real-MLP vs transcoder VJP of ∂J/∂y at each site (active set fixed)
                    for (s_, L), st in site_st.items():
                        tc = R(tcs[s_][L])
                        dev = tc.W_enc.device
                        assert not (chain and s_ == "pre" and tc.cfg.film)
                        sc = enc_eff(tc, L // NL if chain and s_ == "suf" else min(k, NS - 1))
                        fidx, fact = acts[(s_, L)]
                        gp = gproj[(s_, L)]
                        here = allf[(allf.stream == s_) & (allf.layer == L) & (allf.node >= 0)]
                        layer_ = parts.lm.layers[L] if s_ == "pre" else parts.ae.layers[L % NL]
                        x0_ = fz_rec0[(s_, L)].detach()

                        def mlp_vjp(cy: Any) -> Any:  # SAE: a cotangent on the MLP output → on its input x̃
                            with torch.enable_grad():
                                xd_ = x0_.clone().requires_grad_(True)
                                return torch.autograd.grad((layer_.mlp(xd_)[0] * cy.to(xd_.device)).sum(), xd_)[0][0]

                        for v_, hv in here.groupby("node"):
                            pv = torch.tensor(hv.pos.to_numpy(), device=dev)
                            w = tc.W_enc[int(hv.feature.iloc[0])] * sc
                            rows_ = (gp.to(dev)[pv, torch.tensor(hv.slot.to_numpy(), device=dev)][:, None] * w[None]).to(dev)
                            if tc.cfg.sae:
                                full_ = torch.zeros(fidx.shape[0], rows_.shape[1], device=dev)
                                full_[pv] = rows_
                                cot_y[v_] = rows_
                                rows_ = mlp_vjp(full_).to(dev)[pv]
                            cot[v_] = ((s_, L), pv, rows_)
                        z = torch.zeros(fidx.shape[0], tc.cfg.n_feat, device=dev)
                        gpd, fidd = gp.to(dev), fidx.to(dev)
                        c_rest = (z.scatter(1, fidd, gpd * st["unsel"].to(dev)) @ tc.W_enc) * sc
                        c_all = (z.scatter(1, fidd, gpd) @ tc.W_enc) * sc
                        if tc.cfg.sae:  # the SAE reads the MLP output: its responses pass through the MLP Jacobian
                            c_rest, c_all = mlp_vjp(c_rest).to(dev), mlp_vjp(c_all).to(dev)
                        with torch.enable_grad():
                            xd = fz_rec0[(s_, L)].detach().clone().requires_grad_(True)
                            c_mlp = torch.autograd.grad((layer_.mlp(xd) * g_site[(s_, L)][None]).sum(), xd)[0][0]
                        if tc.cfg.skip:  # the skip map's VJP: its paths stay live in the frozen model
                            c_all = c_all + (g_site[(s_, L)].to(dev) @ tc.W_skip) / tc.x_sd
                        cot[st["rest"]] = ((s_, L), None, c_rest)
                        cot[st["err"]] = ((s_, L), None, c_mlp.to(dev) - c_all)
                        cm_ = c_mlp.to(dev)
                        cs_, ts_ = cm_ * tc.x_sd, c_all * tc.x_sd  # per unit of typical input variation
                        site_jac.append(dict(stream=s_, layer=L, n_mlp=float(cm_.norm()), n_tc=float(c_all.norm()),
                                             n_err=float((cm_ - c_all).norm()),
                                             cos=float((cm_ * c_all).sum() / (cm_.norm() * c_all.norm() + 1e-30)),
                                             s_mlp=float(cs_.norm()), s_tc=float(ts_.norm()), s_err=float((cs_ - ts_).norm()),
                                             s_cos=float((cs_ * ts_).sum() / (cs_.norm() * ts_.norm() + 1e-30)),
                                             n_y=float(g_site[(s_, L)].norm())))
                    del z, c_rest, c_all

                    # ---------------- direct edges in the MLP-frozen real model
                    def frozen_pass(det: tuple, adj_out: np.ndarray | None) -> np.ndarray:
                        """output row (D) and, if adj_out is given, every target's row; locals freed on return."""
                        dl: dict = {}
                        rec: dict = {}
                        pin = fz.prefix_embs.clone().requires_grad_(True)
                        xin = x_k.clone().requires_grad_(True)
                        with torch.enable_grad():
                            v = F(parts, fz, k, xin, mlp="frozen", det=det, prefix_in=pin, grad=dl, record=rec)[0]
                            lk = list(dl)
                            leaf_list = [dl[kk] for kk in lk] + [pin, xin]

                            def grads_of(T: Any) -> dict:
                                gg = torch.autograd.grad(T, leaf_list, retain_graph=True, allow_unused=True)
                                d = {kk: g[0] for kk, g in zip(lk, gg[: len(lk)], strict=True) if g is not None}
                                if gg[len(lk)] is not None:
                                    d["in"] = gg[len(lk)][0]
                                if gg[len(lk) + 1] is not None:
                                    d["x"] = gg[len(lk) + 1]
                                return d

                            row = contrib(grads_of(fn(v)))
                            if adj_out is not None:
                                xs = {key: rec[key][0] for key in site_st}
                                for vi, (key, pv, c) in cot.items():
                                    xk = xs[key].to(c.device)
                                    T = (xk * c).sum() if pv is None else (xk[pv.to(c.device)] * c).sum()
                                    adj_out[vi] = contrib(grads_of(T))
                        return row

                    adj = np.zeros((n, n))
                    D = frozen_pass((), adj)
                    MECH = (("noqk_ae", ("suf_p",)), ("noqk", ("suf_p", "pre_p")), ("frozen", ("suf_p", "pre_p", "rms")))
                    madj: dict = {}
                    mD: dict = {}
                    for mname, det in MECH:
                        if args.mech or mname == "noqk_ae":
                            madj[mname] = np.zeros((n, n)) if args.mech else None
                            mD[mname] = frozen_pass(det, madj[mname])
                    Dq = mD["noqk_ae"]
                    mparts: dict = {}
                    if args.mech:  # telescoping split, exact: live = qk_ae + qk_vlm + size + frozen
                        mparts = {"qk_ae": (adj - madj["noqk_ae"], D - mD["noqk_ae"]),
                                  "qk_vlm": (madj["noqk_ae"] - madj["noqk"], mD["noqk_ae"] - mD["noqk"]),
                                  "size": (madj["noqk"] - madj["frozen"], mD["noqk"] - mD["frozen"]),
                                  "frozen": (madj["frozen"], mD["frozen"])}

                    # ---------------- identity (exact first-order decomposition) and explained part
                    tg_full = D + adj.sum(0)
                    pu_ok = np.abs(te_real) > 1e-12

                    def graph_explained(mask: np.ndarray | None = None) -> np.ndarray:
                        """recursion through selected feature nodes only (error / rest per-unit effect 0)."""
                        m_ = np.ones(n, bool) if mask is None else mask
                        tg_ = np.zeros(n)
                        pu = np.zeros(n)
                        for i_ in range(n - 1, -1, -1):
                            if m_[i_]:
                                tg_[i_] = D[i_] + float((adj[:, i_] * pu).sum())
                            if kinds[i_] == "feat" and pu_ok[i_]:
                                pu[i_] = tg_[i_] / te_real[i_]
                        return tg_

                    tg_expl = graph_explained()
                    cand = kinds == "feat"
                    infl, keep, escore, ekeep = prune(adj, D, cand)
                    tg_pruned = graph_explained(keep)
                    fm = kinds == "feat"
                    vlm_m = fm & (sel.stream.to_numpy() == "pre")
                    ae_m = fm & (sel.stream.to_numpy() == "suf")

                    def agree(a: np.ndarray, b: np.ndarray) -> dict:
                        return dict(spearman=spearman(np.abs(a), np.abs(b)), pearson=float(np.corrcoef(a, b)[0, 1]),
                                    ratio=float(np.median(np.abs(a) / np.clip(np.abs(b), 1e-12, None))))

                    nzm = np.abs(te_real) > 1e-3 * np.abs(te_real).max()
                    rel = np.abs(tg_full - te_real)[nzm] / np.abs(te_real)[nzm]
                    ident_rel, ident_rel_med = float(rel.max()), float(np.median(rel))

                    def expl_share(tg_: np.ndarray, mask: np.ndarray) -> float:
                        return float(np.sum(np.sign(te_real[mask]) * tg_[mask]) / max(np.abs(te_real[mask]).sum(), 1e-12))

                    # where do the downstream effects of feature nodes go (|edge| mass by target kind)
                    tgt = np.vstack([adj, D[None]])
                    mass = np.abs(tgt[:, fm])
                    tk = np.append(kinds, "out")
                    compl = {kk: float(mass[tk == kk].sum() / mass.sum()) for kk in ("out", "feat", "err", "rest")}

                    # ---------------- checks by actual removal in the MLP-frozen real model
                    def removal_edit(i_: int, scale: float = 1.0) -> dict:
                        r = sel.loc[i_]
                        hv = allf[allf.node == i_]
                        vec = tcs[r.stream][int(r.layer)].W_dec[int(r.feature)].to("cuda:0")
                        pv = torch.tensor(hv.pos.to_numpy(), device="cuda:0")
                        av = torch.tensor(hv.act.to_numpy(), dtype=torch.float32, device="cuda:0")

                        def f(y: Any) -> Any:
                            y = y.clone()
                            y[0, pv] = y[0, pv] - scale * av[:, None] * vec[None]
                            return y

                        return {(r.stream, int(r.layer)): f}

                    nz = [(t_, s_) for t_ in feats for s_ in np.nonzero(adj[t_])[0] if kinds[s_] == "feat"]
                    nz.sort(key=lambda ts: -abs(adj[ts]))
                    pick = nz[: args.n_check // 2]
                    rest_e = nz[args.n_check // 2 :]
                    if rest_e:
                        pick += [rest_e[i_] for i_ in rng.choice(len(rest_e), min(args.n_check // 2, len(rest_e)),
                                                                 replace=False)]
                    with torch.no_grad():
                        for t_, s_ in pick:
                            key, pv, c = cot[t_]
                            for sc_ in scales:
                                rec = {}
                                F(parts, fz, k, x_k, mlp="frozen", edit=removal_edit(s_, sc_), record=rec)
                                dx = (rec[key][0] - fz_rec0[key][0]).to(c.device)
                                act_live = float((dx[pv.to(c.device)] * c).sum()) / sc_
                                if t_ in cot_y:  # SAE target: its pre-activation moves through the real MLP
                                    lay_ = parts.lm.layers[key[1]] if key[0] == "pre" else parts.ae.layers[key[1] % NL]
                                    x0r = fz_rec0[key][0][pv]
                                    dy_ = lay_.mlp((x0r + dx[pv.to(c.device)].to(x0r.device))[None])[0] - lay_.mlp(x0r[None])[0]
                                    act_live = float((dy_.to(c.device) * cot_y[t_]).sum()) / sc_
                                edge_checks.append(dict(obs=oi, k=k, target=tname, src_stream=sel.stream[s_],
                                                        dst_stream=sel.stream[t_], src_layer=int(sel.layer[s_]),
                                                        dst_sae=bool(t_ in cot_y),
                                                        dst_layer=int(sel.layer[t_]), scale=sc_, pred=-adj[t_, s_],
                                                        actual=act_live,
                                                        **({f"pred_{pn}": -A_[t_, s_] for pn, (A_, _D) in mparts.items()})))
                            if args.mech and sel.stream[s_] == "pre" and sel.stream[t_] == "suf":
                                rec = {}
                                F(parts, fz, k, x_k, mlp="frozen", edit=removal_edit(s_), record=rec)
                                act_live = float(((rec[key][0] - fz_rec0[key][0]).to(c.device)[pv.to(c.device)] * c).sum())
                                rec = {}
                                F(parts, fz, k, x_k, mlp="frozen", fix_suf=True, edit=removal_edit(s_), record=rec)
                                dx = (rec[key][0] - fz_rec0[key][0]).to(c.device)
                                mech_checks.append(dict(obs=oi, k=k, target=tname, kind="vlm>ae edge",
                                                        pred=-mparts["qk_ae"][0][t_, s_],
                                                        actual=act_live - float((dx[pv.to(c.device)] * c).sum())))
                        top_d = feats[np.argsort(-np.abs(D[feats]))][: args.n_check // 2]
                        rnd = rng.choice(np.setdiff1d(feats, top_d), min(args.n_check // 2, len(feats) - len(top_d)),
                                         replace=False)
                        for i_ in [*top_d, *rnd]:
                            for sc_ in scales:
                                dv = F(parts, fz, k, x_k, mlp="frozen", edit=removal_edit(i_, sc_))[0] - v0
                                d_checks.append(dict(obs=oi, k=k, target=tname, stream=sel.stream[i_],
                                                     layer=int(sel.layer[i_]), scale=sc_, pred=-D[i_],
                                                     actual=float(fn(dv)) / sc_))
                            if args.mech and sel.stream[i_] == "pre" and KV is None:
                                dvf = F(parts, fz, k, x_k, mlp="frozen", fix_suf=True, edit=removal_edit(i_))[0] \
                                    - fz.v[k][0]
                                mech_checks.append(dict(obs=oi, k=k, target=tname, kind="vlm>out",
                                                        pred=-mparts["qk_ae"][1][i_],
                                                        actual=float(fn(dv)) - float(fn(dvf))))

                        # ---------------- QK: where do top VLM features move action-expert attention
                        qk_info = []
                        vlm_f = np.nonzero(vlm_m)[0]
                        for i_ in vlm_f[np.argsort(-np.abs(te_real[vlm_f]))][: 0 if chain else args.n_qk]:
                            rp: dict = {}
                            F(parts, fz, k, x_k, mlp="frozen", edit=removal_edit(i_), record_p=rp)
                            moves = []
                            for L_ in range(18):
                                dp = (fz.suf_P[k][L_][0] - rp[L_][0]).mean(1)  # (heads, keys): presence − removed
                                top3 = np.argsort(-dp.abs().flatten().cpu().numpy())[:3]
                                for hh, kk_ in zip(*np.unravel_index(top3, dp.shape), strict=True):
                                    moves.append((float(dp[hh, kk_]), L_, int(hh), int(kk_)))
                            moves.sort(key=lambda m_: -abs(m_[0]))
                            qk_info.append(dict(
                                node=int(i_), te=float(te_real[i_]), d=float(D[i_]), d_qkfix=float(Dq[i_]),
                                moves=[dict(dp=dp_, ae_layer=L_, head=hh,
                                            key=pos_label("pre", kk_)[1] if kk_ < lp else f"a{kk_ - lp}")
                                       for dp_, L_, hh, kk_ in moves[:8]]))

                    # ---------------- save graph
                    node_out = []
                    for i_, r in sel.iterrows():
                        sname = "VLM" if r.stream == "pre" else "AE"
                        lname = f"{int(r.layer) % NL}@k{int(r.layer) // NL}" if chain and r.stream == "suf" and r.layer >= 0 \
                            else f"{int(r.layer)}"
                        top_pos = []
                        if r.kind == "feat":
                            hv = allf[allf.node == i_]
                            hv = hv.loc[hv.te.abs().sort_values(ascending=False).index[:5]]
                            top_pos = [dict(pos=int(q.pos), label=pos_label(r.stream, int(q.pos))[1], te=float(q.te))
                                       for q in hv.itertuples()]
                            lab = f"{sname}{lname} f{int(r.feature)} @{r.group}"
                        elif r.kind == "in":
                            lab = pos_label("pre", int(r.pos))[1]
                        else:
                            lab = {"err": f"error {sname}{lname}", "rest": f"other feats {sname}{lname}",
                                   "inrest": "other tokens", "x": "x_0 (noise)" if chain else "x_t"}[r.kind]
                        node_out.append(dict(
                            id=int(i_), kind=r.kind, stream=r.stream, layer=int(r.layer), label=lab,
                            group=None if r.kind != "feat" else r.group,
                            feature=None if r.kind != "feat" else int(r.feature),
                            n_pos=None if r.kind != "feat" else int(r.n_pos),
                            act=None if r.kind != "feat" else float(r.act), te=float(r.te), d=float(D[i_]),
                            d_qkfix=float(Dq[i_]), te_explained=float(tg_expl[i_]), influence=float(infl[i_]),
                            kept=bool(keep[i_]), top_pos=top_pos,
                            d_mech={pn: float(D_[i_]) for pn, (_A, D_) in mparts.items()} or None))
                    edges_out = [dict(src=int(s_), dst=int(t_), w=float(adj[t_, s_]), score=float(escore[t_, s_]))
                                 for t_, s_ in zip(*np.nonzero(ekeep[:n]), strict=True)]
                    edges_out += [dict(src=int(s_), dst="out", w=float(D[s_]), score=float(escore[n, s_]))
                                  for s_ in np.nonzero(ekeep[n])[0]]
                    mech_sum: dict = {}
                    if args.mech:
                        for e in edges_out:
                            for pn, (A_, D_) in mparts.items():
                                e[pn] = float(D_[e["src"]] if e["dst"] == "out" else A_[e["dst"], e["src"]])
                        inm = np.isin(kinds, ["in", "inrest"])
                        vall = np.isin(kinds, ["feat", "err", "rest"]) & (sel.stream.to_numpy() == "pre")
                        for sn, sm in (("vlm", vlm_m), ("ae", ae_m), ("in", inm), ("vlmall", vall)):
                            for dn, dm in (("vlm", vlm_m), ("ae", ae_m), ("out", None)):
                                live_ = D[sm] if dm is None else adj[np.ix_(dm, sm)]
                                tot = float(np.abs(live_).sum())
                                if tot < 1e-12:
                                    continue
                                sg = np.sign(live_)
                                r_ = {"mass": tot, "net": float(live_.sum())}
                                for pn, (A_, D_) in mparts.items():
                                    part = D_[sm] if dm is None else A_[np.ix_(dm, sm)]
                                    r_[pn] = float((part * sg).sum() / tot)
                                    r_["abs_" + pn] = float(np.abs(part).sum() / tot)
                                    r_["net_" + pn] = float(part.sum())  # signed sum: do the parts cancel?
                                mech_sum[f"{sn}>{dn}"] = r_
                    qk_share = float(np.abs(D[vlm_m] - Dq[vlm_m]).sum() / max(np.abs(D[vlm_m]).sum(), 1e-12))
                    ft = allf.te.abs()
                    info = dict(
                        obs=oi, ep=ep, frame=fr, suite=o.suite, task=task, k=k, target=tname, group_mode=args.group,
                        J=float(fn(v0)), exact_live=ex_live, exact_frozen=ex_froz, kv=kv_info or None,
                        n_nodes=n, n_feat=int(fm.sum()), n_vlm_feat=int(vlm_m.sum()), n_kept=int((keep & fm).sum()),
                        n_kept_vlm=int((keep & vlm_m).sum()), n_kept_ae=int((keep & ae_m).sum()),
                        n_edges_kept=len(edges_out), identity_rel_max=ident_rel, identity_rel_med=ident_rel_med,
                        explained_vlm=expl_share(tg_expl, vlm_m), explained_ae=expl_share(tg_expl, ae_m),
                        explained_vlm_pruned=expl_share(tg_pruned, vlm_m & keep),
                        explained_ae_pruned=expl_share(tg_pruned, ae_m & keep),
                        explained_vs_real_vlm=agree(tg_expl[vlm_m], te_real[vlm_m]) if vlm_m.sum() > 2 else None,
                        explained_vs_real_ae=agree(tg_expl[ae_m], te_real[ae_m]) if ae_m.sum() > 2 else None,
                        feat_edge_mass=compl, vlm_direct_qk_share=qk_share,
                        sel_te_share_vlm=float(np.abs(te_real[vlm_m]).sum() / grp[grp.stream == "pre"].te.abs().sum()),
                        sel_te_share_ae=float(np.abs(te_real[ae_m]).sum() / max(grp[grp.stream == "suf"].te.abs().sum(),
                                                                                1e-12)),
                        slot_te_vlm=float(ft[allf.stream == "pre"].sum()), slot_te_ae=float(ft[allf.stream == "suf"].sum()),
                        group_te_vlm=float(grp[grp.stream == "pre"].te.abs().sum()),
                        group_te_ae=float(grp[grp.stream == "suf"].te.abs().sum()),
                        err_te_vlm=float(np.abs(te_real[(kinds == "err") & (sel.stream.to_numpy() == "pre")]).sum()),
                        err_te_ae=float(np.abs(te_real[(kinds == "err") & (sel.stream.to_numpy() == "suf")]).sum()),
                        in_te_sum=float(ite[vin].sum()), x_te=xte, te_formula_check=te_chk_err, wall_s=time.time() - tt,
                        mech=mech_sum or None,
                        mech_split_err=float(max(np.abs(sum(A_ for A_, _D in mparts.values()) - adj).max(),
                                                 np.abs(sum(D_ for _A, D_ in mparts.values()) - D).max()))
                        if mparts else None)
                    (out / "graphs" / f"o{oi}_k{k}_{tname}.json").write_text(json.dumps(
                        dict(info=info, nodes=node_out, edges=edges_out, qk=qk_info, site_region=site_region,
                             site_jac=site_jac, tokens=[dict(pos=int(p_), label=pos_label("pre", int(p_))[1],
                                                             te=float(ite[p_])) for p_ in vin if p_ >= text_off]),
                        indent=0))
                    summary.append({kk: (json.dumps(vv) if isinstance(vv, dict) else vv) for kk, vv in info.items()})
                    if args.save_te:
                        (out / "te").mkdir(exist_ok=True)
                        ga_ = grp.assign(a=grp.te.abs())  # top N per stream (VLM, action expert)
                        gt_ = pd.concat([ga_[ga_.stream == s_].nlargest(args.save_te, "a") for s_ in ("pre", "suf")])
                        np.savez_compressed(out / "te" / f"o{oi}_k{k}_{tname}.npz", vlm=(gt_.stream == "pre").to_numpy(),
                                            layer=gt_.layer.to_numpy(np.int16), feature=gt_.feature.to_numpy(np.int32),
                                            groups=np.array(gn_ := sorted(gt_.group.astype(str).unique())),
                                            group=gt_.group.astype(str).map({g_: i_ for i_, g_ in enumerate(gn_)})
                                            .to_numpy(np.int16), te=gt_.te.to_numpy(np.float32),
                                            act=gt_.act.to_numpy(np.float32), n_pos=gt_.n_pos.to_numpy(np.int16),
                                            tot_vlm=float(grp[grp.stream == "pre"].te.abs().sum()),
                                            tot_ae=float(grp[grp.stream == "suf"].te.abs().sum()))
                    for fname_, rows_ in (("summary.csv", summary[-1:]), ("edge_checks.csv", edge_checks[n_ec0:]),
                                          ("output_checks.csv", d_checks[n_dc0:])):  # appended per graph (resume)
                        if rows_:
                            pd.DataFrame(rows_).to_csv(out / fname_, mode="a", index=False,
                                                       header=not (out / fname_).exists())
                    del cot, site_st, gproj, g_site, gs, leaves, v, J, pin, xin
                    torch.cuda.empty_cache()
                    log(f"obs {oi} ({o.suite}) k{k} {tname}: {n} nodes; identity rel max {ident_rel:.1e} (med "
                        f"{ident_rel_med:.1e}); sel |TE| share VLM {info['sel_te_share_vlm']:.2f} AE "
                        f"{info['sel_te_share_ae']:.2f}; explained VLM {info['explained_vlm']:.2f} AE "
                        f"{info['explained_ae']:.2f}; kept feats {info['n_kept']} (VLM {info['n_kept_vlm']}); "
                        f"feat edge mass {json.dumps({kk: round(vv, 2) for kk, vv in compl.items()})}; VLM direct QK "
                        f"{qk_share:.2f} ({time.time() - tt:.0f}s, peak "
                        f"{torch.cuda.max_memory_allocated(0) / 2**30:.1f}/"
                        f"{0 if single else torch.cuda.max_memory_allocated(1) / 2**30:.1f} GiB)"
                        + (" mech " + json.dumps({kk: round(vv["qk_ae"], 2) for kk, vv in mech_sum.items()})
                           if mech_sum else ""))

        if not (out / "edge_checks.csv").exists() or not (out / "output_checks.csv").exists():
            log("no checks (nothing new)")
            return
        ec, dc = pd.read_csv(out / "edge_checks.csv"), pd.read_csv(out / "output_checks.csv")
        if mech_checks:
            pd.DataFrame(mech_checks).to_csv(out / "mech_checks.csv", index=False)

        def chk(df: Any, by: list) -> Any:
            return df.groupby(by).apply(lambda g: pd.Series(dict(
                n=len(g), spearman=spearman(g.pred.abs().to_numpy(), g.actual.abs().to_numpy()),
                pearson=float(np.corrcoef(g.pred, g.actual)[0, 1]),
                sign=float((np.sign(g.pred) == np.sign(g.actual)).mean()))), include_groups=False)

        log("edge checks (MLP-frozen real model removal)\n" + chk(ec, ["k", "scale", "src_stream", "dst_stream"])
            .round(3).to_string())
        log("direct-to-output checks\n" + chk(dc, ["k", "scale", "stream"]).round(3).to_string())
        if mech_checks:
            log("QK (action-expert attention) part vs removal live − removal with AE attention fixed\n"
                + chk(pd.DataFrame(mech_checks), ["kind"]).round(3).to_string())
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), wall_s=time.time() - t0,
                                                  model={k: str(v) for k, v in m.items()}), indent=1, default=str))


if __name__ == "__main__":
    main()
