"""Circuit tracing phase 2c: why do VLM feature effects fail the intervention check (T051)?

Same observations, targets and node sets as phase2b run1 (its interventions.csv). For every node we add,
in the ORIGINAL fp32 π0.5 (real MLPs, real RMSNorm):

  first-order predictions  grad_<var> = −a · W_dec[f] · ∂J/∂y_L[pos]   (autograd through the real model)
  actual removals          act_<var>  = J(without a·W_dec[f]) − J

for attention variants  live (nothing frozen) · fixpre (VLM self-attention patterns P frozen) ·
fixsuf (action-expert attention patterns frozen, incl. its reads of the prefix) · fixall (both).
Frozen P keeps the original softmax weights; values V still change.

The LRM prediction (phase2b pred_full) = frozen P + exact norm Jacobian + downstream MLPs replaced by
frozen-active-set transcoders. So the gap LRM → actual splits into
  pred_lrm vs grad_fixall     downstream transcoder Jacobian vs real MLP Jacobian
  grad_fixall vs grad_live    attention-pattern (QK) path, first order
  grad_live vs actual         nonlinearity of the real model (removal is not small)
and act_fixall vs actual shows the QK path in the removal itself.

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase2c.py --out <dir>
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

from phase2b import TC_ROOT, spearman, targets  # noqa: E402

P2B = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase2b/run1"
VARIANTS = {"live": (False, False), "fixpre": (True, False), "fixsuf": (False, True), "fixall": (True, True)}
NODE_KEY = ["obs", "k", "stream", "layer", "pos", "slot"]


def run_var(parts: Any, fz: Any, k: int, x_t: Any, edit: dict | None = None, fix_pre: bool = False,
            fix_suf: bool = False, grad: dict | None = None) -> Any:
    """Original π0.5 (prefix + denoising step k from x_t) with optional frozen attention patterns.

    edit: MlpEdit — ("pre", None, L) / ("suf", k, L) → fn(y). grad: dict that receives a zero leaf added to every
    MLP output (keys ("pre", L) / ("suf", L)); forces a full prefix pass. Without grad, prefix layers before the
    first edited one are reused from `fz` (identical inputs), and with no prefix edit the prefix is not rerun.
    """
    import torch
    from lrm import _heads, _inv_rms, _merge, _modulation, _norm_ada, _norm_plain, suffix_masks
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

    lm, ae = parts.lm, parts.ae
    n_pre = len(lm.layers)
    edit = edit or {}
    pre_edits = [key[2] for key in edit if key[0] == "pre"]
    l0 = 0 if grad is not None else (min(pre_edits) if pre_edits else n_pre)
    ks, vs = list(fz.pre_K[:l0]), list(fz.pre_V[:l0])
    if l0 < n_pre:
        h = fz.pre_hin[l0][0]
        cos, sin = lm.rotary_emb(h, fz.pre_pos)
        for i in range(l0, n_pre):
            layer = lm.layers[i]
            att = layer.self_attn
            x = _norm_plain(layer.input_layernorm, h, _inv_rms(h, layer.input_layernorm.eps))
            q, kk, v = (_heads(pj, x, att.head_dim) for pj in (att.q_proj, att.k_proj, att.v_proj))
            q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
            if fix_pre:
                p = fz.pre_P[i]
            else:
                s = torch.matmul(q, repeat_kv(kk, att.num_key_value_groups).transpose(2, 3)) * att.scaling
                p = torch.softmax(s + fz.pre_mask4d, dim=-1, dtype=torch.float32)
            h = h + att.o_proj(_merge(torch.matmul(p, repeat_kv(v, att.num_key_value_groups))))
            ln2 = layer.post_attention_layernorm
            y = layer.mlp(_norm_plain(ln2, h, _inv_rms(h, ln2.eps)))
            if ("pre", None, i) in edit:
                y = edit[("pre", None, i)](y)
            if grad is not None:
                d = torch.zeros_like(y, requires_grad=True)
                grad[("pre", i)] = d
                y = y + d
            h = h + y
            ks.append(kk)
            vs.append(v)
    b = x_t.shape[0]
    t = torch.full((b,), fz.times[k], dtype=torch.float32, device=x_t.device)
    suf_embs, suf_pad, suf_att, cond = parts.embed_suffix(x_t, t)
    mask4d, pos = suffix_masks(fz.prefix_pad, suf_pad, suf_att)
    h = suf_embs.float()
    cos, sin = ae.rotary_emb(h, pos)
    for i, layer in enumerate(ae.layers):
        att = layer.self_attn
        m1 = _modulation(layer.input_layernorm, cond)
        xx = _norm_ada(h, _inv_rms(h, layer.input_layernorm.eps), m1)
        q, kk, vv = (_heads(pj, xx, att.head_dim) for pj in (att.q_proj, att.k_proj, att.v_proj))
        q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
        vall = repeat_kv(torch.cat([vs[i], vv], dim=2), att.num_key_value_groups)
        if fix_suf:
            p = fz.suf_P[k][i]
        else:
            kall = repeat_kv(torch.cat([ks[i], kk], dim=2), att.num_key_value_groups)
            p = torch.softmax(torch.matmul(q, kall.transpose(2, 3)) * att.scaling + mask4d, dim=-1,
                              dtype=torch.float32)
        h = h + att.o_proj(_merge(torch.matmul(p, vall))) * m1[2]
        m2 = _modulation(layer.post_attention_layernorm, cond)
        y = layer.mlp(_norm_ada(h, _inv_rms(h, layer.post_attention_layernorm.eps), m2))
        if ("suf", k, i) in edit:
            y = edit[("suf", k, i)](y)
        if grad is not None:
            d = torch.zeros_like(y, requires_grad=True)
            grad[("suf", i)] = d
            y = y + d
        h = h + y * m2[2]
    mf = _modulation(ae.norm, cond)
    out = _norm_ada(h, _inv_rms(h, ae.norm.eps), mf)[:, -parts.chunk_size :]
    return parts.action_out_proj(out.float())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--p2b", default=P2B, help="phase2b run dir (observations + node sets)")
    ap.add_argument("--gpu", type=int, default=1, help="model GPU")
    ap.add_argument("--tc-gpu", type=int, default=2, help="transcoder GPU (decoder rows only)")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--tc-root", default=TC_ROOT)
    ap.add_argument("--max-units", type=int, default=0, help="smoke: stop after this many (obs, k) units")
    ap.add_argument("--n-repro", type=int, default=20, help="nodes per stream re-ablated live (vs phase2b)")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{args.tc_gpu}"  # cuda:0 model, cuda:1 transcoders

    import pandas as pd
    import torch
    from collect import dataset_source, episode_table, gpu_lock, noise_for, resolve_model
    from lrm import Parts, trace_forward
    from lrm_tc import load_transcoders
    from torch.utils.data import DataLoader, Subset

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.time()
    p2b = pd.read_csv(Path(args.p2b) / "interventions.csv")
    tg = {n: fn for n, _, fn in targets()}
    obs_tab = p2b[["obs", "ep", "frame"]].drop_duplicates().sort_values("obs")
    units = p2b[["obs", "k"]].drop_duplicates().sort_values(["obs", "k"]).to_numpy().tolist()
    if args.max_units:
        units = units[: args.max_units]
    meta = json.loads((Path(args.tc_root) / "meta_gpu1.json").read_text())
    rng = np.random.default_rng(0)
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu, args.tc_gpu], allow_any=True)  # GPUs 1, 2: explicit instruction for this task
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev, episodes=meta["eval_episodes"])
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        parts = Parts.from_model(model)
        tc_pre, tc_suf = load_transcoders(Path(args.tc_root), "cuda:1")
        cfg = policy.config
        log(f"{len(units)} units, {len(p2b)} node×target rows from {args.p2b}")

        new_rows, exact_rows, repro_rows = [], [], []
        fz_cache: dict[int, Any] = {}
        for oi, k in units:
            if oi not in fz_cache:
                fz_cache.clear()
                o = obs_tab[obs_tab.obs == oi].iloc[0]
                ep, fr = int(o.ep), int(o.frame)
                idx = int(cols.index[(cols.episode_index == ep) & (cols.frame_index == fr)][0])
                batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
                noise = noise_for(np.array([ep]), np.array([fr]), (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
                with torch.no_grad():
                    ob = pre(batch)
                    images, img_masks = policy._preprocess_images(ob)
                    pe, ppad, patt = model.embed_prefix(images, img_masks, ob["observation.language.tokens"],
                                                        ob["observation.language.attention_mask"])
                fz_cache[oi] = trace_forward(parts, pe, ppad, patt, noise)
            fz = fz_cache[oi]
            x_k, v_k = fz.x[k], fz.v[k][0]
            rows = p2b[(p2b.obs == oi) & (p2b.k == k)]
            nodes = rows.drop_duplicates(NODE_KEY)[[*NODE_KEY, "feature", "act"]].reset_index(drop=True)
            dec = {}
            for r in nodes.itertuples():
                tc = tc_pre[r.layer] if r.stream == "pre" else tc_suf[r.layer]
                dec[(r.stream, r.layer, r.pos, r.slot)] = tc.W_dec[int(r.feature)].to("cuda:0")

            # ---- exactness of the re-implementation (no edit): live and fully frozen must give v_k
            with torch.no_grad():
                for vn, (fp, fs) in VARIANTS.items():  # identity edit at layer 0 forces the full prefix pass
                    v = run_var(parts, fz, k, x_k, {("pre", None, 0): lambda y: y}, fix_pre=fp, fix_suf=fs)[0]
                    exact_rows.append(dict(obs=oi, k=k, variant=vn, max_abs=float((v - v_k).abs().max())))

            # ---- first-order predictions through the real model (vectorised per stream)
            node_list = list(nodes.itertuples())
            per_stream = {}
            for s_ in ("pre", "suf"):
                js = [j for j, r in enumerate(node_list) if r.stream == s_]
                if js:
                    per_stream[s_] = (
                        np.array(js),
                        torch.tensor([node_list[j].layer for j in js], device="cuda:0"),
                        torch.tensor([node_list[j].pos for j in js], device="cuda:0"),
                        torch.stack([dec[(node_list[j].stream, node_list[j].layer, node_list[j].pos,
                                          node_list[j].slot)] for j in js]),
                        torch.tensor([float(node_list[j].act) for j in js], device="cuda:0"),
                    )
            gpred = {}  # (variant, target) -> np.array over nodes
            for vn, (fp, fs) in VARIANTS.items():
                leaves: dict = {}
                with torch.enable_grad():
                    v = run_var(parts, fz, k, x_k, fix_pre=fp, fix_suf=fs, grad=leaves)[0]
                    keys = list(leaves)
                    for tname, fn in tg.items():
                        gs = torch.autograd.grad(fn(v), [leaves[kk] for kk in keys], retain_graph=True,
                                                 allow_unused=True)
                        gd = {kk: (g[0] if g is not None else torch.zeros_like(leaves[kk][0]))
                              for kk, g in zip(keys, gs, strict=True)}
                        vals = np.zeros(len(node_list))
                        for s_, (js, lay, pos_, dmat, acts) in per_stream.items():
                            n_l = 1 + max(kk[1] for kk in keys if kk[0] == s_)
                            G = torch.stack([gd[(s_, L)] for L in range(n_l)])  # (L, n, d)
                            vals[js] = (-acts * (dmat * G[lay, pos_]).sum(-1)).cpu().numpy()
                        gpred[(vn, tname)] = vals
                        del gs, gd
                del leaves, v

            # ---- actual removals under frozen attention
            def edit_for(r: Any) -> dict:
                key = ("pre", None, r.layer) if r.stream == "pre" else ("suf", k, r.layer)
                d, pos, a = dec[(r.stream, r.layer, r.pos, r.slot)], r.pos, float(r.act)

                def f(y: Any) -> Any:
                    y = y.clone()
                    y[:, pos] = y[:, pos] - a * d
                    return y

                return {key: f}

            dvs: dict[str, dict[int, Any]] = {"fixall": {}, "fixpre": {}, "fixsuf": {}, "live": {}}
            repro = set()
            for s in ("pre", "suf"):
                ids = nodes.index[nodes.stream == s].to_numpy()
                repro |= set(rng.choice(ids, min(args.n_repro, len(ids)), replace=False).tolist())
            with torch.no_grad():
                for j, r in enumerate(node_list):
                    e = edit_for(r)
                    runs = ["fixall"] + (["fixpre", "fixsuf"] if r.stream == "pre" else []) + (
                        ["live"] if j in repro else [])
                    for vn in runs:
                        fp, fs = VARIANTS[vn]
                        dvs[vn][j] = (run_var(parts, fz, k, x_k, e, fix_pre=fp, fix_suf=fs)[0] - v_k).cpu()
            for j in dvs["live"]:
                r = node_list[j]
                sub = rows[(rows.stream == r.stream) & (rows.layer == r.layer) & (rows.pos == r.pos)
                           & (rows.slot == r.slot)]
                for rr in sub.itertuples():
                    repro_rows.append(dict(obs=oi, k=k, stream=r.stream, target=rr.target, p2b=rr.actual,
                                           now=float(tg[rr.target](dvs["live"][j]))))

            # ---- per node × target rows
            jmap = {(r.stream, r.layer, r.pos, r.slot): j for j, r in enumerate(node_list)}
            for rr in rows.itertuples():
                j = jmap[(rr.stream, rr.layer, rr.pos, rr.slot)]
                row = dict(rr._asdict())
                row.pop("Index", None)
                for vn in VARIANTS:
                    row[f"grad_{vn}"] = gpred[(vn, rr.target)][j]
                for vn in ("fixall", "fixpre", "fixsuf"):
                    row[f"act_{vn}"] = float(tg[rr.target](dvs[vn][j])) if j in dvs[vn] else np.nan
                new_rows.append(row)
            log(f"obs {oi} k{k}: {len(node_list)} nodes ({time.time() - t0:.0f}s)")

        df = pd.DataFrame(new_rows)
        df.to_csv(out / "interventions.csv", index=False)
        ex = pd.DataFrame(exact_rows)
        ex.to_csv(out / "exactness.csv", index=False)
        rp = pd.DataFrame(repro_rows)
        rp.to_csv(out / "repro.csv", index=False)
        log("exactness (max |v − v_k|, no edit)\n" + ex.groupby("variant").max_abs.max().to_string())
        log(f"reproduction of phase2b live removals: max |Δ| diff {float((rp.p2b - rp.now).abs().max()):.2e}, "
            f"corr {float(np.corrcoef(rp.p2b, rp.now)[0, 1]):.6f}")
        summarize(out, df, log)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), wall_s=time.time() - t0,
                                                  model={k: str(v) for k, v in m.items()}), indent=1, default=str))


def summarize(out: Path, df: Any, log: Any) -> None:
    import pandas as pd

    preds = ["pred_full", "grad_fixall", "grad_fixsuf", "grad_fixpre", "grad_live"]
    acts = ["actual", "act_fixall", "act_fixpre", "act_fixsuf"]
    rows = []
    for (stream, sel, k, oi, tname), g in df.groupby(["stream", "sel", "k", "obs", "target"]):
        for pc in preds:
            for ac in acts:
                gg = g[[pc, ac]].dropna()
                if len(gg) < 3:
                    continue
                p, a = gg[pc].to_numpy(), gg[ac].to_numpy()
                rows.append(dict(stream=stream, sel=sel, k=k, obs=oi, target=tname, pred=pc, act=ac,
                                 spearman=spearman(np.abs(p), np.abs(a)), pearson=float(np.corrcoef(p, a)[0, 1]),
                                 sign=float(np.mean(np.sign(p) == np.sign(a)))))
    sm = pd.DataFrame(rows)
    sm.to_csv(out / "matrix_long.csv", index=False)
    for stat in ("spearman", "pearson"):
        for stream in ("pre", "suf"):
            t = sm[(sm.stream == stream) & (sm.sel == "top")].pivot_table(
                index=["k", "pred"], columns="act", values=stat, aggfunc="median")
            t.to_csv(out / f"matrix_{stat}_{stream}_top.csv")
            log(f"{stat} (median over obs × target), stream={stream}, top nodes — rows: prediction, cols: actual\n"
                + t.round(3).to_string())
    # first-order QK share per node: how much of the real gradient effect goes through attention patterns
    qk = []
    for (stream, k), g in df.drop_duplicates([*NODE_KEY, "target"]).groupby(["stream", "k"]):
        gl, gf = g.grad_live.abs(), (g.grad_live - g.grad_fixall).abs()
        qk.append(dict(stream=stream, k=k, qk_share_sum=float(gf.sum() / gl.sum()),
                       qk_rel_med=float((gf / gl.clip(lower=1e-12)).median()),
                       pre_attn_share=float((g.grad_live - g.grad_fixpre).abs().sum() / gl.sum()),
                       suf_attn_share=float((g.grad_live - g.grad_fixsuf).abs().sum() / gl.sum()),
                       removal_qk_share=float((g.actual - g.act_fixall).abs().sum() / g.actual.abs().sum())))
    qd = pd.DataFrame(qk)
    qd.to_csv(out / "qk_share.csv", index=False)
    log("attention-pattern (QK) share: Σ|grad_live − grad_fix| / Σ|grad_live|; removal: Σ|act − act_fixall| / Σ|act|\n"
        + qd.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
