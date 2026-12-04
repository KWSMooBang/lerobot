"""Circuit tracing phase 0b on π0.5 (pi05lib): which RMSNorm linearization makes the LRM faithful.

Phase 0 found the LRM exact but unfaithful: freezing 1/rms drops the "change the token's scale" path, which
massive activations make large. This script compares `NormLin` variants (attention P frozen in all of them):

  frozen       standard (Anthropic / DifFRACT)
  massive-k    first-order change of 1/rms along the k largest channels of each norm site (option b)
  full         first-order change along every channel (option a)

Per observation and step k ∈ {0, 9}, target v_k[pos 0, gripper] (and z):
  * faithfulness: per-node total effect ⟨y, ∂J/∂y⟩ of every MLP output (live MLPs) under each variant vs the
    true gradient of the original π0.5 (nothing frozen). Nodes = layer × token group (prefix) / layer
    (action), and layer × action position. Pearson, Spearman, sign agreement.
  * exactness: LRM (MLP outputs as leaves) with the actual leaves reproduces v_k (≤ 1e-4), conservation
    residual |J − b_eff − ΣA| / Σ|A| ≤ 1e-4, and cancellation Σ|A| / |J − b_eff|.

Usage: PYTHONPATH=src <venv>/bin/python scripts/shortcut/circuit/phase0b.py --gpu 1 --out <dir>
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

GRIP, ZDIM = 6, 2
TOL = 1e-4


def corr_stats(a: np.ndarray, t: np.ndarray) -> dict[str, float]:
    from phase0 import spearman

    return {
        "pearson": float(np.corrcoef(a, t)[0, 1]),
        "spearman": spearman(a, t),
        "sign": float(np.mean(np.sign(a) == np.sign(t))),
        "ratio_med": float(np.median(np.abs(a) / np.maximum(np.abs(t), 1e-12))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--episodes", default="379,807,1261")
    ap.add_argument("--frames", default="0,60")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--ks", default="1,2,4,8,32")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import pandas as pd
    import torch
    from collect import dataset_source, gpu_lock, noise_for, resolve_model
    from lrm import (
        Leaves,
        NormLin,
        Parts,
        _heads,
        _inv_rms,
        _merge,
        _modulation,
        _norm_ada,
        _norm_plain,
        attribute,
        lrm_forward,
        total_effects,
        trace_forward,
    )
    from phase0 import prefix_groups, text_groups
    from torch.utils.data import DataLoader, Subset
    from transformers.models.gemma.modeling_gemma import apply_rotary_pos_emb, repeat_kv

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def true_effects(parts: Parts, fz: Any, k: int, target: Any) -> tuple[Any, Any]:
        """Same quantity as `total_effects`, but on the original network (nothing frozen)."""
        lm, ae = parts.lm, parts.ae
        dp = [torch.zeros_like(y, requires_grad=True) for y in fz.pre_mlp]
        dsf = [torch.zeros_like(y, requires_grad=True) for y in fz.suf_mlp[k]]
        h = fz.prefix_embs
        cos, sin = lm.rotary_emb(h, fz.pre_pos)
        ks, vs = [], []
        for i, layer in enumerate(lm.layers):
            att = layer.self_attn
            x = _norm_plain(layer.input_layernorm, h, _inv_rms(h, layer.input_layernorm.eps))
            q, kk, v = (_heads(pr, x, att.head_dim) for pr in (att.q_proj, att.k_proj, att.v_proj))
            q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
            ks.append(kk)
            vs.append(v)
            g = att.num_key_value_groups
            p = torch.softmax(torch.matmul(q, repeat_kv(kk, g).transpose(2, 3)) * att.scaling + fz.pre_mask4d, -1)
            h = h + att.o_proj(_merge(torch.matmul(p, repeat_kv(v, g))))
            ln = layer.post_attention_layernorm
            h = h + layer.mlp(_norm_plain(ln, h, _inv_rms(h, ln.eps))) + dp[i]
        x_t = fz.x[k]
        tt = torch.full((x_t.shape[0],), fz.times[k], dtype=torch.float32, device=x_t.device)
        suf_embs, _sp, _sa, cond = parts.embed_suffix(x_t, tt)
        h = suf_embs.float()
        cos, sin = ae.rotary_emb(h, fz.suf_pos[k])
        for i, layer in enumerate(ae.layers):
            att = layer.self_attn
            m1 = _modulation(layer.input_layernorm, cond)
            xx = _norm_ada(h, _inv_rms(h, layer.input_layernorm.eps), m1)
            q, kk, vv = (_heads(pr, xx, att.head_dim) for pr in (att.q_proj, att.k_proj, att.v_proj))
            q, kk = apply_rotary_pos_emb(q, kk, cos, sin)
            g = att.num_key_value_groups
            kall = repeat_kv(torch.cat([ks[i], kk], 2), g)
            vall = repeat_kv(torch.cat([vs[i], vv], 2), g)
            p = torch.softmax(torch.matmul(q, kall.transpose(2, 3)) * att.scaling + fz.suf_mask4d[k], -1)
            h = h + att.o_proj(_merge(torch.matmul(p, vall))) * m1[2]
            m2 = _modulation(layer.post_attention_layernorm, cond)
            ln = layer.post_attention_layernorm
            h = h + (layer.mlp(_norm_ada(h, _inv_rms(h, ln.eps), m2)) + dsf[i]) * m2[2]
        mf = _modulation(ae.norm, cond)
        v = parts.action_out_proj(_norm_ada(h, _inv_rms(h, ae.norm.eps), mf)[:, -parts.chunk_size :])
        assert float((v - fz.v[k]).abs().max()) < TOL
        target({k: v}).backward()

        def te(d: Any, y: Any) -> Any:
            return torch.zeros(y.shape[:-1], device=y.device) if d.grad is None else (y * d.grad).sum(-1)

        pre = torch.stack([te(d, y) for d, y in zip(dp, fz.pre_mlp, strict=True)], 1)
        suf = torch.stack([te(d, y) for d, y in zip(dsf, fz.suf_mlp[k], strict=True)], 1)
        return pre, suf

    variants: dict[str, NormLin] = {"frozen": NormLin("frozen")}
    for kk in [int(x) for x in args.ks.split(",")]:
        variants[f"massive-{kk}"] = NormLin("massive", kk)
    variants["full"] = NormLin("full")

    t0 = time.time()
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 1: explicit instruction for this task
        from common import load_policy

        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _p, _e, _eo, tokenizer, _meta = load_policy(
            "pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"]
        )
        eps = [int(x) for x in args.episodes.split(",")]
        frames = [int(x) for x in args.frames.split(",")]
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev, episodes=eps)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        picks = cols[cols["frame_index"].isin(frames)].sort_values(["episode_index", "frame_index"]).index.tolist()
        cfg = policy.config
        model = policy.model
        model.to(torch.float32)
        model.paligemma_with_expert.precision = torch.float32
        model.requires_grad_(False)
        parts = Parts.from_model(model)
        gpu = torch.cuda.get_device_name(0)

        node_rows, exact_rows, chan_rows = [], [], []
        for oi, idx in enumerate(picks):
            batch = next(iter(DataLoader(Subset(ds, [idx]), batch_size=1)))
            obs = pre(batch)
            ep, fr = int(batch["episode_index"][0]), int(batch["frame_index"][0])
            noise = noise_for(np.array([ep]), np.array([fr]), (cfg.chunk_size, cfg.max_action_dim), 0).cuda()
            with torch.no_grad():
                images, img_masks = policy._preprocess_images(obs)
                tokens = obs["observation.language.tokens"]
                masks = obs["observation.language.attention_mask"]
                pe, ppad, patt = model.embed_prefix(images, img_masks, tokens, masks)
            fz = trace_forward(parts, pe, ppad, patt, noise)
            n_img = (pe.shape[1] - tokens.shape[1]) // len(images)
            tg = text_groups(tokenizer, tokens[0].tolist(), masks[0].bool().tolist())
            groups = prefix_groups(n_img, [bool(mk[0]) for mk in img_masks], tg)
            gmask = {g: torch.from_numpy(groups == g).cuda() for g in ("cam1", "cam2", "instr", "state")}
            if oi == 0:  # which channels "massive-1" picks at every site
                top = NormLin("massive", 1)
                for i in range(len(parts.lm.layers)):
                    for s, hh in zip(("in", "post"), fz.pre_hin[i], strict=True):
                        chan_rows.append(dict(stream="pre", step=None, layer=i, site=s, ch=int(top.channels(hh)[0])))
                for k in (0, 9):
                    for i in range(len(parts.ae.layers)):
                        for s, hh in zip(("in", "post"), fz.suf_hin[k][i], strict=True):
                            chan_rows.append(dict(stream="suf", step=k, layer=i, site=s, ch=int(top.channels(hh)[0])))
                    chan_rows.append(dict(stream="suf", step=k, layer=18, site="final", ch=int(top.channels(fz.suf_hfin[k])[0])))

            for k in (0, 9):
                for tname, dim in (("grip", GRIP), ("z", ZDIM)):
                    fn = lambda o, k=k, dim=dim: o[k][0, 0, dim]  # noqa: E731
                    tp, ts = true_effects(parts, fz, k, fn)
                    eff = {"true": (tp, ts)}
                    for vn, nl in variants.items():
                        eff[vn] = total_effects(parts, fz, k, fn, nl)
                    for vn, (pp, sf) in eff.items():
                        for li in range(pp.shape[1]):
                            base = dict(obs=oi, ep=ep, fr=fr, k=k, target=tname, variant=vn, layer=li)
                            for g, gm in gmask.items():
                                node_rows.append(dict(base, kind="prefix", node=g, val=float(pp[0, li][gm].sum())))
                            node_rows.append(dict(base, kind="action", node="all", val=float(sf[0, li].sum())))
                            for pos in range(sf.shape[2]):
                                node_rows.append(dict(base, kind="action_pos", node=str(pos), val=float(sf[0, li, pos])))
                    # exactness + conservation of the LRM (MLP outputs as leaves) per variant
                    for vn, nl in variants.items():
                        with torch.no_grad():
                            v = lrm_forward(parts, fz, Leaves.actual(fz, [k], fz.x[k]), [k], nl=nl)[k]
                        A = attribute(parts, fz, [k], fz.x[k], fn, nl)
                        J, b, s = float(A["J"]), float(A["b_eff"]), float(A["sum_A"])
                        absA = float(
                            A["prefix_in"].abs().sum() + A["pre_mlp"].abs().sum() + A["x_in"].abs().sum()
                            + sum(t.abs().sum() for t in A["suf_mlp"].values())
                        )
                        exact_rows.append(
                            dict(obs=oi, k=k, target=tname, variant=vn, exact=float((v - fz.v[k]).abs().max()),
                                 J=J, b_eff=b, sum_A=s, abs_A=absA, resid_rel=abs(J - b - s) / max(absA, 1e-12),
                                 cancel=absA / max(abs(J - b), 1e-12))
                        )
            print(f"[phase0b] obs {oi} ep{ep} f{fr} done ({time.time() - t0:.0f}s)", flush=True)

    nodes = pd.DataFrame(node_rows)
    exact = pd.DataFrame(exact_rows)
    chans = pd.DataFrame(chan_rows)
    nodes.to_csv(out / "node_effects.csv", index=False)
    exact.to_csv(out / "exactness.csv", index=False)
    chans.to_csv(out / "massive1_channels.csv", index=False)

    key = ["obs", "k", "target", "kind", "node", "layer"]
    truth = nodes[nodes.variant == "true"].set_index(key)["val"]
    summ = []
    for vn in variants:
        dv = nodes[nodes.variant == vn].set_index(key)["val"]
        for kind in ("prefix", "action", "action_pos"):
            for k in (0, 9, "all"):
                sel = (dv.index.get_level_values("kind") == kind) & (
                    True if k == "all" else dv.index.get_level_values("k") == k
                )
                a, t = dv[sel].to_numpy(), truth.reindex(dv[sel].index).to_numpy()
                summ.append(dict(variant=vn, kind=kind, k=k, n=len(a), **corr_stats(a, t)))
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(out / "faithfulness.csv", index=False)
    ex = exact.groupby("variant").agg(
        exact_max=("exact", "max"), resid_rel_max=("resid_rel", "max"), cancel_median=("cancel", "median"),
        cancel_max=("cancel", "max"),
    )
    ex.to_csv(out / "exactness_summary.csv")
    print(summ_df[summ_df.k == "all"].to_string(index=False))
    print(ex.to_string())
    print(chans.groupby(["stream"])["ch"].value_counts().to_string())
    json.dump(
        dict(args=vars(args), gpu=gpu, wall_s=time.time() - t0, model={k: str(v) for k, v in m.items()}),
        open(out / "run.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
