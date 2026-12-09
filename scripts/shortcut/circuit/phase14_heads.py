"""Circuit tracing T074 (1–2): which action-expert attention heads carry the grasp decision, and where do they look?

T073 found that swapping the action expert's attention patterns in layers 12–17 between the approach frame A
(S = B's cache with A's image keys and values) and the grasp frame B flips 90–99% of the decisions. Swapping one layer
alone does almost nothing (smoke test), so the heads are ranked inside the band (same 160 pairs, same noise):
  remove: B's cache with S's patterns;  inject: S's cache with B's patterns (all 10 denoising steps)
  band 12-17: every head of layers 12–17 swapped;  L<l>: one layer only;
  -L<l>, -L<l>h<h>: the band without that layer / head (leave-one-out: how much is lost without it),
  IG (j0 only): the band's patterns are mixed P_S + α_h (P_B − P_S) with one α per head; integrating ∂j0/∂α_h
  along α_h = t (midpoint rule, --ig-steps points) splits the band swap's j0 change exactly over the 48 heads.
Targets: c = final normalised gripper action over chunk positions 0–9 (deployed sampler), j0 = gripper velocity at
the first denoising step (the graphs' target).

It also records how every head's attention mass is spread over key regions in S and in B (per denoising step):
cam1 (agentview), cam2 (wrist), cam3 (empty camera slot), txt0 (first text slot), text (rest of the prompt),
act_exec (action tokens 0–9), act_rest (action tokens 10–49); queries: all 50 action tokens and tokens 0–9.

Usage: python phase14_heads.py --out <dir> --gpu 0 [--limit N]
       python phase14_heads.py --summarize <dir>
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

from phase11_listen import TXT0, listen_tools  # noqa: E402

P13 = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13")
GRIP, EXEC = 6, 10
REGIONS = ("cam1", "cam2", "cam3", "txt0", "text", "act_exec", "act_rest")
LAYERS = range(12, 18)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="this many pairs per suite")
    ap.add_argument("--ig-steps", type=int, default=16)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    import transformers.models.gemma.modeling_gemma as mg
    from collect import dataset_source, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset
    from transformers.cache_utils import DynamicCache

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # eager attention that can record every action-expert pattern (call order) and replay chosen layers / heads
    orig_eager = mg.eager_attention_forward
    st = {"mode": None, "store": [], "i": 0, "nL": 18, "sel": {}, "storeS": [], "storeB": [], "alpha": None}

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):  # noqa: ANN001, ANN202
        if st["mode"] is None:
            return orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        ks, vs = mg.repeat_kv(key, module.num_key_value_groups), mg.repeat_kv(value, module.num_key_value_groups)
        w = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            w = w + attention_mask
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
        L = st["i"] % st["nL"]
        if st["mode"] == "record":
            st["store"].append(w)
        elif st["mode"] == "mix":
            if L in LAYERS:
                rs, rb = st["storeS"][st["i"]].float(), st["storeB"][st["i"]].float()
                w = (rs + st["alpha"][L - LAYERS[0]][:, :, None, None] * (rb - rs)).to(query.dtype)
        elif L in st["sel"]:
            heads, rec = st["sel"][L], st["store"][st["i"]]
            if heads is None:
                w = rec
            else:
                w = w.clone()
                w[:, heads] = rec[:, heads]
        st["i"] += 1
        return torch.matmul(w, vs).transpose(1, 2).contiguous(), w

    mg.eager_attention_forward = eager

    t0 = time.time()
    pairs = pd.read_csv(P13 / "run_a" / "pairs.csv")
    if args.limit:
        pairs = pd.concat([g.head(args.limit) for _, g in pairs.groupby("suite")])
    pairs = pairs.reset_index(drop=True)
    band = {L: None for L in LAYERS}
    conds = [("12-17", band)] + [(f"L{L}", {L: None}) for L in LAYERS] + \
        [(f"-L{L}", {M: None for M in LAYERS if M != L}) for L in LAYERS] + \
        [(f"-L{L}h{h}", band | {L: [g for g in range(8) if g != h]}) for L in LAYERS for h in range(8)]
    rows, masses, igrows = [], [], []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        model.requires_grad_(False)
        st["nL"] = len(model.paligemma_with_expert.gemma_expert.model.layers)
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        prefix, sample, _ = listen_tools(policy)
        shape = (model.config.chunk_size, model.config.max_action_dim)
        inter = [int(x) for ab in zip(pairs.idx_A, pairs.idx_B, strict=True) for x in ab]
        dl = DataLoader(Subset(ds, inter), batch_size=2 * args.batch, num_workers=8)
        fi = 0
        for bi, batch in enumerate(dl):
            nb = len(batch["episode_index"]) // 2
            g = torch.Generator(device="cpu").manual_seed(bi)
            noise = torch.randn((nb, *shape), generator=g).cuda()
            with torch.no_grad():
                pad, lay, tok, _msk = prefix(pre(batch))
            if bi == 0:
                log(f"prefix length {pad.shape[1]}, first text token ids {tok[0, :3].tolist()}")
            padB = pad[1::2]
            img = torch.zeros(pad.shape[1], dtype=torch.bool, device=pad.device)
            img[:TXT0] = True
            mm = img[None, None, :, None]
            S = [(torch.where(mm, k[0::2], k[1::2]), torch.where(mm, v[0::2], v[1::2]), sw) for k, v, sw in lay]
            B = [(k[1::2], v[1::2], sw) for k, v, sw in lay]
            lp = pad.shape[1]
            reg = torch.zeros(lp + model.config.chunk_size, len(REGIONS), device=pad.device)
            for r, (a0, a1) in enumerate(((0, 256), (256, 512), (512, TXT0), (TXT0, TXT0 + 1), (TXT0 + 1, lp),
                                          (lp, lp + EXEC), (lp + EXEC, lp + model.config.chunk_size))):
                reg[a0:a1, r] = 1.0

            def y_of(layers: list, tgt: str) -> torch.Tensor:
                if tgt == "c":
                    return sample(padB, layers, noise)[:, :EXEC, GRIP].mean(1)
                t = torch.ones(nb, dtype=torch.float32, device=noise.device)
                vel = model.denoise_step(prefix_pad_masks=padB, past_key_values=DynamicCache(tuple(layers)),
                                         x_t=noise, timestep=t)
                return -vel[:, :EXEC, GRIP].float().mean(1)

            res = {}
            with torch.no_grad():
                for tgt in ("c", "j0"):
                    P = {}
                    for name, cache in (("S", S), ("B", B)):
                        st.update(mode="record", store=[], i=0)
                        res[f"{tgt}_{name}"] = y_of(cache, tgt).float().cpu().numpy()
                        P[name] = st["store"]
                    st.update(mode="replay", store=P["B"], i=0, sel={L: None for L in range(st["nL"])})
                    chk = y_of(B, tgt).float().cpu().numpy()  # replaying B's own patterns reproduces B
                    res[f"{tgt}_check"] = np.abs(chk - res[f"{tgt}_B"])
                    for name, sel in conds:
                        for kind, cache, pn in (("rem", B, "S"), ("inj", S, "B")):
                            st.update(mode="replay", store=P[pn], i=0, sel=sel)
                            res[f"{tgt}_{name}_{kind}"] = y_of(cache, tgt).float().cpu().numpy()
                            assert st["i"] == len(P[pn])
                    if tgt == "j0":  # IG over the band's per-head mixing coefficients
                        for kind, cache in (("rem", B), ("inj", S)):
                            gsum = torch.zeros(len(LAYERS), nb, 8, device=noise.device)
                            for tt in (np.arange(args.ig_steps) + 0.5) / args.ig_steps:
                                # one mixing coefficient per (layer, pair, head): pairs do not interact in a batch
                                a = torch.full((len(LAYERS), nb, 8), float(tt), device=noise.device,
                                               requires_grad=True)
                                st.update(mode="mix", storeS=P["S"], storeB=P["B"], i=0, alpha=a)
                                with torch.enable_grad():
                                    yv = y_of(cache, tgt).float()
                                    gsum += torch.autograd.grad(yv.sum(), a)[0] / args.ig_steps
                            for i in range(nb):
                                for li, L in enumerate(LAYERS):
                                    for h in range(8):
                                        igrows.append(dict(pair=fi + i, kind=kind, layer=L, head=h,
                                                           attr=float(gsum[li, i, h])))
                        st.update(mode=None, storeS=[], storeB=[], alpha=None)
                    if tgt == "c":  # attention mass per head and key region, S and B, every step
                        ms = []
                        for name in ("S", "B"):
                            per = []
                            for p_ in P[name]:  # (b, H, 50, Lk)
                                rm = p_.float() @ reg[: p_.shape[-1]]  # (b, H, 50, R)
                                per.append(torch.stack([rm.mean(2), rm[:, :, :EXEC].mean(2)], -1))
                            ms.append(torch.stack(per, 1))  # (b, calls, H, R, 2)
                        masses.append(torch.stack(ms, 1).cpu().numpy().astype(np.float32))  # (b, 2, calls, H, R, 2)
                    st.update(mode=None, store=[], i=0, sel={})
            mb = pairs.iloc[fi : fi + nb]
            for i in range(nb):
                rows.append(dict(pair=fi + i, episode_index=int(mb.episode_index.iloc[i]), suite=mb.suite.iloc[i],
                                 **{k: float(v[i]) for k, v in res.items()}))
            fi += nb
            df = pd.DataFrame(rows)
            log(f"batch {bi}: {fi}/{len(pairs)}; c_S {df.c_S.mean():.3f} c_B {df.c_B.mean():.3f}; 12-17 rem "
                f"{df['c_12-17_rem'].mean():.3f} inj {df['c_12-17_inj'].mean():.3f}; replay check "
                f"{max(df.c_check.max(), df.j0_check.max()):.1e}")
    pd.DataFrame(rows).to_csv(out / "pairs.csv", index=False)
    pd.DataFrame(igrows).to_csv(out / "ig_heads.csv", index=False)
    mass = np.concatenate(masses, 0)  # (pairs, cond S/B, calls = step*18 + layer, H, R, query group)
    n_l = 18
    mass = mass.reshape(mass.shape[0], 2, mass.shape[2] // n_l, n_l, *mass.shape[3:])
    np.savez_compressed(out / "mass.npz", mass=mass, regions=np.array(REGIONS))
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), pairs=len(rows), wall_s=time.time() - t0),
                                             indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    df = pd.read_csv(out / "pairs.csv")
    lines = [f"pairs {len(df)}; replay check max {max(df.c_check.max(), df.j0_check.max()):.1e}"]
    names = sorted({c[2:-4] for c in df.columns if c.startswith("c_") and c.endswith("_rem")},
                   key=lambda s: (s != "12-17", s.startswith("-"), "h" in s, s))
    tab = []
    for n in names:
        r = dict(name=n)
        for tgt in ("c", "j0"):
            gap = (df[f"{tgt}_B"] - df[f"{tgt}_S"]).sum()
            r[f"{tgt}_rem"] = (df[f"{tgt}_B"] - df[f"{tgt}_{n}_rem"]).sum() / gap
            r[f"{tgt}_inj"] = (df[f"{tgt}_{n}_inj"] - df[f"{tgt}_S"]).sum() / gap
        r["flip_rem"] = float((df[f"c_{n}_rem"] < 0).mean())
        r["flip_inj"] = float((df[f"c_{n}_inj"] > 0).mean())
        tab.append(r)
    t = pd.DataFrame(tab).set_index("name")
    t.to_csv(out / "heads.csv")
    pd.set_option("display.width", 250)
    lines.append("== swap shares (all 10 steps; j0 = first step only)\n" + t[~t.index.str.contains("h")].round(3)
                 .to_string())
    # leave-one-out: the share lost when this head is left out of the band swap
    band = t.loc["12-17"]
    loo = t[t.index.str.contains("h")].copy()
    for c_ in ("c_rem", "c_inj", "j0_rem", "j0_inj"):
        loo[f"lost_{c_}"] = band[c_] - loo[c_]
    ig = pd.read_csv(out / "ig_heads.csv") if (out / "ig_heads.csv").exists() else None
    if ig is not None:
        gap = (df.j0_B - df.j0_S).sum()
        igs = ig.pivot_table(index=["layer", "head"], columns="kind", values="attr", aggfunc="sum") / gap
        igs.index = [f"-L{L}h{h}" for L, h in igs.index]
        loo = loo.join(igs.rename(columns={"rem": "ig_j0_rem", "inj": "ig_j0_inj"}))
        comp = ig.groupby(["pair", "kind"]).attr.sum().unstack()
        lines.append(f"== IG completeness (Σ heads / band swap change of j0): rem "
                     f"{comp['rem'].sum() / (df.j0_B - df['j0_12-17_rem']).sum():.3f}, inj "
                     f"{comp['inj'].sum() / (df['j0_12-17_inj'] - df.j0_S).sum():.3f}")
    loo = loo.assign(rank=lambda d: (d.lost_c_rem + d.lost_c_inj) / 2).sort_values("rank", ascending=False)
    loo.to_csv(out / "heads_loo_ig.csv")
    cols = [c for c in ("lost_c_rem", "lost_c_inj", "lost_j0_rem", "lost_j0_inj", "ig_j0_rem", "ig_j0_inj")
            if c in loo]
    lines.append("== heads: share lost when left out of the band swap (c, j0), and IG share of j0\n"
                 + loo[cols].head(16).round(3).to_string())
    if ig is not None:
        lines.append("== heads by IG share of j0 (mean of rem and inj)\n" + loo[cols].assign(
            ig=lambda d: (d.ig_j0_rem + d.ig_j0_inj) / 2).sort_values("ig", ascending=False).head(16).round(3)
            .to_string())
    heads = loo
    z = np.load(out / "mass.npz")
    mass, regions = z["mass"], list(z["regions"])  # (pairs, S/B, step, layer, H, R, qg)
    recs = []
    for name in heads.head(10).index:
        L, h = int(name[2:name.index("h")]), int(name[name.index("h") + 1:])
        for qg, qn in ((0, "all"), (1, "exec")):
            for stp, sn in ((slice(0, 1), "k0"), (slice(None), "all_k")):
                mS = mass[:, 0, stp, L, h, :, qg].mean((0, 1))
                mB = mass[:, 1, stp, L, h, :, qg].mean((0, 1))
                recs.append(dict(head=name, queries=qn, steps=sn,
                                 **{f"S_{r}": mS[i] for i, r in enumerate(regions)},
                                 **{f"d_{r}": mB[i] - mS[i] for i, r in enumerate(regions)}))
    mt = pd.DataFrame(recs)
    mt.to_csv(out / "mass_top_heads.csv", index=False)
    lines.append("== top heads: attention mass in S and its change S → B (B − S), per key region\n"
                 + mt.round(3).to_string(index=False))
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    else:
        main()
