"""Circuit tracing T073 (b2): contrastive attribution of the grasp decision at the VLM → action-expert boundary.

The single-frame graphs (b) measure each node against removal (a zero baseline). The decision is a contrast: approach
frame A vs grasp frame B. Here the contrast is split exactly (integrated gradients) over the VLM keys and values at
the image positions, per camera and per layer:
  S = B's cache with A's entries at every image position (B's text, padding and noise; S ≈ A, T073 (a)),
  cache(α) = S + α (B − S) at image positions (keys and values together),
  attribution(part, camera, layer) = Σ_positions mean_α ∂y/∂part(α) · (B − S)   (midpoint rule, --steps points).
The value part is split further by stopping gradients through every action-expert attention probability (the
forward values are unchanged; gradients are additive over computation paths, so the split is exact):
  v_carried: the value change carried with the action expert's attention held where it is,
  v_attn = v − v_carried: the value change acting through changed action-expert attention downstream (later action
  expert layers' queries move because the carried content moved).
Keys act only through attention, so k is wholly "through attention".

Targets (--target):
  j0: the graphs' target, J = − mean velocity of the gripper over chunk positions 0–9 at the first denoising step.
  c:  the final normalised gripper action over chunk positions 0–9 after all 10 steps (T073 (a)'s score; nearly
      binary, so the midpoint rule may not converge: the path values are saved in path.csv).
Same noise for S, B and every α. The attributions add up to y_B − y_S up to the integration error (reported).

Usage: python phase13_ig.py --out <dir> --gpu 4 [--target j0] [--steps 32] [--limit N]
       python phase13_ig.py --summarize <dir>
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

ROOT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13")
GRIP, EXEC = 6, 10
CAMS = (("cam1", (0, 256)), ("cam2", (256, 512)), ("cam3", (512, TXT0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--target", choices=["j0", "c"], default="j0")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="this many pairs per suite")
    ap.add_argument("--patch-p", action="store_true",
                    help="instead of IG: swap the action expert's attention patterns between S and B (both targets)")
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

    # eager attention with the probabilities detached on request (values unchanged); GemmaAttention looks the
    # function up in its module at call time, so this reaches the action expert's layers
    # --patch-p: "record" stores every action-expert attention pattern in call order, "replay" uses them instead
    orig_eager = mg.eager_attention_forward
    det = {"on": False, "pmode": None, "store": [], "i": 0, "nL": 18, "layers": range(18)}

    def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):  # noqa: ANN001, ANN202
        if not det["on"] and det["pmode"] is None:
            return orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        ks, vs = mg.repeat_kv(key, module.num_key_value_groups), mg.repeat_kv(value, module.num_key_value_groups)
        live = det["pmode"] != "replay" or (det["i"] % det["nL"]) not in det["layers"]
        if not live:
            w = det["store"][det["i"]]
            det["i"] += 1
        else:
            if det["pmode"] == "replay":
                det["i"] += 1
            w = torch.matmul(query, ks.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            if det["pmode"] == "record":
                det["store"].append(w)
        if det["on"]:
            w = w.detach()
        return torch.matmul(w, vs).transpose(1, 2).contiguous(), w

    mg.eager_attention_forward = eager

    t0 = time.time()
    pairs = pd.read_csv(ROOT / "run_a" / "pairs.csv")
    if args.limit:
        pairs = pd.concat([g.head(args.limit) for _, g in pairs.groupby("suite")])
    pairs = pairs.reset_index(drop=True)
    rows, checks, path, prows, pos_rows = [], [], [], [], []
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        model.requires_grad_(False)
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        prefix, sample, _ = listen_tools(policy)
        n_ae = len(model.paligemma_with_expert.gemma_expert.model.layers)
        det.update(nL=n_ae, layers=range(n_ae))
        bands = {"0-5": range(0, 6), "6-11": range(6, 12), "12-17": range(12, 18)} if n_ae == 18 else {}
        shape = (model.config.chunk_size, model.config.max_action_dim)
        alphas = (np.arange(args.steps) + 0.5) / args.steps
        inter = [int(x) for ab in zip(pairs.idx_A, pairs.idx_B, strict=True) for x in ab]
        dl = DataLoader(Subset(ds, inter), batch_size=2 * args.batch, num_workers=8)
        fi = 0
        for bi, batch in enumerate(dl):
            nb = len(batch["episode_index"]) // 2
            g = torch.Generator(device="cpu").manual_seed(bi)
            noise = torch.randn((nb, *shape), generator=g).cuda()
            with torch.no_grad():
                pad, lay, _tok, _msk = prefix(pre(batch))
            padB = pad[1::2]
            img = torch.zeros(pad.shape[1], dtype=torch.bool, device=pad.device)
            img[:TXT0] = True
            mm = img[None, None, :, None]
            S = [(torch.where(mm, k[0::2], k[1::2]), torch.where(mm, v[0::2], v[1::2]), sw) for k, v, sw in lay]
            B = [(k[1::2], v[1::2], sw) for k, v, sw in lay]
            A = [(k[0::2], v[0::2], sw) for k, v, sw in lay]

            def y_of(layers: list, pad_: torch.Tensor = padB) -> torch.Tensor:
                if args.target == "c":
                    return sample(pad_, layers, noise)[:, :EXEC, GRIP].mean(1)
                t = torch.ones(nb, dtype=torch.float32, device=noise.device)
                vel = model.denoise_step(prefix_pad_masks=pad_, past_key_values=DynamicCache(tuple(layers)),
                                         x_t=noise, timestep=t)
                return -vel[:, :EXEC, GRIP].float().mean(1)

            if args.patch_p:
                mb = pairs.iloc[fi : fi + nb]
                res = {}
                with torch.no_grad():
                    for tgt in ("j0", "c"):
                        args.target = tgt
                        P = {}
                        for name, cache in (("S", S), ("B", B)):
                            det.update(pmode="record", store=[], i=0)
                            res[f"{tgt}_{name}"] = y_of(cache).float().cpu().numpy()
                            P[name] = det["store"]
                        conds = [("B|P_S", B, "S", range(n_ae)), ("S|P_B", S, "B", range(n_ae)),
                                 ("B|P_B", B, "B", range(n_ae))]
                        for bn, br in bands.items():  # the swap in one band of action-expert layers only
                            conds += [(f"B|P_S@{bn}", B, "S", br), (f"S|P_B@{bn}", S, "B", br)]
                        for name, cache, pn, br in conds:
                            det.update(pmode="replay", store=P[pn], i=0, layers=br)
                            res[f"{tgt}_{name}"] = y_of(cache).float().cpu().numpy()
                            assert det["i"] == len(P[pn])
                        det.update(pmode=None, store=[], i=0, layers=range(n_ae))
                    # the final gripper per chunk position along the straight path S → B (image keys and values)
                    for al in np.linspace(0, 1, 17):
                        mix = [((ks.float() + al * (kb.float() - ks.float())).to(ks.dtype),
                                (vs.float() + al * (vb.float() - vs.float())).to(vs.dtype), sw)
                               for (ks, vs, sw), (kb, vb, _) in zip(S, B, strict=True)]
                        g_pos = sample(padB, mix, noise)[:, :EXEC, GRIP].cpu().numpy()
                        for i in range(nb):
                            pos_rows.append(dict(pair=fi + i, suite=mb.suite.iloc[i], alpha=float(al),
                                                 **{f"p{j}": float(g_pos[i, j]) for j in range(EXEC)}))
                for i in range(nb):
                    prows.append(dict(pair=fi + i, episode_index=int(mb.episode_index.iloc[i]),
                                      suite=mb.suite.iloc[i], **{k: float(v[i]) for k, v in res.items()}))
                fi += nb
                pp = pd.DataFrame(prows)
                log(f"batch {bi}: {fi}/{len(pairs)}; c_S {pp.c_S.mean():.3f} c_B {pp.c_B.mean():.3f} "
                    f"c_B|P_S {pp['c_B|P_S'].mean():.3f} c_S|P_B {pp['c_S|P_B'].mean():.3f}; replay check "
                    f"{(pp['c_B|P_B'] - pp.c_B).abs().max():.1e}")
                continue
            with torch.no_grad():
                yS, yB = y_of(S).float(), y_of(B).float()
                yA = y_of(A, pad[0::2]).float()
                if bi == 0:  # the patched attention: identical values with and without the detach
                    det["on"] = True
                    yB_det = y_of(B).float()
                    det["on"] = False
                    log(f"check: |y_B(detached P) − y_B| max {(yB_det - yB).abs().max().item():.2e}")
            dK = [(kb - ks).float() for (ks, _, _), (kb, _, _) in zip(S, B, strict=True)]
            dV = [(vb - vs).float() for (_, vs, _), (_, vb, _) in zip(S, B, strict=True)]
            nL = len(lay)
            gK = [torch.zeros_like(d) for d in dK]
            gV = [torch.zeros_like(d) for d in dV]
            gVc = [torch.zeros_like(d) for d in dV]
            for al in alphas:
                for detach in (False, True):
                    ks = [(s_[0].float() + al * d).to(s_[0].dtype) for s_, d in zip(S, dK, strict=True)]
                    vs = [(s_[1].float() + al * d).to(s_[1].dtype) for s_, d in zip(S, dV, strict=True)]
                    leaves = vs if detach else ks + vs
                    for x in leaves:
                        x.requires_grad_(True)
                    det["on"] = detach
                    try:
                        with torch.enable_grad():
                            y = y_of([(k_, v_, s_[2]) for k_, v_, s_ in zip(ks, vs, S, strict=True)])
                            gr = torch.autograd.grad(y.float().sum(), leaves)
                    finally:
                        det["on"] = False
                    if detach:
                        for L in range(nL):
                            gVc[L] += gr[L].float() / len(alphas)
                    else:
                        for L in range(nL):
                            gK[L] += gr[L].float() / len(alphas)
                            gV[L] += gr[nL + L].float() / len(alphas)
                        yv = y.detach().float().cpu().numpy()
                        for i in range(nb):
                            path.append(dict(pair=fi + i, alpha=float(al), y=float(yv[i])))
            mb = pairs.iloc[fi : fi + nb]
            tot = np.zeros(nb)
            for L in range(nL):
                for part, gg, dd in (("k", gK[L], dK[L]), ("v", gV[L], dV[L]), ("v_carried", gVc[L], dV[L])):
                    a = (gg * dd).sum(dim=(1, 3))  # (b, positions)
                    for cam, (p0, p1) in CAMS:
                        val = a[:, p0:p1].sum(1).cpu().numpy()
                        if part != "v_carried":
                            tot += val
                        for i in range(nb):
                            rows.append(dict(pair=fi + i, episode_index=int(mb.episode_index.iloc[i]),
                                             suite=mb.suite.iloc[i], layer=L, part=part, cam=cam, attr=float(val[i])))
            for i in range(nb):
                checks.append(dict(pair=fi + i, episode_index=int(mb.episode_index.iloc[i]), suite=mb.suite.iloc[i],
                                   y_S=float(yS[i]), y_B=float(yB[i]), y_A=float(yA[i]), sum_attr=float(tot[i]),
                                   c_A_runA=float(mb.c_A.iloc[i]), c_B_runA=float(mb.c_B.iloc[i])))
            fi += nb
            ck = pd.DataFrame(checks)
            log(f"batch {bi}: {fi}/{len(pairs)}; y_A {ck.y_A.mean():.3f} y_S {ck.y_S.mean():.3f} y_B {ck.y_B.mean():.3f};"
                f" completeness Σattr/(y_B − y_S) median {(ck.sum_attr / (ck.y_B - ck.y_S)).median():.3f}")
    if args.patch_p:
        pd.DataFrame(prows).to_csv(out / "patchp.csv", index=False)
        pd.DataFrame(pos_rows).to_csv(out / "path_positions.csv", index=False)
        (out / "run.json").write_text(json.dumps(dict(args=vars(args), pairs=len(prows), wall_s=time.time() - t0),
                                                 indent=1))
        summarize_patchp(out)
        return
    pd.DataFrame(rows).to_csv(out / "attr.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False)
    pd.DataFrame(path).to_csv(out / "path.csv", index=False)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), pairs=len(checks), wall_s=time.time() - t0),
                                             indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    df, ck = pd.read_csv(out / "attr.csv"), pd.read_csv(out / "checks.csv")
    ck["gap"] = ck.y_B - ck.y_S
    ck["complete"] = ck.sum_attr / ck.gap
    ok = ck.pair[ck.gap.abs() > 0.2]
    d = df[df.pair.isin(ok)]
    wide = d.pivot_table(index=["pair", "suite", "layer", "cam"], columns="part", values="attr").reset_index()
    wide["v_attn"] = wide.v - wide.v_carried
    long = wide.melt(id_vars=["pair", "suite", "layer", "cam"], value_vars=["k", "v", "v_carried", "v_attn"],
                     var_name="part", value_name="attr")
    G = ck.gap[ck.pair.isin(ok)].sum()
    lines = [f"pairs {len(ok)}/{len(ck)} with |y_B − y_S| > 0.2; y_A {ck.y_A.mean():.3f}, y_S {ck.y_S.mean():.3f}, "
             f"y_B {ck.y_B.mean():.3f}; completeness Σ(k + v)/(y_B − y_S) median {ck.complete.median():.3f} "
             f"[10%: {ck.complete.quantile(.1):.3f}, 90%: {ck.complete.quantile(.9):.3f}]; "
             f"Σ over pairs {ck.sum_attr[ck.pair.isin(ok)].sum() / G:.3f}"]
    res = {"by_part": long.groupby("part").attr.sum() / G,
           "by_cam": long.groupby(["cam", "part"]).attr.sum().unstack() / G}
    long["band"] = pd.cut(long.layer, [-1, 3, 8, 11, 14, 17], labels=["0-3", "4-8", "9-11", "12-14", "15-17"])
    res["by_band"] = long.groupby(["band", "part"], observed=True).attr.sum().unstack() / G
    res["by_layer_wrist"] = long[long.cam == "cam2"].groupby(["layer", "part"]).attr.sum().unstack() / G
    res["by_suite"] = long.groupby(["suite", "part"]).attr.sum().unstack().div(
        ck[ck.pair.isin(ok)].groupby("suite").gap.sum(), axis=0)
    per = long.groupby(["pair", "part"]).attr.sum().unstack().div(ck.set_index("pair").gap, axis=0).dropna()
    res["per_pair_share_quantiles"] = per.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    pd.set_option("display.width", 250)
    for k, v in res.items():
        lines.append(f"== share of y_B − y_S: {k}\n{v.round(3).to_string()}")
        v.to_csv(out / f"{k}.csv")
    if (out / "path.csv").exists():
        pth = pd.read_csv(out / "path.csv").merge(ck[["pair", "y_S", "y_B"]], on="pair")
        pth["frac"] = (pth.y - pth.y_S) / (pth.y_B - pth.y_S)
        q = pth[pth.pair.isin(ok)].groupby("alpha").frac.quantile([0.1, 0.5, 0.9]).unstack()
        lines.append(f"== path: (y(α) − y_S)/(y_B − y_S), quantiles over pairs\n{q.round(3).to_string()}")
        q.to_csv(out / "path_quantiles.csv")
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


def summarize_patchp(out: Path) -> None:
    """Shares of y_B − y_S: the action expert's attention patterns (all layers, all denoising steps) vs the rest."""
    pp = pd.read_csv(out / "patchp.csv")
    lines, tabs = [], []
    for tgt in ("j0", "c"):
        y = {k: pp[f"{tgt}_{k}"] for k in ("S", "B", "B|P_S", "S|P_B", "B|P_B")}
        gap = (y["B"] - y["S"]).sum()
        r = dict(target=tgt, y_S=y["S"].mean(), y_B=y["B"].mean(), replay_check=(y["B|P_B"] - y["B"]).abs().max(),
                 attn_inject=(y["S|P_B"] - y["S"]).sum() / gap, attn_remove=(y["B"] - y["B|P_S"]).sum() / gap,
                 carried_only=(y["B|P_S"] - y["S"]).sum() / gap)
        r["attn_shapley"] = (r["attn_inject"] + r["attn_remove"]) / 2
        if tgt == "c":
            r["flip_B_reopens_with_P_S"] = float((y["B|P_S"] < 0).mean())
            r["flip_S_closes_with_P_B"] = float((y["S|P_B"] > 0).mean())
        for bn in ("0-5", "6-11", "12-17"):
            if f"{tgt}_B|P_S@{bn}" in pp:
                r[f"attn_inject@{bn}"] = (pp[f"{tgt}_S|P_B@{bn}"] - y["S"]).sum() / gap
                r[f"attn_remove@{bn}"] = (y["B"] - pp[f"{tgt}_B|P_S@{bn}"]).sum() / gap
                if tgt == "c":
                    r[f"flip_inject@{bn}"] = float((pp[f"{tgt}_S|P_B@{bn}"] > 0).mean())
                    r[f"flip_remove@{bn}"] = float((pp[f"{tgt}_B|P_S@{bn}"] < 0).mean())
        tabs.append(r)
    t = pd.DataFrame(tabs).set_index("target")
    t.to_csv(out / "patchp_summary.csv")
    lines.append(f"pairs {len(pp)}\n{t.round(3).T.to_string()}")
    for tgt in ("j0", "c"):
        g = pp.groupby("suite")
        s = pd.DataFrame({
            "attn_inject": g.apply(lambda d: (d[f"{tgt}_S|P_B"] - d[f"{tgt}_S"]).sum()
                                   / (d[f"{tgt}_B"] - d[f"{tgt}_S"]).sum(), include_groups=False),
            "attn_remove": g.apply(lambda d: (d[f"{tgt}_B"] - d[f"{tgt}_B|P_S"]).sum()
                                   / (d[f"{tgt}_B"] - d[f"{tgt}_S"]).sum(), include_groups=False)})
        lines.append(f"== {tgt} by suite\n{s.round(3).to_string()}")
    if (out / "path_positions.csv").exists():
        pos = pd.read_csv(out / "path_positions.csv")
        g = pos[[f"p{j}" for j in range(EXEC)]].to_numpy() > 0
        first = np.where(g.any(1), g.argmax(1), EXEC)
        # closed positions form one block reaching the end of the executed chunk (open … open close … close)
        suffix = np.array([(not r.any()) or r[r.argmax():].all() for r in g])
        pos = pos.assign(n_closed=g.sum(1), first_closed=first, suffix=suffix,
                         binary=(np.abs(pos[[f"p{j}" for j in range(EXEC)]].to_numpy()) > 0.8).mean(1))
        q = pos.groupby("alpha").agg(n_closed=("n_closed", "mean"), first_closed=("first_closed", "mean"),
                                     first_closed_med=("first_closed", "median"), one_block=("suffix", "mean"),
                                     binary=("binary", "mean"))
        q.to_csv(out / "path_positions_summary.csv")
        lines.append("== final gripper per chunk position along S → B (closed = value > 0; first_closed = 10 if "
                     f"none; one_block = closed positions run to the end of the chunk; binary = |value| > 0.8)\n"
                     f"{q.round(3).to_string()}")
    txt = "\n".join(lines)
    print(txt)
    (out / "summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        d = Path(sys.argv[2])
        summarize_patchp(d) if (d / "patchp.csv").exists() else summarize(d)
    else:
        main()
