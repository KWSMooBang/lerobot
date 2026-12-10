"""T075 circuit tracing 15단계 (#9 seed stability): do the VLM transcoder features come back when only the init seed
changes?

Seed 0 is the T049 transcoder (phase1/full). Seeds 1 and 2 are trained by `tc_train.py --variants "s1:seed1;s2:seed2"`
on the same frames in the same chunk order (only the initialisation differs).

collect: run the deployed policy (bf16) on a fixed frame sample (the phase-4 sweep frames, every --stride-th), hook the
         VLM MLP input at each layer, and store every seed's TopK code (all features) for every valid prefix token,
         with token meta (frame, position, region, token id).
compare: per layer, seed 0 against seed b (1, 2), and seed 1 against seed 2:
         - activation correlation of every feature with every feature of the other seed on the sampled tokens
           (sparse × dense blocks on GPU) -> best match both ways, and the decoder / encoder cosine of that pair;
         - best decoder cosine overall (weights only, no data);
         - for the named (phase-4 labels) and graph-selected (phase-4 selected.csv) features: R² of the feature from its
           5 best-correlated features of the other seed (catches splitting), top tokens or position map of the match.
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

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SHORTCUT = HERE.parent
for p in (str(HERE), str(SHORTCUT), str(SHORTCUT / "sae"), str(SHORTCUT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

CT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing")
P4 = CT / "phase4" / "run1"
TXT0 = 768
REGIONS = ["cam1", "cam2", "cam3", "text"]
BINS = [(-1, 0, "dead"), (0, 1e-3, "<0.1%"), (1e-3, 1e-2, "0.1–1%"), (1e-2, 0.1, "1–10%"), (0.1, 0.3, "10–30%"),
        (0.3, 1.01, ">30% (dense)")]


class StopPrefix(Exception):
    pass


def seed_dirs(args: Any, L: int) -> dict[int, Path]:
    d = {0: Path(args.seed0_root) / f"pg{L:02d}"}
    for s in args.seeds:
        d[s] = Path(args.tc_root) / f"s{s}" / f"pg{L:02d}"
    return d


def collect(args: Any, out: Path, log: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, gpu_lock, resolve_model
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        from common import load_policy

        frames = pd.read_csv(P4 / "frames.csv")
        frames = frames.iloc[:: args.stride].reset_index(drop=True)
        if args.limit:
            frames = frames.iloc[: args.limit]
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, _post, _ep, _epo, tokenizer, _ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda",
                                                                 m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        tcs = {(L, s): Transcoder.load(p, "cuda").eval() for L in args.layers for s, p in seed_dirs(args, L).items()}
        log(f"collect: {len(frames)} frames, layers {args.layers}, seeds {[0, *args.seeds]}")
        mods = model.paligemma_with_expert.paligemma.model.language_model.layers
        deepest = max(args.layers)
        st: dict[str, Any] = {}
        codes: dict[tuple, dict[str, list]] = {k: {"idx": [], "val": []} for k in tcs}
        meta: dict[str, list] = {"frame": [], "pos": [], "tok": []}

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            o = orig_embed(*a, **kw)
            st["pad"] = o[1]
            return o

        def hook_for(L: int) -> Any:
            def pg_hook(_m: Any, inp: tuple, out_: Any) -> None:
                x = inp[0][st["pad"]].float()
                y = out_[st["pad"]].float()  # an SAE (cfg.sae) encodes the MLP output
                with torch.no_grad():
                    for s in [0, *args.seeds]:
                        vals, idx, _ = tcs[(L, s)].encode(y if tcs[(L, s)].cfg.sae else x)
                        codes[(L, s)]["idx"].append(idx.to(torch.int16).cpu().numpy())
                        codes[(L, s)]["val"].append(vals.half().cpu().numpy())
                if L == deepest:
                    raise StopPrefix

            return pg_hook

        orig_embed = model.embed_prefix
        model.embed_prefix = embed_wrapped
        hs = [mods[L].mlp.register_forward_hook(hook_for(L)) for L in args.layers]
        torch.manual_seed(0)
        f0 = 0
        try:
            for bi, batch in enumerate(DataLoader(Subset(ds, frames.ds_index.tolist()), batch_size=args.batch,
                                                  num_workers=8)):
                ob = pre(batch)
                with torch.inference_mode():
                    try:
                        policy.predict_action_chunk(ob)
                    except StopPrefix:
                        pass
                pad = st["pad"].cpu().numpy()
                tok = ob["observation.language.tokens"].cpu().numpy()
                b_, p_ = np.nonzero(pad)
                meta["frame"].append((b_ + f0).astype(np.int32))
                meta["pos"].append(p_.astype(np.int16))
                tt = np.full(len(p_), -1, np.int32)
                tx = p_ >= TXT0
                tt[tx] = tok[b_[tx], p_[tx] - TXT0]
                meta["tok"].append(tt)
                f0 += pad.shape[0]
                if bi % 10 == 0:
                    log(f"batch {bi}: {f0} / {len(frames)} frames")
        finally:
            for h in hs:
                h.remove()
            model.embed_prefix = orig_embed
        save = {k: np.concatenate(v) for k, v in meta.items()}
        for (L, s), d in codes.items():
            save[f"idx_{L}_{s}"] = np.concatenate(d["idx"])
            save[f"val_{L}_{s}"] = np.concatenate(d["val"])
        np.savez(out / "codes.npz", **save)
        frames.to_csv(out / "frames.csv", index=False)
        vocab = {int(t): tokenizer.decode([int(t)]) for t in np.unique(save["tok"]) if t >= 0}
        (out / "vocab.json").write_text(json.dumps(vocab))
        log(f"codes saved: {len(save['pos'])} tokens")


def named_features() -> pd.DataFrame:
    lab = json.loads((P4 / "labels.json").read_text())
    rows = []
    for k, v in lab.items():
        if not k.startswith("VLM"):
            continue
        L, f = k.split()
        rows.append(dict(layer=int(L[3:]), feature=int(f[1:]), kind=v["kind"], modality=v["modality"],
                         confidence=v["confidence"], label=v["label"]))
    return pd.DataFrame(rows)


def compare(args: Any, out: Path, log: Any) -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    import torch
    from collect import gpu_lock
    from transcoder import Transcoder

    with ExitStack() as stack:
        if args.device == "cuda":
            gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
        dev = args.device
        z = np.load(out / "codes.npz")
        pos, tok, frame = z["pos"].astype(np.int64), z["tok"], z["frame"]
        region = np.minimum(pos // 256, 3)
        vocab = {int(k): v for k, v in json.loads((out / "vocab.json").read_text()).items()}
        n_tok = len(pos)
        named = named_features()
        sel = pd.read_csv(P4 / "selected.csv")
        sel = sel[sel.stream == "pre"]
        log(f"compare: {n_tok} tokens ({np.bincount(region, minlength=4).tolist()} per region)")
        pairs = [(0, s) for s in args.seeds] + ([(args.seeds[0], args.seeds[1])] if len(args.seeds) > 1 else [])
        rows_all, rows_feat, rows_named = [], [], []
        reg_t = torch.tensor(region, device=dev)
        pos_t = torch.tensor(pos, device=dev)
        n_pos = int(pos.max()) + 1

        def sparse_of(L: int, s: int) -> tuple[Any, Any, Any]:
            idx = torch.tensor(z[f"idx_{L}_{s}"].astype(np.int64), device=dev)
            val = torch.tensor(z[f"val_{L}_{s}"].astype(np.float32), device=dev)
            return idx, val, None

        for L in args.layers:
            dirs = seed_dirs(args, L)
            W = {s: Transcoder.load(p, "cpu") for s, p in dirs.items()}
            F = W[0].cfg.n_feat
            code = {s: sparse_of(L, s) for s in dirs}
            stats = {}
            for s, (idx, val, _) in code.items():
                cnt = torch.zeros(F, device=dev).index_add_(0, idx.flatten(), (val.flatten() > 0).float())
                sm = torch.zeros(F, device=dev).index_add_(0, idx.flatten(), val.flatten())
                sq = torch.zeros(F, device=dev).index_add_(0, idx.flatten(), val.flatten() ** 2)
                mu = sm / n_tok
                sd = (sq / n_tok - mu**2).clamp_min(0).sqrt()
                stats[s] = dict(freq=cnt / n_tok, mu=mu, sd=sd)
            rows_t = torch.arange(n_tok, device=dev)[:, None].expand(-1, code[0][0].shape[1])

            def csr_T(s: int) -> Any:  # (F, N) sparse
                idx, val, _ = code[s]
                m_ = val.flatten() > 0
                ii = torch.stack([idx.flatten()[m_], rows_t.flatten()[m_]])
                return torch.sparse_coo_tensor(ii, val.flatten()[m_], (F, n_tok)).coalesce().to_sparse_csr()

            def dense_cols(s: int, f0: int, f1: int) -> Any:  # (N, f1-f0)
                idx, val, _ = code[s]
                m_ = (idx >= f0) & (idx < f1) & (val > 0)
                D = torch.zeros(n_tok, f1 - f0, device=dev)
                D[rows_t[m_], idx[m_] - f0] = val[m_]
                return D

            def unit(w: Any) -> Any:
                return torch.nn.functional.normalize(w.float(), dim=1).to(dev)

            dec = {s: unit(W[s].W_dec.detach()) for s in dirs}
            enc = {s: unit(W[s].W_enc.detach()) for s in dirs}
            special = [] if W[0].cfg.sae else sorted(set(named[named.layer == L].feature) |
                                                     set(sel[sel.layer == L].feature))
            for a, b in pairs:
                t0 = time.time()
                BT = csr_T(b)
                best_ab = torch.full((F,), -2.0, device=dev)
                arg_ab = torch.zeros(F, dtype=torch.long, device=dev)
                best_ba = torch.full((F,), -2.0, device=dev)
                arg_ba = torch.zeros(F, dtype=torch.long, device=dev)
                top5 = {}
                sa, sb = stats[a], stats[b]
                ok_b = sb["sd"] > 0
                bk = args.block
                for f0 in range(0, F, bk):
                    f1 = min(F, f0 + bk)
                    D = dense_cols(a, f0, f1)
                    S = torch.sparse.mm(BT, D)  # (F_b, bk) = Σ_n b_j a_i
                    C = (S / n_tok - sb["mu"][:, None] * sa["mu"][None, f0:f1]) / (
                        sb["sd"][:, None] * sa["sd"][None, f0:f1]).clamp_min(1e-12)
                    C[~ok_b] = -2
                    C[:, sa["sd"][f0:f1] == 0] = -2
                    v, j = C.max(0)
                    best_ab[f0:f1], arg_ab[f0:f1] = v, j
                    v2, i2 = C.max(1)
                    upd = v2 > best_ba
                    best_ba[upd], arg_ba[upd] = v2[upd], (i2 + f0)[upd]
                    for f in special:
                        if f0 <= f < f1:
                            top5[f] = C[:, f - f0].topk(5).indices
                    del D, S, C
                # weights: best decoder / encoder cosine overall, and of the activation-matched pair
                best_dec = torch.empty(F, device=dev)
                arg_dec = torch.empty(F, dtype=torch.long, device=dev)
                best_enc = torch.empty(F, device=dev)
                for f0 in range(0, F, bk):
                    f1 = min(F, f0 + bk)
                    best_dec[f0:f1], arg_dec[f0:f1] = (dec[a][f0:f1] @ dec[b].T).max(1)
                    best_enc[f0:f1] = (enc[a][f0:f1] @ enc[b].T).max(1).values
                pair_dec = (dec[a] * dec[b][arg_ab]).sum(1)
                pair_enc = (enc[a] * enc[b][arg_ab]).sum(1)
                fa = sa["freq"]
                df = pd.DataFrame(dict(
                    layer=L, a=a, b=b, feature=np.arange(F), freq=fa.cpu().numpy(), corr=best_ab.cpu().numpy(),
                    match=arg_ab.cpu().numpy(), match_freq=sb["freq"][arg_ab].cpu().numpy(),
                    pair_dec_cos=pair_dec.cpu().numpy(), pair_enc_cos=pair_enc.cpu().numpy(),
                    best_dec_cos=best_dec.cpu().numpy(), best_enc_cos=best_enc.cpu().numpy(),
                    dec_match_same=(arg_dec == arg_ab).cpu().numpy(), corr_back=best_ba[arg_ab].cpu().numpy(),
                    mutual=(arg_ba[arg_ab] == torch.arange(F, device=dev)).cpu().numpy()))
                rows_feat.append(df)
                alive_b = (sb["freq"] > 0).cpu().numpy()
                rows_all.append(dict(layer=L, a=a, b=b, alive_a=int((fa > 0).sum()), alive_b=int(alive_b.sum()),
                                     b_corr_ge07=float((best_ba.cpu().numpy()[alive_b] >= 0.7).mean())))
                # named / graph features: split check, meaning of the match
                for f in special:
                    if f not in top5:
                        continue
                    ja = dense_cols(a, f, f + 1)[:, 0]
                    jj = top5[f]
                    X = torch.stack([dense_cols(b, int(j), int(j) + 1)[:, 0] for j in jj], 1)
                    X1 = torch.cat([X, torch.ones(n_tok, 1, device=dev)], 1)
                    Xc, yc = X1.double().cpu(), ja.double().cpu()
                    coef = torch.linalg.lstsq(Xc, yc[:, None], driver="gelsd").solution
                    res = yc - (Xc @ coef)[:, 0]
                    r2 = float(1 - res.var() / yc.var().clamp_min(1e-12))
                    jb = dense_cols(b, int(arg_ab[f]), int(arg_ab[f]) + 1)[:, 0]
                    row = dict(layer=L, a=a, b=b, feature=f, freq=float(fa[f]), corr=float(best_ab[f]),
                               match=int(arg_ab[f]), match_freq=float(sb["freq"][arg_ab[f]]),
                               pair_dec_cos=float(pair_dec[f]), best_dec_cos=float(best_dec[f]), r2_top5=r2,
                               top5_corr=[round(float(x), 3) for x in
                                          ((X - X.mean(0)) * (ja - ja.mean())[:, None]).mean(0)
                                          / (X.std(0, unbiased=False) * ja.std(unbiased=False)).clamp_min(1e-12)])
                    for nm, v_ in (("a", ja), ("b", jb)):
                        tot = float(v_.sum()) or 1.0
                        reg = torch.zeros(4, device=dev).index_add_(0, reg_t, v_)
                        row[f"{nm}_regions"] = [round(float(x) / tot, 3) for x in reg]
                        txt = (reg_t == 3) & (v_ > 0)
                        if txt.any():
                            tk = torch.tensor(tok, device=dev)[txt]
                            u, inv = torch.unique(tk, return_inverse=True)
                            mass = torch.zeros(len(u), device=dev).index_add_(0, inv, v_[txt])
                            o = mass.argsort(descending=True)[:4]
                            row[f"{nm}_top_tokens"] = [(vocab.get(int(u[i]), "?"), round(float(mass[i]) / tot, 3))
                                                       for i in o]
                    # position map over the wrist camera (mean activation per position 256..511)
                    maps = []
                    for v_ in (ja, jb):
                        mm = torch.zeros(n_pos, device=dev).index_add_(0, pos_t, v_)
                        cc = torch.zeros(n_pos, device=dev).index_add_(0, pos_t, torch.ones_like(v_))
                        maps.append((mm / cc.clamp_min(1))[256:512])
                    row["cam2_map_corr"] = float(torch.corrcoef(torch.stack(maps))[0, 1]) if maps[0].std() > 0 and \
                        maps[1].std() > 0 else float("nan")
                    rows_named.append(row)
                log(f"L{L} seeds {a}->{b}: {time.time() - t0:.0f}s; alive {int((fa > 0).sum())}, "
                    f"corr>=0.7 {(best_ab[fa > 0] >= 0.7).float().mean():.3f}")
                del BT
        pd.concat(rows_feat).to_csv(out / "features.csv.gz", index=False)
        pd.DataFrame(rows_all).to_csv(out / "pairs.csv", index=False)
        nm = pd.DataFrame(rows_named)
        if len(nm):
            nm = nm.merge(named, on=["layer", "feature"], how="left")
            nm["in_graph"] = nm.apply(lambda r: bool(((sel.layer == r.layer) & (sel.feature == r.feature)).any()),
                                      axis=1)
        nm.to_json(out / "named.json", orient="records", force_ascii=False, indent=1)
        (out / "run.json").write_text(json.dumps(dict(args=vars(args), n_tok=int(n_tok),
                                                      regions=np.bincount(region, minlength=4).tolist(),
                                                      frames=int(frame.max() + 1)), indent=1))
    summarize(out)


def summarize(out: Path) -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    f = pd.read_csv(out / "features.csv.gz")
    nm = pd.read_json(out / "named.json")
    lines = [json.dumps(json.loads((out / "run.json").read_text()) | {"args": None})]
    f = f[f.freq > 0].copy()
    lines.append("== alive features of seed a: share whose best match in seed b has activation corr ≥ t, and decoder cos")
    agg = f.groupby(["layer", "a", "b"]).agg(
        n=("feature", "size"), corr_med=("corr", "median"), ge09=("corr", lambda x: (x >= 0.9).mean()),
        ge07=("corr", lambda x: (x >= 0.7).mean()), ge05=("corr", lambda x: (x >= 0.5).mean()),
        dec07=("best_dec_cos", lambda x: (x >= 0.7).mean()), pair_dec_med=("pair_dec_cos", "median"),
        mutual=("mutual", "mean"))
    lines.append(agg.round(3).to_string())
    lines.append("== by activation frequency (seed a), share with corr ≥ 0.7 / median corr / median decoder cos of the pair")
    f["bin"] = pd.cut(f.freq, [b[0] for b in BINS[1:]] + [BINS[-1][1]], labels=[b[2] for b in BINS[1:]])
    tb = f.groupby(["layer", "a", "b", "bin"], observed=True).agg(
        n=("feature", "size"), ge07=("corr", lambda x: (x >= 0.7).mean()), corr_med=("corr", "median"),
        dec_med=("pair_dec_cos", "median"))
    lines.append(tb.round(3).to_string())
    if not len(nm):  # SAE run: the phase-4 named features are transcoder features
        txt = "\n".join(lines)
        (out / "summary.txt").write_text(txt)
        print(txt)
        return
    lines.append("== named and graph features (seed 0 vs seed b): best corr, R² from the 5 best, decoder cos, meaning")
    for _, r in nm[nm.a == 0].sort_values(["layer", "feature", "b"]).iterrows():
        lab = r["label"] if isinstance(r["label"], str) else "(graph only)"
        tt = ""

        def fmt(lst: Any) -> str:
            return ", ".join(f"{t.strip()!r} {f_:.2f}" for t, f_ in lst[:2]) if isinstance(lst, list) else "-"

        if r["modality"] == "text" or (isinstance(r.get("a_regions"), list) and r["a_regions"][3] > 0.5):
            tt = f" | tokens a {fmt(r.get('a_top_tokens'))}; b {fmt(r.get('b_top_tokens'))}"
        else:
            tt = f" | regions a {r.get('a_regions')} b {r.get('b_regions')}"
        lines.append(f"VLM{r['layer']} f{r['feature']} s{r['b']}: corr {r['corr']:.2f} (match f{r['match']}, "
                     f"freq {r['freq']:.4f}→{r['match_freq']:.4f}), R²5 {r['r2_top5']:.2f}, dec {r['pair_dec_cos']:.2f}, "
                     f"cam2 map {r['cam2_map_corr']:.2f}{tt} | {lab[:50]}")
    lines.append("== named features, mean over seeds 1, 2")
    g = nm[(nm.a == 0) & nm.label.notna()].groupby(["kind", "confidence"]).agg(
        n=("feature", "size"), corr=("corr", "mean"), ge07=("corr", lambda x: (x >= 0.7).mean()),
        r2=("r2_top5", "mean"), dec=("pair_dec_cos", "mean"))
    lines.append(g.round(3).to_string())
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=[13, 15])
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2])
    ap.add_argument("--tc-root", default=str(CT / "phase15" / "tc"))
    ap.add_argument("--seed0-root", default=str(CT / "phase1" / "full"),
                    help="seed 0 dictionaries (<root>/pg{L}); T079 points it at the seed-0 SAEs")
    ap.add_argument("--stride", type=int, default=5, help="every Nth phase-4 sweep frame")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--device", default="cuda", help="compare: cpu for a logic test")
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--stage", default="all", choices=["all", "collect", "compare", "summarize"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    if args.stage in ("all", "collect"):
        collect(args, out, log)
    if args.stage in ("all", "compare"):
        compare(args, out, log)
    if args.stage == "summarize":
        summarize(out)


if __name__ == "__main__":
    main()
