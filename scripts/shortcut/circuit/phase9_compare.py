"""Circuit tracing T059 (b): do position-centred transcoders split the dense VLM features?

T059 (a) showed that the graphs' dense VLM features are partly a fixed per-position pattern. `tc_train.py
--center-pos` retrains VLM layers 13 and 15 with the per-position means of MLP input and output given for free
(phase9/tc_center). This runs the deployed policy on T054 sweep frames (15 episodes per suite × 10 frames),
encodes the MLP inputs of those layers with the original and the centred transcoder, keeps the sparse codes, and
compares:
  - reconstruction (nMSE vs the per-position-mean-only predictor),
  - how many features are dense (on for > 30% of a region's tokens) and the share of decoder-weighted
    activation mass they carry,
  - for each T054 graph feature at these layers, which centred features carry its variation (correlation over
    the tokens of its main region; R² of the per-position mean plus the top-10 centred features, cross-fitted),
  - the T059 (a) variance decomposition for the top centred features.

Usage: python phase9_compare.py --out <dir> --gpu 4 [--analyze-only]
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
import pandas as pd  # noqa: E402

CT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing"
REG = {"cam1": (0, 256), "cam2": (256, 512), "text": (768, 968)}


class StopPrefix(Exception):  # noqa: N818
    pass


def region_of(pos: np.ndarray) -> np.ndarray:
    r = np.full(pos.shape, -1)
    for i, (a, b) in enumerate(REG.values()):
        r[(pos >= a) & (pos < b)] = i
    return r


def collect(args: Any, out: Path, frames: pd.DataFrame, layers: list[int], log: Any) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, gpu_lock, resolve_model
    from common import load_policy
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        tcs = {(d, L): Transcoder.load(Path(root_) / f"pg{L:02d}", "cuda").eval()
               for d, root_ in (("old", args.tc_old), ("new", args.tc_new)) for L in layers}
        mods = model.paligemma_with_expert.paligemma.model.language_model.layers
        st: dict[str, Any] = {}
        buf: dict[tuple, list] = {}

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            o = orig_embed(*a, **kw)
            st["pad"] = o[1]
            return o

        def hook_for(L: int) -> Any:
            def h(_m: Any, inp: tuple, outp: Any) -> None:
                pad = st["pad"]
                pos = torch.arange(pad.shape[1], device=pad.device)[None].expand_as(pad)
                fid = torch.arange(pad.shape[0], device=pad.device)[:, None].expand_as(pad) + st["f0"]
                x, y, p = inp[0][pad].float(), outp[pad].float(), pos[pad]
                buf.setdefault(("meta", L), []).append(
                    np.stack([fid[pad].cpu().numpy(), p.cpu().numpy()], 1).astype(np.int32))
                buf.setdefault(("y2", L), []).append(y.pow(2).sum(-1).cpu().numpy())
                buf.setdefault(("ysum", L), []).append(y.sum(0).cpu().numpy())
                for d in ("old", "new"):
                    tc = tcs[(d, L)]
                    with torch.no_grad():
                        vals, idx, _ = tc.encode(x, None, p if tc.cfg.n_pos else None)
                        se = (y - tc.decode(vals, idx, pos=p if tc.cfg.n_pos else None)).pow(2).sum(-1)
                    buf.setdefault((d, "idx", L), []).append(idx.to(torch.int16).cpu().numpy())
                    buf.setdefault((d, "val", L), []).append(vals.half().cpu().numpy())
                    buf.setdefault((d, "se", L), []).append(se.cpu().numpy())
                    if tc.cfg.n_pos:
                        buf.setdefault(("pos_se", L), []).append((y - tc.pos_offset(p)).pow(2).sum(-1).cpu().numpy())
                if L == max(layers):
                    raise StopPrefix

            return h

        orig_embed = model.embed_prefix
        model.embed_prefix = embed_wrapped
        hs = [mods[L].mlp.register_forward_hook(hook_for(L)) for L in layers]
        n = 0
        try:
            for bi, batch in enumerate(DataLoader(Subset(ds, frames.ds_index.tolist()), batch_size=args.batch,
                                                  num_workers=8)):
                st["f0"] = n
                n += len(batch["episode_index"])
                with torch.inference_mode():
                    try:
                        policy.predict_action_chunk(pre(batch))
                    except StopPrefix:
                        pass
                if bi % 10 == 0:
                    log(f"batch {bi}: {n} / {len(frames)} frames")
        finally:
            for h in hs:
                h.remove()
            model.embed_prefix = orig_embed
        save = {}
        for k, v in buf.items():
            key = "_".join(str(x) for x in k)
            save[key] = np.stack(v).sum(0) if k[0] == "ysum" else np.concatenate(v)
        np.savez(out / "codes.npz", **save)
        log(f"saved codes for {n} frames")


def analyze(args: Any, out: Path, frames: pd.DataFrame, layers: list[int], log: Any) -> None:
    import torch
    from phase9_dense import vlm_decomp
    from transcoder import Transcoder

    z = np.load(out / "codes.npz")
    sel = pd.read_csv(Path(args.sweep) / "selected.csv")
    cards = {(c["stream"], c["layer"], c["feature"]): c for c in json.loads((Path(args.sweep) / "cards.json").read_text())}
    task = pd.factorize(frames.task)[0]
    rng = np.random.default_rng(0)
    epi = pd.factorize(frames.episode_index)[0]
    fold = (rng.permutation(epi.max() + 1) % 2)[epi]
    prog = frames.progress.to_numpy(float)
    st = np.load(Path(args.sweep) / "sweep.npz")["state"][frames.sweep_row.to_numpy()]
    grip = (st[:, 6] - st[:, 7]).astype(float)
    nf = len(frames)
    rec, dens_rows, match_rows, dec_rows = [], [], [], []
    for L in layers:
        meta = z[f"meta_{L}"]
        fid, pos = meta[:, 0], meta[:, 1]
        reg = region_of(pos)
        ysum, y2 = z[f"ysum_{L}"], z[f"y2_{L}"]
        var = y2.mean() - float((ysum / len(y2)) @ (ysum / len(y2)))
        r = dict(layer=L, tokens=len(fid), pos_mean_only=float(z[f"pos_se_{L}"].mean() / var))
        for d in ("old", "new"):
            r[f"nmse_{d}"] = float(z[f"{d}_se_{L}"].mean() / var)
            for ri, rn in enumerate(REG):
                mm = reg == ri
                r[f"nmse_{d}_{rn}"] = float(z[f"{d}_se_{L}"][mm].mean() / var)
        rec.append(r)
        tcs = {d: Transcoder.load(Path(root_) / f"pg{L:02d}") for d, root_ in (("old", args.tc_old), ("new", args.tc_new))}
        dense_feats = {}
        for d in ("old", "new"):
            idx, val = z[f"{d}_idx_{L}"].astype(np.int64) & 0xFFFF, z[f"{d}_val_{L}"].astype(np.float32)
            dn = tcs[d].W_dec.detach().norm(dim=1).numpy()
            nF = len(dn)
            on = val > 0
            mass = np.bincount(idx[on], weights=(val * dn[idx])[on], minlength=nF)
            dens = np.zeros((3, nF))
            for ri in range(3):
                mm = (reg == ri)[:, None] & on
                dens[ri] = np.bincount(idx[mm], minlength=nF) / max((reg == ri).sum(), 1)
            dmax = dens.max(0)
            for thr in (0.1, 0.3):
                dd = dmax > thr
                dens_rows.append(dict(layer=L, dict=d, thr=thr, n_dense=int(dd.sum()),
                                      mass_share_dense=float(mass[dd].sum() / mass.sum()),
                                      **{f"n_dense_{rn}": int((dens[ri] > thr).sum()) for ri, rn in enumerate(REG)}))
            dense_feats[d] = (dens, mass)
        # per graph feature (old dictionary) at this layer: which centred features carry its variation?
        oi, ov = z[f"old_idx_{L}"].astype(np.int64) & 0xFFFF, z[f"old_val_{L}"].astype(np.float32)
        ni, nv = z[f"new_idx_{L}"].astype(np.int64) & 0xFFFF, z[f"new_val_{L}"].astype(np.float32)
        T = len(fid)
        nF_new = tcs["new"].cfg.n_feat
        keep_nz = nv.ravel() > 0
        new_sp = torch.sparse_coo_tensor(
            torch.from_numpy(np.stack([np.repeat(np.arange(T), ni.shape[1]), ni.ravel()])[:, keep_nz]),
            torch.from_numpy(nv.ravel()[keep_nz].astype(np.float64)), (T, nF_new)).coalesce()
        Wn = tcs["new"].W_dec.detach()
        for _, srow in sel[(sel.stream == "pre") & (sel.layer == L)].iterrows():
            f = int(srow.feature)
            c = cards[("pre", L, f)]
            a = np.zeros(T, np.float32)
            hit = oi == f
            a[np.nonzero(hit)[0]] = ov[hit]
            ri = list(REG).index(c["main_region"])
            mm = reg == ri
            tok = np.nonzero(mm)[0]
            A = a[tok].astype(np.float64)
            Zs = new_sp.index_select(0, torch.from_numpy(tok)).coalesce()  # sparse (Tm, nF)
            nt = len(tok)
            s1 = torch.sparse.sum(Zs, 0).to_dense().numpy()
            s2 = torch.sparse.sum(Zs * Zs, 0).to_dense().numpy()
            za = torch.sparse.mm(Zs.t(), torch.from_numpy(A)[:, None]).squeeze(1).numpy()
            cov = za - s1 * A.sum() / nt
            var_z = s2 - s1**2 / nt
            corr = cov / (np.sqrt(np.maximum(var_z, 0) * ((A - A.mean()) ** 2).sum()) + 1e-12)
            top = np.argsort(-np.abs(corr))[:10]
            Z = Zs.index_select(1, torch.from_numpy(top)).to_dense().numpy()  # (Tm, 10)
            # cross-fitted R²: per-position mean, then + top-10 centred features (linear), by frame halves
            pp = pos[tok]
            ss_tot = ss_pos = ss_top = 0.0
            for fo in (0, 1):
                tr, te = fold[fid[tok]] != fo, fold[fid[tok]] == fo
                pm = np.bincount(pp[tr], weights=A[tr], minlength=1024) / np.maximum(np.bincount(pp[tr], minlength=1024), 1)
                res = A - pm[pp]
                X = np.concatenate([np.ones((len(A), 1)), Z], 1)
                beta = np.linalg.lstsq(X[tr], res[tr], rcond=None)[0]
                ss_tot += ((A[te] - A[tr].mean()) ** 2).sum()
                ss_pos += (res[te] ** 2).sum()
                ss_top += ((res - X @ beta)[te] ** 2).sum()
            wd_old = tcs["old"].W_dec.detach()[f]
            cosd = torch.nn.functional.cosine_similarity(Wn[top], wd_old[None]).numpy()
            dn_, ms_ = dense_feats["new"]
            match_rows.append(dict(layer=L, feature=f, name=c["name"], kind=c["kind"], region=c["main_region"],
                                   sum_ate=c["sum_ate"], label=c["label"], r2_pos=1 - ss_pos / ss_tot,
                                   r2_pos_top10=1 - ss_top / ss_tot, best_corr=float(corr[top[0]]),
                                   top_new=top.tolist(), top_corr=corr[top].round(3).tolist(),
                                   top_dec_cos=cosd.round(3).tolist(),
                                   top_density=dn_[ri, top].round(3).tolist()))
        # decomposition of the top centred features by mass (and the old ones, for comparison)
        for d in ("old", "new"):
            idx_, val_ = (oi, ov) if d == "old" else (ni, nv)
            dens, mass = dense_feats[d]
            for f in np.argsort(-mass)[:30]:
                ri = int(dens[:, f].argmax())
                a0, b0 = list(REG.values())[ri]
                hit = idx_ == f
                rows_ = np.nonzero(hit)[0]
                M = np.zeros((nf, b0 - a0))
                keep = (pos[rows_] >= a0) & (pos[rows_] < b0)
                M[fid[rows_][keep], pos[rows_][keep] - a0] = val_[hit][keep]
                valid = np.zeros((nf, b0 - a0), bool)
                inreg = (pos >= a0) & (pos < b0)
                valid[fid[inreg], pos[inreg] - a0] = True
                dd = vlm_decomp(M, valid, task, fold, prog, grip, None)
                dec_rows.append(dict(layer=L, dict=d, feature=int(f), region=list(REG)[ri], density=float(dens[ri, f]),
                                     mass_share=float(mass[f] / mass.sum()), **dd))
        log(f"layer {L} analysed")
    pd.DataFrame(rec).to_csv(out / "recon.csv", index=False)
    pd.DataFrame(dens_rows).to_csv(out / "density.csv", index=False)
    pd.DataFrame(match_rows).to_csv(out / "graph_feature_match.csv", index=False)
    pd.DataFrame(dec_rows).to_csv(out / "top_feature_decomp.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(rec).round(3).to_string(index=False))
    print(pd.DataFrame(dens_rows).round(3).to_string(index=False))
    mr = pd.DataFrame(match_rows).sort_values("sum_ate", ascending=False)
    print(mr[["name", "kind", "region", "sum_ate", "r2_pos", "r2_pos_top10", "best_corr", "top_corr", "top_density"]]
          .round(3).to_string(index=False))
    dr = pd.DataFrame(dec_rows)
    print(dr.groupby(["layer", "dict"])[["density", "pos", "task", "frame", "sit", "content"]].mean().round(3))


def montages(args: Any, out: Path, frames: pd.DataFrame, layers: list[int], log: Any, n_top: int = 6) -> None:
    """For each dense graph feature, the 3 centred features most positively correlated with it: top frames (one
    per episode) with the activation map (image regions) or the top tokens and contexts (text)."""
    from PIL import Image, ImageDraw

    z = np.load(out / "codes.npz")
    mr = pd.read_csv(out / "graph_feature_match.csv")
    sw = np.load(Path(args.sweep) / "sweep.npz")
    rows = frames.sweep_row.to_numpy()
    imgs = {"cam1": sw["img1"][rows], "cam2": sw["img2"][rows]}
    tok, tokm = sw["tok"][rows], sw["tokm"][rows].astype(bool)
    vocab = {int(k): v for k, v in json.loads((Path(args.sweep) / "vocab.json").read_text()).items()}
    mdir = out / "montages"
    mdir.mkdir(exist_ok=True)
    nf = len(frames)
    text_info = {}

    def tile(img: np.ndarray, amap: np.ndarray, size: int = 168) -> Image.Image:
        base = Image.fromarray(img).convert("RGBA")
        lo = amap.min()
        a = np.clip((amap.reshape(16, 16) - lo) / max(amap.max() - lo, 1e-6), 0, 1) ** 1.5
        ov = np.zeros((16, 16, 4), np.uint8)
        ov[..., 0] = 255
        ov[..., 3] = (a * 170).astype(np.uint8)
        base = Image.alpha_composite(base, Image.fromarray(ov, "RGBA").resize((224, 224), Image.NEAREST))
        r, c = divmod(int(amap.argmax()), 16)
        ImageDraw.Draw(base).rectangle([c * 14, r * 14, c * 14 + 13, r * 14 + 13], outline=(255, 255, 0, 255), width=2)
        return base.convert("RGB").resize((size, size), Image.BILINEAR)

    for _, r in mr[(mr.kind == "dense") & (mr.sum_ate >= 0.06)].iterrows():
        L = int(r.layer)
        meta = z[f"meta_{L}"]
        fid, pos = meta[:, 0], meta[:, 1]
        idx, val = z[f"new_idx_{L}"].astype(np.int64) & 0xFFFF, z[f"new_val_{L}"].astype(np.float32)
        a0, b0 = REG[r.region]
        tops_new = [g for g, c in zip(json.loads(r.top_new), json.loads(r.top_corr), strict=True) if c > 0][:3]
        for g in tops_new:
            hit = idx == g
            rr = np.nonzero(hit)[0]
            M = np.zeros((nf, 1024), np.float32)
            M[fid[rr], pos[rr]] = val[hit]
            reg = M[:, a0:b0]
            score = reg.max(1)
            seen, tops = set(), []
            for i in np.argsort(-score):
                if score[i] <= 0 or len(tops) == n_top:
                    break
                e = int(frames.episode_index[i])
                if e not in seen:
                    seen.add(e)
                    tops.append(int(i))
            tag = f"{r['name'].replace(' ', '_')}__new{L}_f{g}"
            if r.region in ("cam1", "cam2") and tops:
                W = Image.new("RGB", (172 * len(tops) - 4, 168), (255, 255, 255))
                for t_i, i in enumerate(tops):
                    W.paste(tile(imgs[r.region][i], reg[i]), (t_i * 172, 0))
                W.save(mdir / f"{tag}.jpg", quality=80)
            elif r.region == "text":
                tm = reg[:, : tok.shape[1]]
                acc: dict[str, list] = {}
                for n in range(nf):
                    for j in np.nonzero(tokm[n])[0]:
                        acc.setdefault(vocab.get(int(tok[n, j]), "?"), []).append(float(tm[n, j]))
                by_tok = sorted(((k, float(np.mean(v)), float(np.mean(np.array(v) > 0)), len(v)) for k, v in acc.items()
                                 if len(v) >= 5), key=lambda x: -x[1])[:10]
                ctx = []
                for i in tops[:3]:
                    j = int(tm[i].argmax())
                    ctx.append("".join(vocab.get(int(t), "?") for t in tok[i, max(0, j - 8) : j + 1]) + " ⟨" +
                               "".join(vocab.get(int(t), "?") for t in tok[i, j + 1 : j + 4]) + "⟩")
                text_info[tag] = dict(top_tokens=by_tok, contexts=ctx,
                                      tasks=[frames.task[i] for i in tops[:3]])
    (out / "text_features.json").write_text(json.dumps(text_info, indent=1, ensure_ascii=False))
    log(f"montages: {len(list(mdir.glob('*.jpg')))} images, {len(text_info)} text features")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--layers", default="13,15")
    ap.add_argument("--tc-old", default=f"{CT}/phase1/full")
    ap.add_argument("--tc-new", default=f"{CT}/phase9/tc_center")
    ap.add_argument("--sweep", default=f"{CT}/phase4/run1")
    ap.add_argument("--eps-per-suite", type=int, default=15)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    fr = pd.read_csv(Path(args.sweep) / "frames.csv").reset_index().rename(columns={"index": "sweep_row"})
    eps = fr.groupby("suite").episode_index.apply(lambda s: list(dict.fromkeys(s))[: args.eps_per_suite])
    frames = fr[fr.episode_index.isin(sum(eps.tolist(), []))].reset_index(drop=True)
    frames.to_csv(out / "frames.csv", index=False)
    layers = [int(x) for x in args.layers.split(",")]
    t0 = time.time()
    if not args.analyze_only:
        collect(args, out, frames, layers, log)
    analyze(args, out, frames, layers, log)
    montages(args, out, frames, layers, log)
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), frames=len(frames), wall_s=time.time() - t0), indent=1))


if __name__ == "__main__":
    main()
