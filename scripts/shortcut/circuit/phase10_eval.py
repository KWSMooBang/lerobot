"""Circuit tracing T070: compare VLM transcoder variants at one layer (pilot for next-step #5).

Variants (`--variants name=dir,…`): e.g. base32 (phase 1), c32 (T059 position-centred), cs32 (+ skip), cs64
(+ skip, 2× dictionary). On held-out frames (the transcoder eval episodes, `--frames-per-ep` evenly spaced
frames each) the deployed policy runs once unchanged and once per variant with that layer's MLP output replaced
by the transcoder output (no error term; same noise seed), and the action chunks are compared:
rel = ‖a_swap − a‖ / ‖a‖ and cosine over the 50 × 7 normalised actions. For skip variants also "features only"
(skip contribution removed). In the same pass: nMSE per region, feature density (dense = on for > 30% of a
region's tokens), activation-mass share of dense features, and the skip output's share.

Usage: python phase10_eval.py --out <dir> --gpu 4 --layer 13 --variants base32=<dir>,c32=<dir>,…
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

REG = {"cam1": (0, 256), "cam2": (256, 512), "text": (768, 968)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--layer", type=int, default=13)
    ap.add_argument("--variants", required=True, help="name=transcoder dir (containing config.json), comma-separated")
    ap.add_argument("--frames-per-ep", type=int, default=20)
    ap.add_argument("--n-eval-eps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    ap.add_argument("--refs", action="store_true",
                    help="yardsticks instead of the variant swaps: MLP output replaced by its per-position mean "
                         "(from the first position-centred variant), and the unchanged policy with other noise")
    ap.add_argument("--tag", default="variants")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from common import load_policy
    from tc_smoke import pick_episodes
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t_start = time.time()
    variants = dict(v.split("=") for v in args.variants.split(","))
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 4: explicit instruction for this task
        table = episode_table(Path(args.out_root))
        _tr, ev_eps = pick_episodes(table, 120, args.n_eval_eps, args.seed)  # the transcoders' held-out episodes
        m = resolve_model(args.model, Path(args.out_root))
        policy, pre, *_ = load_policy("pi05", m["ckpt"], "libero_spatial", 10, "cuda", m["adapter"])
        model = policy.model
        repo, root, rev = dataset_source(Path(args.out_root))
        ds = LeRobotDataset(repo, root=root, revision=rev)
        cols = ds.hf_dataset.select_columns(["episode_index", "frame_index"]).to_pandas()
        picks = []
        for e in ev_eps:
            ii = cols.index[cols.episode_index == e].to_numpy()
            picks += ii[np.linspace(0, len(ii) - 1, min(args.frames_per_ep, len(ii))).round().astype(int)].tolist()
        meta = cols.loc[picks].reset_index().rename(columns={"index": "ds_index"})
        meta = meta.merge(table[["episode_index", "suite"]], on="episode_index", how="left")
        tcs = {k: Transcoder.load(Path(v), "cuda").eval() for k, v in variants.items()}
        mlp = model.paligemma_with_expert.paligemma.model.language_model.layers[args.layer].mlp
        st: dict[str, Any] = {"mode": None}
        orig_embed = model.embed_prefix

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            o = orig_embed(*a, **kw)
            st["pad"] = o[1]
            return o

        nF = {k: tc.cfg.n_feat for k, tc in tcs.items()}
        acc = {k: dict(se=np.zeros(3), n=np.zeros(3), y2=np.zeros(3), skip2=np.zeros(3),
                       on=np.zeros((3, nF[k])), mass=np.zeros(nF[k])) for k in tcs}
        ystat = dict(s=None, s2=0.0, n=0)

        def tc_chunks(tc: Any, x: Any, p: Any, bs: int = 4096) -> Any:
            """(vals, idx, feature output, skip output) in token slices (limits the dense (N, n_feat) buffers)."""
            V, I, Yf, Ys = [], [], [], []
            for i in range(0, x.shape[0], bs):
                pk = None if p is None else p[i : i + bs]
                vals, idx, _ = tc.encode(x[i : i + bs], None, pk)
                V.append(vals)
                I.append(idx)
                Yf.append(tc.decode(vals, idx, pos=pk))
                so = tc.skip_out(x[i : i + bs], pk)
                Ys.append(so if tc.cfg.skip else torch.zeros_like(Yf[-1]))
            return torch.cat(V), torch.cat(I), torch.cat(Yf), torch.cat(Ys)

        def hook(_m: Any, inp: tuple, outp: Any) -> Any:
            mode = st["mode"]
            if mode is None:
                return None
            x = inp[0]
            b, n, d = x.shape
            pad = st["pad"]
            pos = torch.arange(n, device=x.device)[None].expand(b, n).reshape(-1)
            xf, yf = x.reshape(-1, d).float(), outp.reshape(-1, outp.shape[-1]).float()
            if mode == "measure":  # stats of every variant on the original activations (no replacement)
                valid = pad.reshape(-1)
                reg = torch.full_like(pos, -1)
                for i, (a0, b0) in enumerate(REG.values()):
                    reg[(pos >= a0) & (pos < b0)] = i
                xv, yv, pv, rv = xf[valid], yf[valid], pos[valid], reg[valid]
                ys = yv.sum(0).double().cpu()
                ystat["s"] = ys if ystat["s"] is None else ystat["s"] + ys
                ystat["s2"] += float(yv.double().pow(2).sum())
                ystat["n"] += yv.shape[0]
                with torch.no_grad():
                    for k, tc in tcs.items():
                        pk = pv if tc.cfg.n_pos else None
                        vals, idx, yfeat, so = tc_chunks(tc, xv, pk)
                        yh = yfeat + so
                        se = (yv - yh).pow(2).sum(-1)
                        dn = tc.W_dec.norm(dim=1)
                        a = acc[k]
                        for i in range(3):
                            mm = rv == i
                            a["se"][i] += float(se[mm].sum())
                            a["n"][i] += int(mm.sum())
                            if tc.cfg.skip:
                                a["skip2"][i] += float(so[mm].pow(2).sum())
                            on = (vals[mm] > 0)
                            a["on"][i] += torch.bincount(idx[mm][on], minlength=nF[k]).cpu().numpy()
                        on = vals > 0
                        a["mass"] += torch.bincount(idx[on], weights=(vals * dn[idx])[on].float(),
                                                    minlength=nF[k]).double().cpu().numpy()
                return None
            name, part = mode
            if name == "ref":
                tc = next(t for t in tcs.values() if t.cfg.n_pos)
                return tc.pos_offset(pos).reshape(b, n, -1).to(outp.dtype)
            tc = tcs[name]
            with torch.no_grad():
                pk = pos if tc.cfg.n_pos else None
                _v, _i, yh, so = tc_chunks(tc, xf, pk)
                if part == "full":
                    yh = yh + so
            return yh.reshape(b, n, -1).to(outp.dtype)

        model.embed_prefix = embed_wrapped
        h = mlp.register_forward_hook(hook)
        runs = [(k, "full") for k in tcs] + [(k, "feat") for k, tc in tcs.items() if tc.cfg.skip]
        if args.refs:
            runs = [("ref", "posmean"), ("ref", "seed")]
        A: dict[Any, list] = {"orig": []}
        for r in runs:
            A[r] = []
        try:
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                ob = pre(batch)
                with torch.inference_mode():
                    st["mode"] = "measure"
                    torch.manual_seed(args.seed * 1000 + bi)
                    A["orig"].append(policy.predict_action_chunk(ob).float().cpu().numpy()[:, :, :7])
                    for r in runs:
                        st["mode"] = None if r == ("ref", "seed") else r
                        torch.manual_seed(args.seed * 1000 + bi + (777 if r == ("ref", "seed") else 0))
                        A[r].append(policy.predict_action_chunk(ob).float().cpu().numpy()[:, :, :7])
                st["mode"] = None
                if bi % 5 == 0:
                    log(f"batch {bi}: {(bi + 1) * args.batch} / {len(picks)} frames")
        finally:
            h.remove()
            model.embed_prefix = orig_embed
    a0 = np.concatenate(A["orig"])
    mu = ystat["s"].numpy() / ystat["n"]
    var = ystat["s2"] / ystat["n"] - float(mu @ mu)
    rows = []
    for r in runs:
        a = np.concatenate(A[r])
        d = (a - a0).reshape(len(a), -1)
        ref = a0.reshape(len(a0), -1)
        rel = np.linalg.norm(d, axis=1) / np.linalg.norm(ref, axis=1)
        cos = (a.reshape(len(a), -1) * ref).sum(1) / (np.linalg.norm(a.reshape(len(a), -1), axis=1) *
                                                       np.linalg.norm(ref, axis=1))
        k = r[0]
        acc_k = acc.get(k)
        row = dict(variant=k, swap=r[1], n_feat=nF.get(k, 0), rel_err_mean=float(rel.mean()), rel_err_median=float(np.median(rel)),
                   cos_median=float(np.median(cos)), cos_p10=float(np.quantile(cos, 0.1)),
                   **{f"rel_err_{s}": float(rel[meta.suite.to_numpy() == s].mean()) for s in sorted(meta.suite.unique())})
        if r[1] == "full":
            row["nmse"] = float(acc_k["se"].sum() / acc_k["n"].sum() / var)
            for i, rn in enumerate(REG):
                row[f"nmse_{rn}"] = float(acc_k["se"][i] / acc_k["n"][i] / var)
            dens = acc_k["on"] / acc_k["n"][:, None]
            dmax = dens.max(0)
            row["n_dense30"] = int((dmax > 0.3).sum())
            row["mass_share_dense30"] = float(acc_k["mass"][dmax > 0.3].sum() / acc_k["mass"].sum())
            row["n_dense10"] = int((dmax > 0.1).sum())
            row["n_alive"] = int((acc_k["on"].sum(0) > 0).sum())
            row["skip_norm2_over_var"] = float(acc_k["skip2"].sum() / acc_k["n"].sum() / var)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.round(4).to_string(index=False))
    (out / f"run_{args.tag}.json").write_text(json.dumps(dict(args=vars(args), frames=len(picks), eval_episodes=ev_eps,
                                                  wall_s=time.time() - t_start), indent=1))


if __name__ == "__main__":
    main()
