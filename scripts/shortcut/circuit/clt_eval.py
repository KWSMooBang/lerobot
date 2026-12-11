"""T083: open-loop replacement of a window of VLM MLPs by a cross-layer transcoder (CLT) vs per-layer transcoders (PLT).

On held-out frames (the transcoders' eval episodes, `--frames-per-ep` evenly spaced frames each) the deployed
policy runs once unchanged and once per replacement, with the same noise seed, and the action chunks are compared
(rel = ‖a − a0‖/‖a0‖, cosine over the 50 × 7 normalised actions, as phase10_eval.py). Replacements (no error term):
- plt:  each listed layer's MLP output := its own transcoder (phase 1) applied to that layer's current input;
- clt:  the CLT encodes every window layer's current input (replaced or not); a listed layer's output := the sum
        of the decoders from all window layers up to it;
- clt_own: as clt with only the own-layer decoders (the cross-layer terms dropped; diagnostic);
- seed: nothing replaced, other noise (yardstick).
Each is run for the whole window and for every single layer. Also measured: per replaced layer the nMSE against
the real MLP's output on the same (already perturbed) input (`nmse_free`); in the unchanged run, the nMSE of PLT
and CLT on the real inputs (teacher-forced, per region); and the hidden-state deviation after the window's last
layer and after the last VLM layer (relative L2 per token, mean over valid tokens).

Usage: python clt_eval.py --out <dir> --gpu 0 --clt <dir> --plt-root <phase1/full>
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
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--clt", required=True, help="CLT dir (clt.pt, config.json)")
    ap.add_argument("--plt-root", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full")
    ap.add_argument("--frames-per-ep", type=int, default=20)
    ap.add_argument("--n-eval-eps", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="pi05lib")
    ap.add_argument("--out-root", default=os.environ.get("SC_OUT_ROOT", "/outputs/VLA-shortcut-exps"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import torch
    from clt import CLT
    from collect import dataset_source, episode_table, gpu_lock, resolve_model
    from common import load_policy
    from tc_smoke import pick_episodes
    from torch.nn.functional import embedding_bag
    from torch.utils.data import DataLoader, Subset
    from transcoder import Transcoder

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t_start = time.time()
    with ExitStack() as stack:
        gpu_lock(stack, [args.gpu], allow_any=True)  # GPU 0: explicit instruction for this task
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
        clt = CLT.load(Path(args.clt), "cuda").eval()
        W = clt.cfg.layers
        nW = len(W)
        plt_ = {L: Transcoder.load(Path(args.plt_root) / f"pg{L:02d}", "cuda").eval() for L in W}
        lm = model.paligemma_with_expert.paligemma.model.language_model
        last = len(lm.layers) - 1
        st: dict[str, Any] = {"mode": None, "rep": ()}
        orig_embed = model.embed_prefix

        def embed_wrapped(*a: Any, **kw: Any) -> Any:
            o = orig_embed(*a, **kw)
            st["pad"] = o[1]
            st["codes"] = [None] * nW
            return o

        def regions(n_tok: int, b: int, dev: Any) -> Any:
            pos = torch.arange(n_tok, device=dev)[None].expand(b, n_tok).reshape(-1)
            reg = torch.full_like(pos, -1)
            for i, (a0, b0) in enumerate(REG.values()):
                reg[(pos >= a0) & (pos < b0)] = i
            return reg

        # accumulators: teacher-forced (unchanged run), free-running per (run, layer), hidden deviation per run
        tf = {(kind, L): dict(se=np.zeros(3), n=np.zeros(3)) for kind in ("plt", "clt", "clt_own") for L in W}
        ystat = {L: dict(s=None, s2=0.0, n=0) for L in W}
        free: dict[tuple, dict] = {}
        hdev: dict[tuple, dict] = {}
        href: dict[int, Any] = {}

        def clt_codes(wi: int, x: Any, bs: int = 4096) -> tuple:
            V, I = [], []
            for s in range(0, x.shape[0], bs):
                v, i, _ = clt.encode(wi, x[s : s + bs])
                V.append(v)
                I.append(i)
            return torch.cat(V), torch.cat(I)

        def clt_out(wj: int, own: bool) -> Any:
            codes = st["codes"]
            if own:
                v, i = codes[wj]
                return embedding_bag(i, clt.W_dec[wj][0], per_sample_weights=v, mode="sum") + clt.b_dec[wj]
            return clt.decode(wj, codes)

        def plt_out(L: int, x: Any, bs: int = 4096) -> Any:
            tc = plt_[L]
            outs = []
            for s in range(0, x.shape[0], bs):
                v, i, _ = tc.encode(x[s : s + bs])
                outs.append(tc.decode(v, i))
            return torch.cat(outs)

        def mlp_hook(L: int) -> Any:
            wi = W.index(L)

            def hook(_m: Any, inp: tuple, outp: Any) -> Any:
                mode = st["mode"]
                x = inp[0]
                b, n_tok, d = x.shape
                xf, yf = x.reshape(-1, d).float(), outp.reshape(-1, outp.shape[-1]).float()
                valid = st["pad"].reshape(-1)
                reg = regions(n_tok, b, x.device)
                with torch.no_grad():
                    st["codes"][wi] = clt_codes(wi, xf)  # every window layer, replaced or not
                    if mode == "orig":
                        yv = yf[valid]
                        ys = yv.sum(0).double().cpu()
                        y_ = ystat[L]
                        y_["s"] = ys if y_["s"] is None else y_["s"] + ys
                        y_["s2"] += float(yv.double().pow(2).sum())
                        y_["n"] += yv.shape[0]
                        for kind, yh in (("plt", plt_out(L, xf)), ("clt", clt_out(wi, False)),
                                         ("clt_own", clt_out(wi, True))):
                            se = (yf - yh).pow(2).sum(-1)
                            for i in range(3):
                                mm = valid & (reg == i)
                                tf[(kind, L)]["se"][i] += float(se[mm].sum())
                                tf[(kind, L)]["n"][i] += int(mm.sum())
                        return None
                    if mode is None or L not in st["rep"]:
                        return None
                    kind = mode[0]
                    yh = plt_out(L, xf) if kind == "plt" else clt_out(wi, kind == "clt_own")
                    se = (yf - yh).pow(2).sum(-1)
                    a = free.setdefault((mode, L), dict(se=np.zeros(3), n=np.zeros(3)))
                    for i in range(3):
                        mm = valid & (reg == i)
                        a["se"][i] += float(se[mm].sum())
                        a["n"][i] += int(mm.sum())
                    return yh.reshape(b, n_tok, -1).to(outp.dtype)

            return hook

        def layer_hook(L: int) -> Any:
            def hook(_m: Any, _inp: tuple, outp: Any) -> None:
                h = (outp[0] if isinstance(outp, tuple) else outp).float()
                valid = st["pad"]
                if st["mode"] == "orig":
                    href[L] = h
                    return
                if st["mode"] is None:
                    return
                h0 = href[L]
                rel = ((h - h0).norm(dim=-1) / h0.norm(dim=-1))[valid]
                a = hdev.setdefault((st["mode"], L), dict(s=0.0, n=0))
                a["s"] += float(rel.sum())
                a["n"] += int(rel.numel())

            return hook

        model.embed_prefix = embed_wrapped
        hs = [lm.layers[L].mlp.register_forward_hook(mlp_hook(L)) for L in W]
        hs += [lm.layers[L].register_forward_hook(layer_hook(L)) for L in (W[-1], last)]
        runs: list[tuple] = [("seed", ())]
        for kind in ("plt", "clt", "clt_own"):
            runs.append((kind, tuple(W)))
            runs += [(kind, (L,)) for L in W]
        A: dict[Any, list] = {"orig": []}
        for r in runs:
            A[r] = []
        try:
            for bi, batch in enumerate(DataLoader(Subset(ds, picks), batch_size=args.batch, num_workers=8)):
                ob = pre(batch)
                with torch.inference_mode():
                    st["mode"], st["rep"] = "orig", ()
                    torch.manual_seed(args.seed * 1000 + bi)
                    A["orig"].append(policy.predict_action_chunk(ob).float().cpu().numpy()[:, :, :7])
                    for r in runs:
                        st["mode"], st["rep"] = r, r[1]
                        torch.manual_seed(args.seed * 1000 + bi + (777 if r[0] == "seed" else 0))
                        A[r].append(policy.predict_action_chunk(ob).float().cpu().numpy()[:, :, :7])
                st["mode"] = None
                href.clear()
                if bi % 5 == 0:
                    log(f"batch {bi}: {(bi + 1) * args.batch} / {len(picks)} frames")
        finally:
            for h in hs:
                h.remove()
            model.embed_prefix = orig_embed
    var = {}
    for L in W:
        mu = ystat[L]["s"].numpy() / ystat[L]["n"]
        var[L] = ystat[L]["s2"] / ystat[L]["n"] - float(mu @ mu)
    a0 = np.concatenate(A["orig"])
    ref = a0.reshape(len(a0), -1)
    rows = []
    for r in runs:
        a = np.concatenate(A[r]).reshape(len(a0), -1)
        rel = np.linalg.norm(a - ref, axis=1) / np.linalg.norm(ref, axis=1)
        cos = (a * ref).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref, axis=1))
        row: dict[str, Any] = dict(kind=r[0], layers="-".join(map(str, r[1])) or "none",
                                   rel_err_mean=float(rel.mean()), rel_err_median=float(np.median(rel)),
                                   cos_median=float(np.median(cos)), cos_p10=float(np.quantile(cos, 0.1)),
                                   **{f"rel_err_{s}": float(rel[meta.suite.to_numpy() == s].mean())
                                      for s in sorted(meta.suite.unique())})
        for L in r[1]:
            f = free[(r, L)]
            row[f"nmse_free_pg{L:02d}"] = float(f["se"].sum() / f["n"].sum() / var[L])
        for L in (W[-1], last):
            if (r, L) in hdev:
                row[f"hdev_pg{L:02d}"] = hdev[(r, L)]["s"] / hdev[(r, L)]["n"]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "replace.csv", index=False)
    tf_rows = []
    for (kind, L), t in tf.items():
        tf_rows.append(dict(kind=kind, layer=L, nmse=float(t["se"].sum() / t["n"].sum() / var[L]),
                            **{f"nmse_{rn}": float(t["se"][i] / t["n"][i] / var[L]) for i, rn in enumerate(REG)}))
    tdf = pd.DataFrame(tf_rows)
    tdf.to_csv(out / "teacher_forced.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(tdf.round(4).to_string(index=False))
    print(df.round(4).to_string(index=False))
    (out / "run.json").write_text(json.dumps(dict(args=vars(args), frames=len(picks), eval_episodes=ev_eps,
                                                  window=W, wall_s=time.time() - t_start), indent=1))


if __name__ == "__main__":
    main()
