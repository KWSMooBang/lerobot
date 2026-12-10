"""Circuit tracing phase 17 (T077): why are last-denoising-step (k=9) graphs weaker, and does a fix help?

T053: at k=9 the action-expert (AE) part of the graph explains less (paths through selected features 0.59 vs 1.03 at
k=0; feature outputs going to error nodes 0.34 vs 0.22) and AE→AE edges match removal less (Spearman 0.87 vs 0.997).
The AE transcoders' reconstruction error is NOT larger at the last step (T049: nMSE 0.078 at t=0.1 vs 0.096 at t=1),
so two other candidates are separated here:
  (1) Jacobian: error nodes receive (J_mlpᵀ g − J_tcᵀ g)·δx̃ — the MLP *response* the transcoder misses
      (graph_a `site_jac`: ‖c_mlp − c_tc‖ / ‖c_mlp‖ per site, c = VJP of g = ∂J/∂y on x̃).
  (2) Size nonlinearity: edges are first order; removal of a whole feature is a finite change. graph_a
      `--check-scales` removes α·a and compares (actual / α) with the edge — if small α restores agreement, the
      gap is the size of the change (attention / RMSNorm curvature), not a wrong edge.

  summarize --runs <graph run dirs> --out <dir>   tables by step k (graph quality, edge checks by scale and by
                                                  mechanism, per-site VJP fidelity)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def agree(g: pd.DataFrame, p: str = "pred", a: str = "actual") -> pd.Series:
    return pd.Series(dict(n=len(g), spearman=spearman(g[p].abs().to_numpy(), g[a].abs().to_numpy()),
                          pearson=float(np.corrcoef(g[p], g[a])[0, 1]) if len(g) > 2 else np.nan,
                          sign=float((np.sign(g[p]) == np.sign(g[a])).mean()),
                          slope=float((g[p] * g[a]).sum() / max((g[p] ** 2).sum(), 1e-30))))


def summarize(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S, E, D, J = [], [], [], []
    for r in args.runs.split(","):
        r = Path(r)
        S.append(pd.read_csv(r / "summary.csv"))
        E.append(pd.read_csv(r / "edge_checks.csv"))
        D.append(pd.read_csv(r / "output_checks.csv"))
        for f in sorted((r / "graphs").glob("*.json")):
            g = json.loads(f.read_text())
            inf = g["info"]
            for s in g.get("site_jac", []):
                J.append(dict(obs=inf["obs"], k=inf["k"], target=inf["target"], **s))
    S, E, D, J = (pd.concat(x, ignore_index=True) if isinstance(x, list) and x and isinstance(x[0], pd.DataFrame)
                  else pd.DataFrame(x) for x in (S, E, D, J))
    S = S.drop_duplicates(["obs", "k", "target"])
    fm = S.feat_edge_mass.apply(json.loads).apply(pd.Series)
    S = pd.concat([S, fm.add_prefix("mass_")], axis=1)
    cols = ["explained_ae", "explained_vlm", "sel_te_share_ae", "sel_te_share_vlm", "mass_out", "mass_feat",
            "mass_err", "mass_rest"]
    S["err_share_ae"] = S.err_te_ae / (S.err_te_ae + S.group_te_ae)
    S["err_share_vlm"] = S.err_te_vlm / (S.err_te_vlm + S.group_te_vlm)
    by_k = S.groupby("k")[cols + ["err_share_ae", "err_share_vlm"]].median().round(3)
    by_k.to_csv(out / "by_k.csv")
    print("graph quality by step k (median over graphs)\n" + by_k.to_string())

    ek = E.groupby(["k", "scale", "src_stream", "dst_stream"]).apply(agree, include_groups=False).round(3)
    ek.to_csv(out / "edge_by_k_scale.csv")
    print("\nedges vs removal (actual / α) by step and removal size\n" + ek.to_string())
    dk = D.groupby(["k", "scale", "stream"]).apply(agree, include_groups=False).round(3)
    dk.to_csv(out / "out_by_k_scale.csv")
    print("\ndirect-to-output vs removal\n" + dk.to_string())

    # curvature: how far is the full removal from the small one, per edge
    if E.scale.nunique() > 1:
        lo = E.scale.min()
        key = ["obs", "k", "target", "src_stream", "dst_stream", "src_layer", "dst_layer", "pred"]
        w = E.pivot_table(index=key, columns="scale", values="actual").reset_index()
        w["curv"] = (w[1.0] - w[lo]).abs() / (w[lo].abs() + 1e-12)
        w["err_small"] = (w[lo] - w.pred).abs() / (w.pred.abs() + 1e-12)
        w["err_full"] = (w[1.0] - w.pred).abs() / (w.pred.abs() + 1e-12)
        cv = w.groupby(["k", "src_stream", "dst_stream"])[["curv", "err_small", "err_full"]].median().round(3)
        cv.to_csv(out / "edge_curvature.csv")
        print(f"\nper-edge relative gaps (median): curvature |a(1) − a({lo})| / |a({lo})|, error vs edge at α = {lo}"
              " and 1\n" + cv.to_string())
        ae = w[(w.src_stream == "suf") & (w.dst_stream == "suf")]
        ae.to_csv(out / "edges_ae_wide.csv", index=False)

    # which mechanism carries the misfit (runs with --mech): fit actual with the parts
    parts = [c for c in E.columns if c.startswith("pred_")]
    if parts:
        rows = []
        for (k, src, dst), g in E[(E.scale == 1.0)].dropna(subset=parts).groupby(["k", "src_stream", "dst_stream"]):
            a = -g[parts].to_numpy() * -1  # pred_* are already sign-matched to pred (= − edge)
            sh = np.abs(a).sum(0) / np.abs(a).sum()
            r = dict(k=k, src=src, dst=dst, n=len(g), **{f"share_{p[5:]}": float(v) for p, v in zip(parts, sh)})
            res = g.actual - g.pred
            for p in parts:  # does the misfit follow one part? corr(actual − pred, part)
                r[f"corr_res_{p[5:]}"] = float(np.corrcoef(res, g[p])[0, 1]) if res.std() > 0 else np.nan
            rows.append(r)
        mp = pd.DataFrame(rows).round(3)
        mp.to_csv(out / "edge_mech.csv", index=False)
        print("\nedges at α = 1 by mechanism share, and correlation of the misfit (actual − edge) with each part\n"
              + mp.to_string())

    if len(J):
        J["rel"] = J.s_err / J.s_mlp if "s_err" in J else J.n_err / J.n_mlp  # input-sd scaled when available
        J["cos"] = J.s_cos if "s_cos" in J else J.cos
        J["n_err"], J["n_mlp"] = (J.s_err, J.s_mlp) if "s_err" in J else (J.n_err, J.n_mlp)
        jt = J.groupby(["stream", "k", "layer"]).apply(
            lambda g: pd.Series(dict(rel=float(np.median(g.rel)), cos=float(np.median(g.cos)),
                                     n_mlp=float(np.median(g.n_mlp)))), include_groups=False).round(3)
        jt.to_csv(out / "site_jac.csv")
        piv = jt.reset_index().pivot_table(index=["stream", "layer"], columns="k", values="rel")
        print("\nVJP fidelity ‖c_mlp − c_tc‖ / ‖c_mlp‖ by site and step (median over graphs)\n" + piv.round(2).to_string())
        agg = J.groupby(["stream", "k"]).apply(lambda g: pd.Series(dict(
            rel_w=float(g.n_err.sum() / g.n_mlp.sum()), cos_med=float(np.median(g.cos)))), include_groups=False)
        agg.round(3).to_csv(out / "site_jac_stream.csv")
        print("\nweighted over sites\n" + agg.round(3).to_string())


def drift(args: argparse.Namespace) -> None:
    """How far did fine-tuning move each action-expert feature (decoder / encoder cosine to the source)?"""
    import torch

    rows = []
    for L in range(18):
        a = torch.load(Path(args.src) / f"ae{L:02d}" / "tc.pt", map_location="cpu")
        b = torch.load(Path(args.new) / f"ae{L:02d}" / "tc.pt", map_location="cpu")
        cd = torch.nn.functional.cosine_similarity(a["W_dec"], b["W_dec"], dim=1)
        ce = torch.nn.functional.cosine_similarity(a["W_enc"], b["W_enc"], dim=1)
        alive = a["since_fired"] < 2_000_000
        r = dict(layer=L, dec_cos_med=float(cd[alive].median()), dec_cos_lt09=float((cd[alive] < 0.9).float().mean()),
                 enc_cos_med=float(ce[alive].median()), enc_cos_lt09=float((ce[alive] < 0.9).float().mean()))
        if "W_skip" in b:
            r["skip_fro"] = float(b["W_skip"].norm())
        rows.append(r)
    d = pd.DataFrame(rows).round(4)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    d.to_csv(Path(args.out) / "drift.csv", index=False)
    print(d.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--runs", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("drift")
    s.add_argument("--src", default="/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase1/full")
    s.add_argument("--new", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    {"summarize": summarize, "drift": drift}[args.cmd](args)


if __name__ == "__main__":
    main()
