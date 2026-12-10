"""Circuit tracing T079 (#13 SAE vs transcoder): at the VLM sites where the B code is made (wrist MLPs 12–13, T078),
does a dictionary of the MLP OUTPUT (TopK SAE, x = y) give a graph with less error than the transcoder (x̃ → y)?

Dictionaries: tc_train.py --variants "sae:sae;sae_s1:sae,seed1" --groups pg:12,13 (same frames, chunks, n_feat, k as
the T049 transcoders, phase1/full). The hybrid root phase19/hyb links every phase1/full site except pg12, pg13 → SAE.

Graphs: graph_a.py --kv-target 12,13,14:256-512 with --tc-root phase19/hyb on the T078 frames (same obs as
phase18/kv80). An SAE feature's pre-activation is W_enc · mlp(x̃): its edges pass through the real MLP Jacobian at
the operating point, and the site's error node gets c_mlp − J_mlpᵀ c_all (identity TE = D + Σ edges stays exact).
Removal checks of edges into SAE features push the source's change through the real MLP (nonlinear at α = 1).

compare  per graph, transcoder run vs SAE run:
  quality    identity, explained (paths through selected features only), selected TE share, edge mass by kind
  sites      at VLM 12, 13 (and 11 as a control): error share of the wrist (cam2) site TE, |te_err| / (|te_feat| +
             |te_err|); the dictionary's VJP miss n_err / n_mlp (‖c_mlp − c_dict‖ / ‖c_mlp‖, cotangent on x̃)
  words      explained share of the text input nodes' effect, all words and destination words (T078 word sets)
  code       B code at the wrist 12–13 sites: Δ_f = TE_f(B) − TE_f(A) over selected wrist features (per frame group);
             features needed for 80 % of Σ|Δ_f|, and Σ Δ_f / ΔS_feat (how much of the site's feature change the
             selected features carry)
  edges      removal checks by destination (into the 12–13 dictionary vs elsewhere) and scale: Pearson, Spearman,
             slope through the origin
Usage: python phase19_sae.py compare --tc-run phase18/kv80 --sae-run phase19/kvhyb --out phase19/cmp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from phase18_kv import P16, norm_lab, words  # noqa: E402

CT = Path("/outputs/VLA-shortcut-exps/analysis/circuit_tracing")
SITES = (11, 12, 13)


def dict_table(sae_root: Path) -> pd.DataFrame:
    rows = []
    for name, root in (("tc", CT / "phase1" / "full"), ("sae", sae_root / "sae"), ("sae_s1", sae_root / "sae_s1")):
        for L in (12, 13):
            p = root / f"pg{L:02d}" / "config.json"
            if not p.exists():
                continue
            r = json.loads(p.read_text())["result"]
            rows.append(dict(dict=name, layer=L, nmse=r["eval_nmse"], dead=r.get("dead_frac"),
                             **{f"nmse_{k}": v for k, v in r.get("eval_nmse_by_group", {}).items()}))
    return pd.DataFrame(rows)


def per_graph(run: Path, name: str, wire: pd.DataFrame, plan: pd.DataFrame, cinstr: dict) -> tuple:
    rows, crow = [], []
    for f in sorted((run / "graphs").glob("o*_k0_kv.json"), key=lambda p_: int(p_.name.split("_")[0][1:])):
        g = json.loads(f.read_text())
        info = g["info"]
        oi = int(info["obs"])
        pl, wr = plan.loc[oi], wire.loc[oi]
        wc = words(cinstr[(pl.fam, pl.cand, int(pl.init))])
        dest = wc & set.intersection(*[words(s) for s in str(wr.instr_b).split("|")]) - words(wr.instr_a)
        r = dict(run=name, obs=oi, fam=pl.fam, cand=pl.cand, init=int(pl.init), role=pl.role, J=info["J"],
                 ident=info["identity_rel_max"], explained=info["explained_vlm"], sel_share=info["sel_te_share_vlm"],
                 **{f"mass_{k}": v for k, v in info["feat_edge_mass"].items()})
        for s in g["site_jac"]:
            if s["stream"] == "pre" and s["layer"] in SITES:
                r[f"vjp_miss_{s['layer']}"] = s["n_err"] / max(s["n_mlp"], 1e-30)
                r[f"vjp_cos_{s['layer']}"] = s["cos"]
        for s in g["site_region"]:
            if s["stream"] == "pre" and s["layer"] in SITES and s["group"] == "cam2":
                r[f"err_share_{s['layer']}"] = abs(s["te_err"]) / max(abs(s["te_feat"]) + abs(s["te_err"]), 1e-30)
                r[f"S_{s['layer']}"] = s["te_feat"] + s["te_err"]
                r[f"Sfeat_{s['layer']}"] = s["te_feat"]
        txt = [n for n in g["nodes"] if n["kind"] == "in" and not n["label"].startswith("cam")]
        dst = [n for n in txt if norm_lab(n["label"]) in dest]
        for nm, lst in (("words", txt), ("dest", dst)):
            te = sum(n["te"] for n in lst)
            r[f"expl_{nm}"] = sum(n["te_explained"] for n in lst) / te if abs(te) > 1e-9 else np.nan
        feats = [n for n in g["nodes"] if n["kind"] == "feat" and n["stream"] == "pre"]
        for L in (12, 13):
            here = [n for n in feats if n["layer"] == L and n["group"] == "cam2"]
            r[f"n_sel_{L}"] = len(here)
            r[f"sel_cover_{L}"] = sum(n["te"] for n in here) / r[f"Sfeat_{L}"] if abs(r.get(f"Sfeat_{L}", 0)) > 1e-9 \
                else np.nan
            for n in here:
                crow.append(dict(run=name, obs=oi, fam=pl.fam, cand=pl.cand, init=int(pl.init), role=pl.role,
                                 layer=L, feature=int(n["feature"]), te=n["te"], te_explained=n["te_explained"]))
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(crow)


def code_table(G: pd.DataFrame, C: pd.DataFrame) -> pd.DataFrame:
    """B code at wrist 12–13: Δ_f = TE_f(B) − TE_f(A) per frame group, compactness and coverage."""
    rows = []
    for (run, fam, cand, init), gg in G.groupby(["run", "fam", "cand", "init"]):
        roles = gg.groupby("role").mean(numeric_only=True)  # several B sentences per group: their mean
        if not {"A", "B"} <= set(roles.index):
            continue
        cc = C[(C.run == run) & (C.fam == fam) & (C.cand == cand) & (C.init == init)]
        nr = gg.role.value_counts()
        a = cc[cc.role == "A"].groupby(["layer", "feature"]).te.sum() / nr["A"]
        b = cc[cc.role == "B"].groupby(["layer", "feature"]).te.sum() / nr["B"]
        d = b.reindex(a.index.union(b.index), fill_value=0) - a.reindex(a.index.union(b.index), fill_value=0)
        dS = sum(float(roles.loc["B", f"Sfeat_{L}"] - roles.loc["A", f"Sfeat_{L}"]) for L in (12, 13))
        dJ = float(roles.loc["B", "J"] - roles.loc["A", "J"])
        m = np.sort(np.abs(d.to_numpy()))[::-1]
        cum = np.cumsum(m) / max(m.sum(), 1e-30)
        rows.append(dict(run=run, fam=fam, cand=cand, init=init, n_feat=len(d), dS_feat=dS / dJ,
                         dS_site=sum(float(roles.loc["B", f"S_{L}"] - roles.loc["A", f"S_{L}"]) for L in (12, 13)) / dJ,
                         sel_cover=float(d.sum()) / dS if abs(dS) > 1e-9 else np.nan,
                         k50=int(np.searchsorted(cum, 0.5) + 1) if len(m) else 0,
                         k80=int(np.searchsorted(cum, 0.8) + 1) if len(m) else 0,
                         top10=float(m[:10].sum() / max(m.sum(), 1e-30)) if len(m) else np.nan))
    return pd.DataFrame(rows)


def edge_table(run: Path, name: str) -> pd.DataFrame:
    if not (run / "edge_checks.csv").exists():  # partial run
        return pd.DataFrame()
    e = pd.read_csv(run / "edge_checks.csv")
    e["dst"] = np.where((e.dst_stream == "pre") & e.dst_layer.isin([12, 13]), "into 12–13", "elsewhere")
    e["src"] = np.where((e.src_stream == "pre") & e.src_layer.isin([12, 13]), "from 12–13", "")
    rows = []
    for (dst, sc), gg in e.groupby(["dst", "scale"]):
        p, a = gg.pred.to_numpy(), gg.actual.to_numpy()
        rows.append(dict(run=name, dst=dst, scale=sc, n=len(gg), pearson=np.corrcoef(p, a)[0, 1] if len(gg) > 2 else np.nan,
                         spearman=pd.Series(p).rank().corr(pd.Series(a).rank()) if len(gg) > 2 else np.nan,
                         slope=float((p * a).sum() / max((p * p).sum(), 1e-30)),
                         med_rel=float(np.median(np.abs(a - p) / np.maximum(np.abs(p), 1e-12)))))
    return pd.DataFrame(rows)


def compare(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    wire = pd.read_csv(args.wire).set_index("obs")
    plan = pd.read_csv(P16 / "graphs1/plan.csv").set_index("obs")
    cinstr = {(r.fam, r.cand, int(r.init)): r.instr for r in plan[plan.role == "C"].itertuples()}
    gs, cs = zip(*(per_graph(Path(p), nm, wire, plan, cinstr) for nm, p in (("tc", args.tc_run), ("sae", args.sae_run))),
                 strict=True)
    G, C = pd.concat(gs), pd.concat(cs)
    common = set(G[G.run == "tc"].obs) & set(G[G.run == "sae"].obs)
    G, C = G[G.obs.isin(common)], C[C.obs.isin(common)]
    K = code_table(G, C)
    E = pd.concat([edge_table(Path(p), nm) for nm, p in (("tc", args.tc_run), ("sae", args.sae_run))])
    D = dict_table(Path(args.sae_root))
    for df, fn in ((G, "graphs.csv"), (C, "wrist_feats.csv"), (K, "code.csv"), (E, "edges.csv"), (D, "dicts.csv")):
        df.to_csv(out / fn, index=False)
    lines = [f"graphs in both runs: {len(common)}", "== dictionaries (eval nMSE; the SAE reconstructs y from y, the "
             "transcoder predicts y from x̃)", D.round(3).to_string(index=False)]
    cols = ["ident", "explained", "sel_share", "mass_feat", "mass_err", "mass_out", "expl_words", "expl_dest"]
    lines += ["== graph quality, median by role", G.groupby(["run", "role"])[cols].median().round(3).to_string()]
    cols = [c for L in SITES for c in (f"err_share_{L}", f"vjp_miss_{L}", f"vjp_cos_{L}")]
    lines += ["== wrist sites: error share of the site TE, dictionary VJP miss / cos (median over graphs)",
              G.groupby("run")[cols].median().round(3).T.to_string()]
    cols = [f"n_sel_{L}" for L in (12, 13)] + [f"sel_cover_{L}" for L in (12, 13)]
    lines += ["== selected wrist features at 12 / 13: count, Σ TE / S_feat (median by role)",
              G.groupby(["run", "role"])[cols].median().round(3).to_string()]
    chk = G.pivot_table(index="obs", columns="run", values=["S_12", "S_13"])
    lines += [f"basis-free site totals equal across runs: max |ΔS| / |S| = "
              f"{float(((chk['S_12']['tc'] - chk['S_12']['sae']).abs() / chk['S_12']['tc'].abs()).max()):.2e}"]
    lines += ["== B code at wrist 12–13 (Δ = B − A per frame group, J_B − J_A units): median",
              K.groupby("run")[["n_feat", "dS_site", "dS_feat", "sel_cover", "k50", "k80", "top10"]].median().round(3)
              .to_string()]
    lines += ["== removal checks by destination", E.round(3).to_string(index=False)]
    txt = "\n".join(lines)
    (out / "summary.txt").write_text(txt)
    print(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--tc-run", default=str(CT / "phase18" / "kv80"))
    c.add_argument("--sae-run", default=str(CT / "phase19" / "kvhyb"))
    c.add_argument("--sae-root", default=str(CT / "phase19" / "sae"))
    c.add_argument("--wire", default=str(CT / "phase18" / "wire_kv.csv"))
    c.add_argument("--out", default=str(CT / "phase19" / "cmp"))
    args = ap.parse_args()
    if args.cmd == "compare":
        compare(args)


if __name__ == "__main__":
    main()
