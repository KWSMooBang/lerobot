"""Circuit tracing T073 (b): summary of the grasp-frame attribution graphs with the mechanism split, and the
feature bundles for the intervention test (c).

Reads <phase13>/run_b (grasp frames B = t_close − 2, k = 0 and 9) and run_b_open (the same episodes' approach
frames A = t_close − 15, k = 0), target close@exec (+ = toward closing over the executed chunk positions).

Writes (into <phase13>/summary_b/):
  faithfulness.csv   identity, mechanism-split error, edge / output / QK checks
  mech.csv           per graph and edge class (vlm>ae, vlm>out, ae>ae, ae>out, in>…): signed share of each part
                     (Σ part·sign(edge) / Σ|edge|), |part| share, and the net (signed) sums
  regions.csv        VLM |TE| by region and layer band at grasp frames
  recurring.csv      feature nodes across episodes: mean TE at B and A, mean B − A, presence
  bundles.json       feature bundles (VLM wrist / action expert / both, by mean B − A over episodes)

Usage: python phase13_summary.py [--root <phase13>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = "/outputs/VLA-shortcut-exps/analysis/circuit_tracing/phase13"


def load(run: Path) -> list[dict]:
    d = run / "graphs"
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--min-presence", type=float, default=0.5, help="fraction of B graphs a bundle feature must appear in")
    ap.add_argument("--min-presence-vlm", type=float, default=0.25, help="same for VLM features (they are diffuse, T053)")
    a = ap.parse_args()
    root = Path(a.root)
    out = root / "summary_b"
    out.mkdir(exist_ok=True)
    frames = pd.read_csv(root / "frames_eval.csv").set_index("obs")
    gB, gA = load(root / "run_b"), load(root / "run_b_open")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    # ---------------- faithfulness
    fa = []
    for name, gs in (("B", gB), ("A", gA)):
        for g in gs:
            i = g["info"]
            fa.append(dict(frames=name, obs=i["obs"], k=i["k"], suite=i["suite"], J=i["J"],
                           identity_rel_max=i["identity_rel_max"], mech_split_err=i["mech_split_err"],
                           explained_vlm=i["explained_vlm"], explained_ae=i["explained_ae"],
                           vlm_direct_qk_share=i["vlm_direct_qk_share"], err_te_vlm=i["err_te_vlm"],
                           group_te_vlm=i["group_te_vlm"], group_te_ae=i["group_te_ae"], x_te=i["x_te"],
                           in_te_sum=i["in_te_sum"]))
    fa = pd.DataFrame(fa)
    fa.to_csv(out / "faithfulness.csv", index=False)
    print("== faithfulness (median by frames, k)")
    print(fa.groupby(["frames", "k"])[["J", "identity_rel_max", "mech_split_err", "explained_vlm", "explained_ae",
                                       "vlm_direct_qk_share"]].median().round(4).to_string())
    for run in ("run_b", "run_b_open"):
        for fn in ("edge_checks", "output_checks", "mech_checks"):
            p = root / run / f"{fn}.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            by = {"edge_checks": ["k", "src_stream", "dst_stream"], "output_checks": ["k", "stream"],
                  "mech_checks": ["k", "kind"]}[fn]
            s = d.groupby(by).apply(lambda x: pd.Series(dict(
                n=len(x), spearman=spearman(x.pred.abs().to_numpy(), x.actual.abs().to_numpy()),
                pearson=float(np.corrcoef(x.pred, x.actual)[0, 1]),
                sign=float((np.sign(x.pred) == np.sign(x.actual)).mean()))), include_groups=False)
            s.to_csv(out / f"{run}_{fn}_summary.csv")
            print(f"== {run} {fn}\n{s.round(3).to_string()}")

    # ---------------- mechanism split by edge class
    PARTS = ("qk_ae", "qk_vlm", "size", "frozen")
    mrows = []
    for name, gs in (("B", gB), ("A", gA)):
        for g in gs:
            i = g["info"]
            for cls, r in (i.get("mech") or {}).items():
                mrows.append(dict(frames=name, obs=i["obs"], k=i["k"], suite=i["suite"], cls=cls, **r))
    md = pd.DataFrame(mrows)
    md.to_csv(out / "mech.csv", index=False)
    agg = md.groupby(["frames", "k", "cls"])[[*PARTS, *[f"abs_{p}" for p in PARTS]]].median()
    print("== mechanism split: signed share of each part (Σ part·sign(edge)/Σ|edge|), median over graphs")
    print(agg.round(3).to_string())
    net = md[md.cls.isin(["vlmall>out", "vlm>out", "vlm>ae", "in>out"])].copy()
    for p in PARTS:
        net[f"netfrac_{p}"] = net[f"net_{p}"] / net.net.where(net.net.abs() > 1e-9)
    net["net_over_mass"] = net.net / net.mass
    print("== net (signed) sums: Σ part / Σ edge, and |Σ edge| / Σ|edge| (cancellation), median over graphs")
    print(net.groupby(["frames", "k", "cls"])[["net_over_mass", *[f"netfrac_{p}" for p in PARTS]]].median()
          .round(3).to_string())

    # ---------------- B − A of the per-mechanism totals (all VLM MLP outputs / input tokens → output, k = 0)
    nk = net[(net.k == 0) & net.cls.isin(["vlmall>out", "in>out"])].copy()
    nk["ep"] = nk.obs.map(frames.ep)
    cols = ["net", *[f"net_{p}" for p in PARTS]]
    pv = nk.pivot_table(index=["ep", "cls"], columns="frames", values=cols)
    if "A" in pv.columns.get_level_values(1):
        dd = pd.DataFrame({c: pv[(c, "B")] - pv[(c, "A")] for c in cols}).reset_index()
        dd.to_csv(out / "mech_b_minus_a.csv", index=False)
        tot = dd.groupby("cls")[cols].sum()
        print("== B − A of the direct-to-output totals per mechanism (sum over episodes; share of B − A of net)")
        print(pd.concat([tot, tot[[f"net_{p}" for p in PARTS]].div(tot.net, axis=0).add_prefix("share_")], axis=1)
              .round(3).to_string())

    # ---------------- where the VLM effect is at grasp frames
    rrows = []
    for g in gB:
        i = g["info"]
        for nd in g["nodes"]:
            if nd["kind"] == "feat" and nd["stream"] == "pre":
                rrows.append(dict(obs=i["obs"], k=i["k"], region=nd["group"], layer=nd["layer"], te=nd["te"],
                                  qk=(nd["d_mech"] or {}).get("qk_ae", np.nan), d=nd["d"]))
    rd = pd.DataFrame(rrows)
    rd["band"] = pd.cut(rd.layer, [-1, 8, 11, 14, 17], labels=["0-8", "9-11", "12-14", "15-16"])
    reg = rd.assign(a=rd.te.abs()).groupby(["k", "region"]).a.sum() / rd.assign(a=rd.te.abs()).groupby("k").a.sum()
    band = rd.assign(a=rd.te.abs()).groupby(["k", "band"], observed=True).a.sum() / \
        rd.assign(a=rd.te.abs()).groupby("k").a.sum()
    pd.concat([reg.rename("share"), band.rename("share")]).to_csv(out / "regions.csv")
    print("== selected VLM feature |TE| share by region / layer band (B frames)")
    print(reg.round(3).to_string())
    print(band.round(3).to_string())

    # ---------------- recurring features: B vs A of the same episode (k = 0)
    def feat_table(gs: list[dict], k: int) -> pd.DataFrame:
        rows = []
        for g in gs:
            i = g["info"]
            if i["k"] != k:
                continue
            ep = int(frames.loc[i["obs"], "ep"])
            for nd in g["nodes"]:
                if nd["kind"] == "feat":
                    rows.append(dict(ep=ep, stream=nd["stream"], layer=nd["layer"], feature=nd["feature"],
                                     group=nd["group"], te=nd["te"], act=nd["act"], d=nd["d"],
                                     qk=(nd["d_mech"] or {}).get("qk_ae", np.nan)))
        return pd.DataFrame(rows)

    tb, ta = feat_table(gB, 0), feat_table(gA, 0)
    if ta.empty:
        print("no approach-frame graphs yet: skipping recurring features and bundles")
        return
    eps = sorted(set(tb.ep) & set(ta.ep))
    key = ["stream", "layer", "feature", "group"]
    wb = tb.pivot_table(index=key, columns="ep", values="te", aggfunc="sum").reindex(columns=eps)
    wa = ta.pivot_table(index=key, columns="ep", values="te", aggfunc="sum").reindex(columns=eps)
    allk = wb.index.union(wa.index)
    wb, wa = wb.reindex(allk), wa.reindex(allk)
    rec = pd.DataFrame(index=allk)
    rec["present_B"] = wb.notna().mean(1)
    rec["present_A"] = wa.notna().mean(1)
    rec["te_B"] = wb.fillna(0).mean(1)
    rec["te_A"] = wa.fillna(0).mean(1)
    diff = wb.fillna(0) - wa.fillna(0)
    rec["diff"] = diff.mean(1)
    rec["diff_pos_frac"] = (diff > 0).mean(1)
    rec = rec.reset_index().sort_values("diff", ascending=False)
    rec.to_csv(out / "recurring.csv", index=False)
    print("== top features by mean (TE_B − TE_A) over episodes (k=0), present in ≥ half of B graphs")
    print(rec[rec.present_B >= a.min_presence].head(25).round(4).to_string(index=False))
    print("== most negative (push toward staying open at B relative to A)")
    print(rec[rec.present_B >= a.min_presence].tail(10).round(4).to_string(index=False))

    # ---------------- bundles for (c): features pushing toward closing more at B than at A
    # action-expert layer 0 is excluded: its dense features read the noisy action input (T059), and the graph
    # frames A and B have different noise, so their B − A is not about the scene
    mean_act = tb.assign(n=1).groupby(key).act.mean()  # Σ over positions of the activation, mean over B graphs
    npos = {"suf": 50}
    rec_ok = rec[~((rec.stream == "suf") & (rec.layer == 0))]
    # action expert: on more at B in most episodes; VLM (diffuse, each feature in few graphs): mean B − A > 0
    cand_ae = rec_ok[(rec_ok.stream == "suf") & (rec_ok["diff"] > 0) & (rec_ok.diff_pos_frac >= 0.6)
                     & (rec_ok.present_B >= a.min_presence)]
    cand_vlm = rec_ok[(rec_ok.stream == "pre") & (rec_ok["diff"] > 0) & (rec_ok.present_B >= a.min_presence_vlm)]
    cand = pd.concat([cand_ae, cand_vlm]).sort_values("diff", ascending=False)
    bundles = {}
    sets = [(f"vlm{n}", cand_vlm.head(n)) for n in (10, 30, 100) if len(cand_vlm) >= n]
    sets += [("ae10", cand_ae.head(10)), (f"ae{len(cand_ae)}", cand_ae),
             (f"ae{len(cand_ae)}+vlm{len(cand_vlm.head(30))}", pd.concat([cand_ae, cand_vlm.head(30)]))]
    for name, c in sets:
        if True:
            bundles[name] = [
                dict(site=f"{r.stream}{int(r.layer)}", feature=int(r.feature),
                     region=("all" if r.stream == "suf" else r.group), diff=float(getattr(r, "diff")),
                     act_b=float(mean_act.get((r.stream, r.layer, r.feature, r.group), 0.0))
                     / npos.get(r.stream, 1))
                for r in c.itertuples()]
    (out / "bundles.json").write_text(json.dumps(bundles, indent=1))
    print("== bundles:", {k: len(v) for k, v in bundles.items()},
          "candidates", len(cand), "(VLM", int((cand.stream == "pre").sum()), ")")
    print(cand.head(40).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
