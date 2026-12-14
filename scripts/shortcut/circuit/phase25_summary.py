"""T085 tables: graphs at every denoising step and on the final action (phase25_steps.py).

Writes <run>/summary/*.csv and prints the tables:
  faith       identity error, edge / output removal checks, by step (k = 10: the final-action chain graph)
  by_k        medians by step: selected-node share, explained share, where feature outputs go, VLM QK share, error share
  decomp      final action vs the steps: for VLM feature groups, TE_final against S = 0.1 Σ_k TE_k (each step's own
              effect with x_k held, "direct sum"), TE_0 and TE_9; per-step shares of |0.1 TE_k|; the same on the
              complete per-site × region totals (site_region: every active feature + the error).
              Clean-estimate view: the step-k estimate of the action is x̂ = x_k − t_k v_k, so with x_k held its
              response to a node is e_k = t_k · TE_k (t_k = 1 − 0.1 k); if the final action ≈ the last step's
              estimate, TE_final ≈ e_9 = 0.1 · TE_9.
  regions     VLM |TE| by region (cam1 / wrist / text) and by layer, by step and suite
  ae_steps    chain graph: action-expert |TE| by the step its features sit in
  recurring   final-action VLM groups that rank top-20 by |TE| in many observations (per target)
Usage: <python> scripts/shortcut/circuit/phase25_summary.py --run <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.1  # |dt| of the Euler sampler (10 steps): x_N = x_0 − 0.1 Σ_k v_k, and J_k = −v_k (exec mean)
NL = 18


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


TOPTOK: dict = {}  # (obs, target) -> {(layer, feature, group): (top token label, its share of the node's te)} (final graphs)


def load(run: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.DataFrame]:
    infos, srs = [], {}
    for gf in sorted(run.glob("graphs/o*/graphs/*.json")):
        g = json.loads(gf.read_text())
        i = g["info"]
        infos.append({kk: vv for kk, vv in i.items() if not isinstance(vv, dict)}
                     | {f"mass_{kk}": vv for kk, vv in (i.get("feat_edge_mass") or {}).items()})
        srs[(i["obs"], i["k"], i["target"])] = pd.DataFrame(g["site_region"])
        if i["k"] >= 10:
            TOPTOK[(i["obs"], i["target"])] = {
                (n["layer"], n["feature"], n["group"]): (n["top_pos"][0]["label"], n["top_pos"][0]["te"] / n["te"])
                for n in g["nodes"] if n["kind"] == "feat" and n["stream"] == "pre" and n["top_pos"] and n["te"]}
    info = pd.DataFrame(infos)
    ecs = [pd.read_csv(f) for f in run.glob("graphs/o*/edge_checks.csv")]
    dcs = [pd.read_csv(f) for f in run.glob("graphs/o*/output_checks.csv")]
    return info, srs, pd.concat(ecs) if ecs else pd.DataFrame(), pd.concat(dcs) if dcs else pd.DataFrame()


def te_table(run: Path, o: int, k: int, t: str) -> pd.DataFrame | None:
    f = run / "graphs" / f"o{o:02d}" / "te" / f"o{o}_k{k}_{t}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    gn = z["groups"]
    return pd.DataFrame(dict(vlm=z["vlm"], layer=z["layer"].astype(int), feature=z["feature"], group=gn[z["group"]],
                             te=z["te"].astype(float)))


def chk(df: pd.DataFrame, by: list) -> pd.DataFrame:
    return df.groupby(by).apply(lambda g: pd.Series(dict(
        n=len(g), spearman=spearman(g.pred.abs().to_numpy(), g.actual.abs().to_numpy()),
        pearson=float(np.corrcoef(g.pred, g.actual)[0, 1]) if len(g) > 2 else np.nan,
        sign=float((np.sign(g.pred) == np.sign(g.actual)).mean()))), include_groups=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--top", type=int, default=500, help="decomp: top final-action VLM groups compared")
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "summary"
    out.mkdir(exist_ok=True)
    frames = pd.read_csv(run / "frames.csv")
    info, srs, ec, dc = load(run)
    info = info.merge(frames[["obs", "task_id", "success", "rule"]], on="obs", how="left")
    info.to_csv(out / "graphs.csv", index=False)
    print(f"{len(info)} graphs, {info.obs.nunique()} observations, steps {sorted(info.k.unique())}")
    pd.set_option("display.width", 220)

    # ---------------- faithfulness
    f1 = info.groupby("k").agg(identity_max=("identity_rel_max", "max"), identity_med=("identity_rel_med", "median"),
                               exact_live=("exact_live", "max"), exact_frozen=("exact_frozen", "max"),
                               wall_s=("wall_s", "median"))
    f1.to_csv(out / "faith_identity.csv")
    print("\nidentity (TE = D + Σ edges) and re-implementation exactness\n" + f1.to_string())
    if len(ec):
        ec["k_"] = np.where(ec.k >= 10, "final", "steps")
        e1 = chk(ec, ["k_", "src_stream", "dst_stream"])
        e1.to_csv(out / "faith_edges.csv")
        print("\nedge checks vs removal (MLP-frozen real model)\n" + e1.round(3).to_string())
        print(chk(ec, ["k"]).round(3).to_string())
    if len(dc):
        dc["k_"] = np.where(dc.k >= 10, "final", "steps")
        d1 = chk(dc, ["k_", "stream"])
        d1.to_csv(out / "faith_output.csv")
        print("\ndirect-to-output checks vs removal\n" + d1.round(3).to_string())

    # ---------------- by step
    info["err_share_vlm"] = info.err_te_vlm / (info.err_te_vlm + info.group_te_vlm)
    info["vlm_share_of_feat"] = info.group_te_vlm / (info.group_te_vlm + info.group_te_ae)
    cols = ["sel_te_share_vlm", "sel_te_share_ae", "explained_vlm", "explained_ae", "mass_out", "mass_feat",
            "mass_err", "mass_rest", "vlm_direct_qk_share", "err_share_vlm", "vlm_share_of_feat", "n_vlm_feat"]
    bk = info.groupby("k")[cols].median()
    bk.to_csv(out / "by_k.csv")
    print("\nmedians by step (k = 10: final action)\n" + bk.round(3).to_string())
    bt = info.groupby(["k", "target"])[["explained_vlm", "vlm_direct_qk_share", "vlm_share_of_feat"]].median().unstack()
    bt.to_csv(out / "by_k_target.csv")

    # ---------------- final action vs the steps (VLM feature groups, top-N tables)
    rows, share_rows, site_rows = [], [], []
    for (o, t), _g in info[info.k == 10].groupby(["obs", "target"]):
        fin = te_table(run, o, 10, t)
        if fin is None:
            continue
        fin = fin[fin.vlm].set_index(["layer", "feature", "group"]).te
        steps = {}
        for k in range(10):
            tk = te_table(run, o, k, t)
            if tk is not None:
                steps[k] = tk[tk.vlm].set_index(["layer", "feature", "group"]).te
        if len(steps) < 10:
            continue
        top = fin.abs().nlargest(a.top).index
        S = sum(DT * steps[k].reindex(top).fillna(0.0) for k in range(10))
        F = fin.reindex(top)
        r = dict(obs=o, target=t, suite=frames.set_index("obs").suite[o],
                 rho_sum=spearman(F.abs().to_numpy(), S.abs().to_numpy()),
                 pearson_sum=float(np.corrcoef(F, S)[0, 1]),
                 final_over_sum=float(F.abs().sum() / S.abs().sum()), sign_sum=float((np.sign(F) == np.sign(S)).mean()))
        for k in range(10):  # clean-estimate response e_k = t_k TE_k against the final action
            E = (1 - DT * k) * steps[k].reindex(top).fillna(0.0)
            r[f"pe{k}"] = float(np.corrcoef(F, E)[0, 1])
            r[f"re{k}"] = float(E.abs().sum() / F.abs().sum())
        for k in (0, 9):
            Tk = steps[k].reindex(top).fillna(0.0)
            r[f"rho_k{k}"] = spearman(F.abs().to_numpy(), Tk.abs().to_numpy())
            r[f"sign_k{k}"] = float((np.sign(F) == np.sign(Tk)).mean())
        rows.append(r)
        tot = sum(DT * steps[k].abs().sum() for k in range(10))
        share_rows.append(dict(obs=o, target=t, **{f"k{k}": float(DT * steps[k].abs().sum() / tot) for k in range(10)}))
        # complete per site × region totals (every active feature + the error): chain vs direct sum
        sf = srs[(o, 10, t)]
        sf = sf[sf.stream == "pre"].assign(tot=lambda d: d.te_feat + d.te_err).set_index(["layer", "group"]).tot
        ss = sum(DT * srs[(o, k, t)].query("stream == 'pre'").assign(tot=lambda d: d.te_feat + d.te_err)
                 .set_index(["layer", "group"]).tot for k in range(10))
        ss = ss.reindex(sf.index)
        e9 = DT * srs[(o, 9, t)].query("stream == 'pre'").assign(tot=lambda d: d.te_feat + d.te_err) \
            .set_index(["layer", "group"]).tot.reindex(sf.index)
        site_rows.append(dict(obs=o, target=t, pearson_sum=float(np.corrcoef(sf, ss)[0, 1]),
                              final_over_sum=float(sf.abs().sum() / ss.abs().sum()),
                              pearson_e9=float(np.corrcoef(sf, e9)[0, 1]), final_over_e9=float(sf.abs().sum() / e9.abs().sum())))
    if rows:
        dec = pd.DataFrame(rows)
        dec.to_csv(out / "decomp_groups.csv", index=False)
        main_c = ["rho_sum", "pearson_sum", "final_over_sum", "sign_sum", "rho_k0", "sign_k0", "rho_k9", "sign_k9"]
        print(f"\nfinal action vs steps, top-{a.top} VLM groups of the final graph (medians)\n"
              + dec.groupby("target")[main_c].median().round(3).to_string())
        print(dec[main_c].median().round(3).to_string())
        ce = pd.DataFrame({"pearson(F, e_k)": [dec[f"pe{k}"].median() for k in range(10)],
                           "sum|e_k| / sum|F|": [dec[f"re{k}"].median() for k in range(10)]}, index=range(10))
        ce.index.name = "k"
        ce.to_csv(out / "decomp_clean_estimate.csv")
        print("\nclean-estimate response e_k = t_k TE_k vs the final action (median over graphs)\n" + ce.round(3).to_string())
        print(dec.groupby("target")[[f"re{k}" for k in (0, 5, 9)] + [f"pe{k}" for k in (0, 5, 9)]].median().round(3)
              .to_string())
        print(dec.groupby(["suite", "target"])[["pe0", "pe5", "pe9", "re0", "re9", "rho_sum", "final_over_sum"]]
              .median().round(3).to_string())
        sh = pd.DataFrame(share_rows)
        sh.to_csv(out / "decomp_step_share.csv", index=False)
        print("\nshare of Σ_k |0.1 TE_k| (VLM groups) by step, median\n" + sh.drop(columns=["obs"]).groupby("target")
              .median().round(3).to_string())
        st = pd.DataFrame(site_rows)
        st.to_csv(out / "decomp_sites.csv", index=False)
        print("\nper VLM site × region totals (features + error): final vs direct sum (median)\n"
              + st.groupby("target")[["pearson_sum", "final_over_sum", "pearson_e9", "final_over_e9"]].median().round(3)
              .to_string())

    # ---------------- regions and layers (VLM |TE| of the saved groups)
    reg_rows, lay_rows, ae_rows = [], [], []
    for r in info.itertuples():
        tt = te_table(run, r.obs, r.k, r.target)
        if tt is None:
            continue
        v = tt[tt.vlm]
        tot = v.te.abs().sum()
        for gname, x in v.groupby("group").te:
            reg_rows.append(dict(obs=r.obs, k=r.k, target=r.target, suite=r.suite, group=gname,
                                 share=float(x.abs().sum() / tot)))
        for L, x in v.groupby("layer").te:
            lay_rows.append(dict(obs=r.obs, k=r.k, target=r.target, layer=L, share=float(x.abs().sum() / tot)))
        if r.k == 10:
            ae = tt[~tt.vlm]
            for s_, x in ae.groupby(ae.layer // NL).te:
                ae_rows.append(dict(obs=r.obs, target=r.target, step=s_, share=float(x.abs().sum() / ae.te.abs().sum())))
    if reg_rows:
        rg = pd.DataFrame(reg_rows)
        rg.to_csv(out / "regions.csv", index=False)
        print("\nVLM |TE| by region (median share over graphs)\n"
              + rg.groupby(["k", "group"]).share.median().unstack().round(3).to_string())
        print(rg[rg.k.isin([0, 9, 10])].groupby(["suite", "k", "group"]).share.median().unstack().round(3).to_string())
        ly = pd.DataFrame(lay_rows)
        ly.to_csv(out / "layers.csv", index=False)
        print("\nVLM |TE| by layer (median share)\n" + ly[ly.k.isin([0, 5, 9, 10])].groupby(["layer", "k"]).share
              .median().unstack().round(3).to_string())
    if ae_rows:
        ae = pd.DataFrame(ae_rows)
        ae.to_csv(out / "ae_steps.csv", index=False)
        print("\nchain graph: action-expert |TE| by the step its features sit in (median share)\n"
              + ae.groupby(["target", "step"]).share.median().unstack().round(3).to_string())

    # ---------------- recurring final-action VLM groups
    rec = []
    for r in info[info.k == 10].itertuples():
        tt = te_table(run, r.obs, 10, r.target)
        if tt is None:
            continue
        v = tt[tt.vlm].assign(a=lambda d: d.te.abs()).nlargest(20, "a")
        v = v.assign(rank=np.arange(1, len(v) + 1), obs=r.obs, target=r.target, suite=r.suite,
                     share=v.a / tt[tt.vlm].te.abs().sum())
        tk = TOPTOK.get((r.obs, r.target), {})
        tl = [tk.get((int(L), int(f), g), ("?", np.nan)) for L, f, g in zip(v.layer, v.feature, v.group)]
        v = v.assign(top_tok=[x[0] for x in tl], top_tok_share=[x[1] for x in tl])
        rec.append(v[["obs", "target", "suite", "layer", "feature", "group", "te", "share", "rank", "top_tok",
                      "top_tok_share"]])
    if rec:
        rc = pd.concat(rec)
        rc.to_csv(out / "recurring_top20.csv", index=False)
        n_obs = rc.obs.nunique()
        agg = rc.groupby(["target", "layer", "feature", "group"]).agg(
            n_obs=("obs", "nunique"), n_suites=("suite", "nunique"), med_rank=("rank", "median"),
            med_share=("share", "median"), pos=("te", lambda x: float((x > 0).mean())),
            top_tok=("top_tok", lambda x: x.mode().iat[0]), top_tok_share=("top_tok_share", "median")).reset_index()
        agg = agg.sort_values(["target", "n_obs", "med_rank"], ascending=[True, False, True])
        agg.to_csv(out / "recurring.csv", index=False)
        print(f"\nfinal-action VLM groups in the top 20 of many observations (of {n_obs})\n"
              + agg.groupby("target").head(8).to_string(index=False))
        rc["bos"] = rc.top_tok == "'<bos>'"
        print("share of top-20 slots whose node sits mostly on <bos>, by target\n"
              + rc.groupby("target").bos.mean().round(3).to_string())

    # ---------------- J per step
    jt = info.pivot_table(index=["obs", "target"], columns="k", values="J")
    jt.to_csv(out / "J.csv")


if __name__ == "__main__":
    main()
