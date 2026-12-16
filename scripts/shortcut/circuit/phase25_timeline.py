"""T086 tables: the T085 graphs over whole episodes (every policy call up to task completion).

Reads <run2>/frames_all.csv (phase25_steps.py frames-all) and the graphs of run2 (final action + k0 + k9, × x / y /
z / grip) plus, for the 40 calls run1 already did, run1's graphs of the same call (same noise). Per frame × target:
  vlm_feat   VLM share of feature |TE| (VLM / (VLM + action expert))
  regions    VLM |TE| share of cam1 / cam2 (wrist) / text tokens; layer bands 0, 11–13, 14–16
  pe<k>, re<k>  final action TE vs the step-k clean-estimate response t_k · TE_k (t_k = 1 − 0.1 k), top-N VLM groups,
             for every denoising step k = 0..9 (k90 = first step with Pearson ≥ 0.9)
  ae_last    chain graph: share of the action expert |TE| in step-9 features
  bos20      share of the top-20 final VLM nodes that sit mostly on <bos>
  faith      identity error; edge / output checks vs removal by phase
Groups: phase (reach / close / carry / release, from the executed gripper command and the grasp state), position in
the episode (rel bins), suite. Also the top final-action VLM groups that recur within each phase.
Usage: <python> scripts/shortcut/circuit/phase25_timeline.py --run2 <dir> --run1 <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase25_summary import DT, NL, chk, spearman

TARGETS = ("x@exec", "y@exec", "z@exec", "grip@exec")
PHASES = ("reach", "close", "carry", "release")


def te_load(f: Path) -> pd.DataFrame | None:
    if not f.exists():
        return None
    z = np.load(f)
    return pd.DataFrame(dict(vlm=z["vlm"], layer=z["layer"].astype(int), feature=z["feature"],
                             group=z["groups"][z["group"]], te=z["te"].astype(float)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run2", required=True)
    ap.add_argument("--run1", required=True)
    ap.add_argument("--top", type=int, default=500)
    a = ap.parse_args()
    run1, run2 = Path(a.run1), Path(a.run2)
    out = run2 / "summary"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 230)
    fa = pd.read_csv(run2 / "frames_all.csv")

    rows, recs, ecs, dcs = [], [], [], []
    for r in fa.itertuples():
        gd, oid = ((run1 / "graphs" / f"o{r.run1_obs:02d}", r.run1_obs) if r.run1_obs >= 0
                   else (run2 / "graphs" / f"o{r.obs:03d}", r.obs))
        if not all((gd / "graphs" / f"o{oid}_k{k}_{t}.json").exists() for t in TARGETS for k in (0, 9, 10)):
            continue
        for f_, lst in (("edge_checks.csv", ecs), ("output_checks.csv", dcs)):
            if (gd / f_).exists():
                c_ = pd.read_csv(gd / f_)
                lst.append(c_[c_.k.isin([0, 9, 10])].assign(obs=r.obs, phase=r.phase))
        for t in TARGETS:
            g = json.loads((gd / "graphs" / f"o{oid}_k10_{t}.json").read_text())
            i = g["info"]
            te = {k: te_load(gd / "te" / f"o{oid}_k{k}_{t}.npz") for k in range(11)}
            fin = te[10][te[10].vlm].set_index(["layer", "feature", "group"]).te
            top = fin.abs().nlargest(a.top).index
            F = fin.reindex(top)
            d = dict(obs=r.obs, suite=r.suite, task_id=r.task_id, ep_idx=r.ep_idx, call=r.call, rel=r.rel,
                     phase=r.phase, n_grasp=r.n_grasp, level=r.level, target=t, J=i["J"],
                     identity=i["identity_rel_max"], vlm_feat=i["group_te_vlm"] / (i["group_te_vlm"] + i["group_te_ae"]),
                     explained_vlm=i["explained_vlm"], qk=i["vlm_direct_qk_share"], sel_vlm=i["sel_te_share_vlm"])
            for k in range(10):  # clean-estimate response e_k = t_k TE_k (t_k = 1 − 0.1 k) vs the final action
                if te[k] is None:
                    continue
                E = (1 - DT * k) * te[k][te[k].vlm].set_index(["layer", "feature", "group"]).te.reindex(top).fillna(0.0)
                d[f"pe{k}"] = float(np.corrcoef(F, E)[0, 1])
                d[f"re{k}"] = float(E.abs().sum() / F.abs().sum())
                if k in (0, 9):
                    d[f"rho{k}"] = spearman(F.abs().to_numpy(), E.abs().to_numpy())
            v = te[10][te[10].vlm]
            tot = v.te.abs().sum()
            for gname in ("cam1", "cam2", "text"):
                d[gname] = float(v[v.group == gname].te.abs().sum() / tot)
            for nm, (lo, hi) in (("L0", (0, 0)), ("L11_13", (11, 13)), ("L14_16", (14, 16))):
                d[nm] = float(v[v.layer.between(lo, hi)].te.abs().sum() / tot)
            ae = te[10][~te[10].vlm]
            d["ae_last"] = float(ae[ae.layer // NL == 9].te.abs().sum() / ae.te.abs().sum())
            tok = {(n["layer"], n["feature"], n["group"]): n["top_pos"][0]["label"]
                   for n in g["nodes"] if n["kind"] == "feat" and n["stream"] == "pre" and n["top_pos"]}
            t20 = v.assign(a_=v.te.abs()).nlargest(20, "a_")
            labs = [tok.get((int(L), int(f), gg), "?") for L, f, gg in zip(t20.layer, t20.feature, t20.group)]
            d["bos20"] = float(np.mean([x == "'<bos>'" for x in labs]))
            rows.append(d)
            recs.append(t20.assign(obs=r.obs, ep_idx=r.ep_idx, suite=r.suite, phase=r.phase, target=t, top_tok=labs,
                                   rank=np.arange(1, len(t20) + 1), share=t20.a_ / tot)
                        [["obs", "ep_idx", "suite", "phase", "target", "layer", "feature", "group", "te", "share",
                          "rank", "top_tok"]])
    if not rows:
        print("no complete frames yet")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / "timeline_frames.csv", index=False)
    n_fr = df.obs.nunique()
    print(f"{n_fr} frames ({df.ep_idx.nunique()} episodes) of {len(fa)}; by phase "
          + json.dumps(df.drop_duplicates("obs").phase.value_counts().to_dict()))

    # ---------------- faithfulness
    print(f"\nidentity max {df.identity.max():.1e}, median {df.identity.median():.1e}")
    if ecs:
        ec = pd.concat(ecs)
        ec["kk"] = np.where(ec.k >= 10, "final", "k0/k9")
        e1 = chk(ec, ["kk", "src_stream", "dst_stream"])
        e1.to_csv(out / "timeline_faith_edges.csv")
        print("edge checks vs removal\n" + e1.round(3).to_string())
        print(chk(ec, ["phase"]).round(3).to_string())
    if dcs:
        dc = pd.concat(dcs)
        dc["kk"] = np.where(dc.k >= 10, "final", "k0/k9")
        print("output checks vs removal\n" + chk(dc, ["kk", "stream"]).round(3).to_string())

    # ---------------- by phase / position / suite
    cols = ["vlm_feat", "pe0", "re0", "rho0", "pe9", "re9", "cam1", "cam2", "text", "L11_13", "L14_16", "L0",
            "ae_last", "bos20", "qk", "explained_vlm", "sel_vlm"]
    bp = df.groupby(["target", "phase"])[cols].median()
    bp.insert(0, "n", df.groupby(["target", "phase"]).size())
    bp.to_csv(out / "timeline_by_phase.csv")
    print("\nmedians by target × phase\n" + bp.round(3).to_string())
    df["rel_bin"] = pd.cut(df.rel, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0], labels=["0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1"])
    br = df.groupby(["target", "rel_bin"], observed=True)[["vlm_feat", "pe0", "re0", "pe9", "cam1", "cam2", "text",
                                                           "ae_last", "bos20"]].median()
    br.to_csv(out / "timeline_by_rel.csv")
    print("\nmedians by target × position in the episode\n" + br.round(3).to_string())
    bs = df[df.target != "grip@exec"].groupby(["suite", "phase"])[["cam1", "cam2", "text", "vlm_feat", "pe0"]].median()
    bs.insert(0, "n", df[df.target != "grip@exec"].groupby(["suite", "phase"]).size())
    bs.to_csv(out / "timeline_by_suite_phase.csv")
    print("\nx / y / z by suite × phase\n" + bs.round(3).to_string())

    # ---------------- every denoising step: when does the step-k response match the final action
    pk = [f"pe{k}" for k in range(10) if f"pe{k}" in df]
    df["k90"] = df[pk].ge(0.9).to_numpy().argmax(axis=1).astype(float)
    df.loc[~df[pk].ge(0.9).any(axis=1), "k90"] = np.nan
    st = df.groupby(["target", "phase"])[pk + ["k90"]].median()
    st.insert(0, "n", df.groupby(["target", "phase"]).size())
    st.to_csv(out / "timeline_steps.csv")
    print("\npearson(final TE, t_k TE_k) per denoising step k (median), k90 = first k with ≥ 0.9\n" + st.round(2).to_string())
    rk = df.groupby(["target", "phase"])[[f"re{k}" for k in range(10) if f"re{k}" in df]].median()
    print("\nsize |t_k TE_k| / |final TE| per step (median)\n" + rk.round(2).to_string())

    # ---------------- recurring final-action VLM groups within a phase
    rc = pd.concat(recs)
    rc.to_csv(out / "timeline_top20.csv", index=False)
    n_ph = df.drop_duplicates("obs").groupby("phase").size()
    agg = rc.groupby(["target", "phase", "layer", "feature", "group"]).agg(
        n_frames=("obs", "nunique"), n_eps=("ep_idx", "nunique"), n_suites=("suite", "nunique"),
        med_rank=("rank", "median"), med_share=("share", "median"), pos=("te", lambda x: float((x > 0).mean())),
        top_tok=("top_tok", lambda x: x.mode().iat[0])).reset_index()
    agg["frac_frames"] = agg.n_frames / agg.phase.map(n_ph)
    agg = agg.sort_values(["target", "phase", "n_frames", "med_rank"], ascending=[True, True, False, True])
    agg.to_csv(out / "timeline_recurring.csv", index=False)
    print("\nfinal-action VLM groups in the top 20 of many frames, per target × phase (top 4)\n"
          + agg.groupby(["target", "phase"]).head(4)[["target", "phase", "layer", "feature", "group", "n_frames",
                                                      "frac_frames", "n_suites", "med_rank", "pos", "top_tok"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
