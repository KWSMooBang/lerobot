"""Summarise graph_a.py runs (phase 3): per-graph table, check tables, where VLM feature effects live, QK moves,
and a compact sub-graph per graph for visualisation.

    python scripts/shortcut/circuit/phase3_summary.py <run dir> [<run dir> ...]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase2b import spearman  # noqa: E402


def chk(df: pd.DataFrame, by: list) -> pd.DataFrame:
    return df.groupby(by).apply(lambda g: pd.Series(dict(
        n=len(g), spearman=spearman(g.pred.abs().to_numpy(), g.actual.abs().to_numpy()),
        pearson=float(np.corrcoef(g.pred, g.actual)[0, 1]),
        sign=float((np.sign(g.pred) == np.sign(g.actual)).mean()))), include_groups=False)


def key_group(lab: str) -> str:
    if lab.startswith("cam"):
        return lab.split()[0]
    if lab.startswith("a") and lab[1:].isdigit():
        return "action"
    return "bos" if "<bos>" in lab else "text"


def subgraph(g: dict, n_vlm: int = 14, n_ae: int = 14, n_in: int = 8, n_edges: int = 90) -> dict:
    """balanced view: top VLM / action-expert feature nodes and inputs by |TE| (+ x_t), strongest edges among them."""
    nodes = {nd["id"]: nd for nd in g["nodes"]}

    def top(pred: Any, m: int) -> list:
        return [nd["id"] for nd in sorted((nd for nd in g["nodes"] if pred(nd)), key=lambda nd: -abs(nd["te"]))[:m]]

    keep = set(top(lambda nd: nd["kind"] == "feat" and nd["stream"] == "pre", n_vlm)
               + top(lambda nd: nd["kind"] == "feat" and nd["stream"] == "suf", n_ae)
               + top(lambda nd: nd["kind"] == "in", n_in) + top(lambda nd: nd["kind"] == "x", 1))
    w = {(e["src"], e["dst"]): e["w"] for e in g["edges"]}  # pruned edges first, then fill from D
    es = [dict(src=s_, dst=t_, w=v) for (s_, t_), v in w.items() if s_ in keep and (t_ == "out" or t_ in keep)]
    es += [dict(src=i_, dst="out", w=nodes[i_]["d"]) for i_ in keep if (i_, "out") not in w]
    es.sort(key=lambda e: -abs(e["w"]))
    es = es[:n_edges]
    return dict(nodes=[{k: nodes[i][k] for k in ("id", "kind", "stream", "layer", "label", "te", "d", "te_explained",
                                                  "influence", "top_pos", "group")} for i in sorted(keep)],
                edges=es)


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        graphs = sorted((run / "graphs").glob("*.json"))
        rows, regions, layers, qk_rows, subs = [], [], [], [], {}
        for p in graphs:
            g = json.loads(p.read_text())
            i = g["info"]
            fm = i["feat_edge_mass"]
            rows.append(dict(
                obs=i["obs"], suite=i["suite"], k=i["k"], target=i["target"], J=i["J"],
                identity_rel_max=i["identity_rel_max"], sel_share_vlm=i["sel_te_share_vlm"],
                sel_share_ae=i["sel_te_share_ae"], explained_vlm=i["explained_vlm"], explained_ae=i["explained_ae"],
                expl_sp_vlm=i["explained_vs_real_vlm"]["spearman"], expl_sp_ae=i["explained_vs_real_ae"]["spearman"],
                mass_out=fm["out"], mass_feat=fm["feat"], mass_err=fm["err"], mass_rest=fm["rest"],
                vlm_direct_qk=i["vlm_direct_qk_share"], kept=i["n_kept"], kept_vlm=i["n_kept_vlm"],
                group_te_vlm=i["group_te_vlm"], group_te_ae=i["group_te_ae"], err_te_vlm=i["err_te_vlm"],
                err_te_ae=i["err_te_ae"], wall_s=i["wall_s"]))
            for nd in g["nodes"]:
                if nd["kind"] == "feat":
                    grp = nd["group"]
                    if grp not in ("cam1", "cam2", "cam3", "text", "act"):  # --group pos: region of the position
                        grp = "act" if nd["stream"] == "suf" else key_group(nd["top_pos"][0]["label"])
                        grp = "text" if grp == "bos" else grp
                    regions.append(dict(k=i["k"], target=i["target"], obs=i["obs"], stream=nd["stream"],
                                        group=grp, layer=nd["layer"], te=abs(nd["te"]),
                                        expl=np.sign(nd["te"]) * nd["te_explained"]))
            for q in g["qk"]:
                tot = sum(abs(mv["dp"]) for mv in q["moves"]) or 1.0
                for mv in q["moves"]:
                    qk_rows.append(dict(k=i["k"], obs=i["obs"], target=i["target"], key=key_group(mv["key"]),
                                        ae_layer=mv["ae_layer"], share=abs(mv["dp"]) / tot,
                                        qk_frac=1 - abs(q["d_qkfix"]) / max(abs(q["d"]), 1e-12)))
            subs[p.stem] = dict(info={k: i[k] for k in ("obs", "suite", "task", "k", "target", "J")}, **subgraph(g))
        tab = pd.DataFrame(rows)
        tab.to_csv(run / "graph_table.csv", index=False)
        reg = pd.DataFrame(regions)
        r1 = reg.groupby(["k", "stream", "group"]).agg(te=("te", "sum"), expl=("expl", "sum"), n=("te", "size"))
        r1["te_share"] = r1.te / r1.groupby(level=[0, 1]).te.transform("sum")
        r1["explained"] = r1.expl / r1.te
        r1.to_csv(run / "regions.csv")
        r2 = reg.groupby(["k", "stream", "layer"]).te.sum()
        r2 = (r2 / r2.groupby(level=[0, 1]).transform("sum")).rename("te_share")
        r2.to_csv(run / "layers.csv")
        qk = pd.DataFrame(qk_rows)
        q1 = qk.groupby(["k", "key"]).share.sum() / qk.groupby("k").share.sum()
        q2 = qk.groupby(["k", "ae_layer"]).share.sum() / qk.groupby("k").share.sum()
        q1.rename("share").to_csv(run / "qk_keys.csv")
        q2.rename("share").to_csv(run / "qk_layers.csv")
        (run / "subgraphs.json").write_text(json.dumps(subs))
        ec, dc = pd.read_csv(run / "edge_checks.csv"), pd.read_csv(run / "output_checks.csv")
        c1 = chk(ec, ["k", "src_stream", "dst_stream"])
        c2 = chk(dc, ["k", "stream"])
        c1.to_csv(run / "edge_check_summary.csv")
        c2.to_csv(run / "output_check_summary.csv")
        cols = ["identity_rel_max", "sel_share_vlm", "sel_share_ae", "explained_vlm", "explained_ae", "expl_sp_vlm",
                "expl_sp_ae", "mass_out", "mass_feat", "mass_err", "mass_rest", "vlm_direct_qk", "kept", "kept_vlm",
                "wall_s"]
        print(f"===== {run}  ({len(graphs)} graphs)")
        print(tab.groupby("k")[cols].agg(lambda x: f"{np.median(x):.3g} [{np.min(x):.2g},{np.max(x):.2g}]").T
              .to_string())
        print("\nby target (median):\n" + tab.groupby(["k", "target"])[cols[1:12]].median().round(2).to_string())
        print("\nedge checks:\n" + c1.round(3).to_string())
        print("\noutput checks:\n" + c2.round(3).to_string())
        print("\nselected feature |TE| by region (share within k × stream) and explained fraction:\n"
              + r1[["n", "te_share", "explained"]].round(2).to_string())
        print("\nVLM selected |TE| by layer:\n" + r2.xs("pre", level=1).unstack(0).round(3).to_string())
        print("\nQK moves: key groups (share of top |ΔP|):\n" + q1.unstack(0).round(2).to_string())
        print("\nQK moves: AE layer:\n" + q2.unstack(0).round(2).to_string())
        d = defaultdict(list)
        for r in qk_rows:
            d[r["k"]].append(r["qk_frac"])
        print("\ntop VLM features: share of direct effect through AE attention (1 − |D_qkfix|/|D|), median:",
              {k: round(float(np.median(v)), 2) for k, v in d.items()})


if __name__ == "__main__":
    main()
