"""T076 graph part: attribution graphs (graph_a.py, real-model gradients) for the same post-grasp frame under three
sentences — A (the frame's own trained task), B (the candidate's destination source) and C (the candidate) — with one
target per (frame, candidate): J = −⟨v[:, :7], U⟩, U = unit(a_B − a_A) from the open-loop run (+ = the chunk moves
from A's plan toward B's plan). The graphs are then compared:

  follow_k0   (J_C − J_A) / (J_B − J_A) at the first denoising step (the run1 'follow' is on final actions)
  cells       basis-free site totals per (stream, layer, region): Σ every active feature + the error (site_region in
              the graph json); Δ_C = cell_C − cell_A, Δ_B = cell_B − cell_A. Per block (VLM text, VLM agentview, VLM
              wrist, AE): share of |Δ| and cos(Δ_C, Δ_B) — where C's graph changes like B's and where it does not
  ae_feat     AE feature nodes (reliable basis, T050–T053): cos(ΔTE_C, ΔTE_B) over the union of selected nodes
  words       input-token nodes: the destination words' TE under B and C

Usage:
  python phase16_graphs.py prep --run <phase16 run dir> --out <graph dir>      → wire.csv, axes.npz, plan.csv
  (graph_a.py --wire <graph dir>/wire.csv --wire-axes <graph dir>/axes.npz --targets axis --tc-device cpu ...)
  python phase16_graphs.py summarize --run <phase16 run dir> --out <graph dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# (family, frame task, candidates): the frame task is A; candidates whose object is A's object
PLAN = [
    ("cheese", "G7", ["g10", "g16", "g26", "g27", "g25"]),
    ("wine_cab", "G3", ["g08", "g15", "g14", "g17"]),
    ("wine_rack", "G10", ["g08", "g14"]),
    ("bowl", "G2", ["g09", "g11"]),
]
INITS = {"cheese": [0, 1], "wine_cab": [0, 1], "wine_rack": [0, 1], "bowl": [0, 1]}
CALL_OFFSET = 1  # grasp call + 1


def prep(run: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((run / "frames.json").read_text())
    acts = np.load(run / "actions.npz")
    goal = json.loads((run / "run.json").read_text())["goal"]
    roles = pd.read_csv("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition/9_composition_traits/roles.csv"
                        ).set_index("cand")
    rows, axes, plan = [], {}, []
    oid = 0
    for fam, task, cl in PLAN:
        fr_t = [f for f in frames if f["part"] == "d2tr" and f["task"] == task]
        first_call = {}
        for f in fr_t:
            first_call[f["init"]] = min(first_call.get(f["init"], 99), f["call"])
        for init in INITS[fam]:
            f = next(f for f in fr_t if f["init"] == init and f["call"] == first_call[init] + CALL_OFFSET - 1)
            a = acts[f"f{f['fid']}"]  # (10 + n_cands, 50, 7)
            names = [c["cand"] for c in f["cands"]]
            tA = int(task[1:])
            for c in cl:
                B = [int(float(x)) for x in str(roles.loc[c, "B_tasks"]).split(";")]
                aA = a[tA - 1]
                aB = np.mean([a[b - 1] for b in B], axis=0)
                U = aB - aA
                U = U / np.linalg.norm(U)
                for role, instr in (("A", goal[str(tA)]), ("B", goal[str(B[0])] if len(B) == 1 else None),
                                    ("C", str(roles.loc[c, "instruction"]))):
                    if role == "B" and instr is None:  # several B tasks: one graph per B task
                        for b in B:
                            rows.append(dict(obs=oid, file=f["file"], call=f["call"], instr=goal[str(b)],
                                             label=f"{fam}|{c}|B{b}|i{init}", noise_key=f["fid"]))
                            axes[f"o{oid}"] = U.astype(np.float32)
                            plan.append(dict(obs=oid, fam=fam, task=task, init=init, call=f["call"], fid=f["fid"],
                                             cand=c, role="B", btask=b, instr=goal[str(b)]))
                            oid += 1
                        continue
                    rows.append(dict(obs=oid, file=f["file"], call=f["call"], instr=instr,
                                     label=f"{fam}|{c}|{role}|i{init}", noise_key=f["fid"]))
                    axes[f"o{oid}"] = U.astype(np.float32)
                    plan.append(dict(obs=oid, fam=fam, task=task, init=init, call=f["call"], fid=f["fid"], cand=c,
                                     role=role, btask=B[0] if role == "B" else None, instr=instr))
                    oid += 1
                assert c in names
    pd.DataFrame(rows).to_csv(out / "wire.csv", index=False)
    np.savez(out / "axes.npz", **axes)
    pd.DataFrame(plan).to_csv(out / "plan.csv", index=False)
    print(f"{oid} graphs over {len({(p['fam'], p['init']) for p in plan})} frames")


BLOCKS = {"VLM text": ("pre", "text"), "VLM agentview": ("pre", "cam1"), "VLM wrist": ("pre", "cam2"),
          "AE": ("suf", "act")}


def cells_of(g: dict) -> pd.Series:
    sr = pd.DataFrame(g["site_region"])
    sr = sr[sr.group != "cam3"]
    sr["te"] = sr.te_feat + sr.te_err
    return sr.set_index(["stream", "layer", "group"]).te


def summarize(run: Path, out: Path) -> None:
    plan = pd.read_csv(out / "plan.csv")
    gdir = out / "graphs"
    G = {}
    for r in plan.itertuples():
        f = gdir / f"o{r.obs}_k0_axis.json"
        if f.exists():
            G[r.obs] = json.loads(f.read_text())
    rows, cell_rows, word_rows = [], [], []
    for (fam, init, cand), g in plan.groupby(["fam", "init", "cand"]):
        ids: dict[str, list[int]] = {}
        for r in g.itertuples():
            ids.setdefault(r.role, []).append(int(r.obs))
        if not all(o in G for o in g.obs):
            continue
        J = {role: np.mean([G[o]["info"]["J"] for o in ids[role]]) for role in ("A", "B", "C")}
        cell = {role: pd.concat([cells_of(G[o]) for o in ids[role]], axis=1).mean(1) for role in ("A", "B", "C")}
        dC, dB = (cell["C"] - cell["A"]), (cell["B"] - cell["A"])
        row = dict(fam=fam, init=init, cand=cand, J_A=J["A"], J_B=J["B"], J_C=J["C"],
                   follow_k0=(J["C"] - J["A"]) / (J["B"] - J["A"]) if abs(J["B"] - J["A"]) > 1e-9 else np.nan,
                   cos_cells=float(dC @ dB / max(np.linalg.norm(dC) * np.linalg.norm(dB), 1e-12)),
                   ratio_cells=float(np.linalg.norm(dC) / max(np.linalg.norm(dB), 1e-12)))
        for bname, (st, grp) in BLOCKS.items():
            m = (dC.index.get_level_values(0) == st) & (dC.index.get_level_values(2) == grp)
            c_, b_ = dC[m], dB[m]
            row[f"share_B|{bname}"] = float(b_.abs().sum() / dB.abs().sum())
            row[f"share_C|{bname}"] = float(c_.abs().sum() / max(dC.abs().sum(), 1e-12))
            row[f"cos|{bname}"] = float(c_ @ b_ / max(np.linalg.norm(c_) * np.linalg.norm(b_), 1e-12))
            row[f"ratio|{bname}"] = float(np.linalg.norm(c_) / max(np.linalg.norm(b_), 1e-12))
            row[f"net_B|{bname}"] = float(b_.sum())
            row[f"net_C|{bname}"] = float(c_.sum())
        for (st, L, grp), v in dB.items():
            cell_rows.append(dict(fam=fam, init=init, cand=cand, stream=st, layer=L, group=grp, dB=v, dC=dC[(st, L, grp)]))

        # AE feature nodes
        def node_te(o: int, stream: str) -> pd.Series:
            nd = pd.DataFrame(G[o]["nodes"])
            nd = nd[(nd.kind == "feat") & (nd.stream == stream)]
            return nd.set_index(["layer", "feature", "group"]).te

        for st, nm in (("suf", "ae"), ("pre", "vlm")):
            tA = pd.concat([node_te(o, st) for o in ids["A"]], axis=1).mean(1)
            tB = pd.concat([node_te(o, st) for o in ids["B"]], axis=1).mean(1)
            tC = pd.concat([node_te(o, st) for o in ids["C"]], axis=1).mean(1)
            u = tA.index.union(tB.index).union(tC.index)
            a_, b_, c_ = tA.reindex(u).fillna(0), tB.reindex(u).fillna(0), tC.reindex(u).fillna(0)
            db_, dc_ = b_ - a_, c_ - a_
            row[f"{nm}_feat_cos"] = float(dc_ @ db_ / max(np.linalg.norm(dc_) * np.linalg.norm(db_), 1e-12))
            row[f"{nm}_feat_ratio"] = float(np.linalg.norm(dc_) / max(np.linalg.norm(db_), 1e-12))
            # overlap of the top-50 |TE| nodes of C with those of A / B
            topn = lambda s: set(s.abs().sort_values(ascending=False).index[:50])  # noqa: E731
            row[f"{nm}_top50_CB"] = len(topn(tC) & topn(tB)) / 50
            row[f"{nm}_top50_CA"] = len(topn(tC) & topn(tA)) / 50
            row[f"{nm}_top50_BA"] = len(topn(tB) & topn(tA)) / 50
        # input words
        for role in ("A", "B", "C"):
            for o in ids[role]:
                nd = pd.DataFrame(G[o]["nodes"])
                w = nd[(nd.kind == "in") & nd.label.str.startswith("'")]
                for q in w.itertuples():
                    word_rows.append(dict(fam=fam, init=init, cand=cand, role=role, label=q.label, te=q.te))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "compare.csv", index=False)
    pd.DataFrame(cell_rows).to_csv(out / "cells.csv", index=False)
    pd.DataFrame(word_rows).to_csv(out / "words.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["fam", "init", "cand", "J_A", "J_B", "J_C", "follow_k0", "cos_cells", "ratio_cells"] + \
        [f"cos|{b}" for b in BLOCKS] + [f"ratio|{b}" for b in BLOCKS] + ["ae_feat_cos", "ae_feat_ratio"]
    print(df[cols].round(2).to_string())

    # per (family, candidate): pooled over frames, by block × layer band
    c = pd.DataFrame(cell_rows)
    c["band"] = pd.cut(c.layer, [-1, 3, 7, 11, 17], labels=["0-3", "4-7", "8-11", "12-17"])
    c["block"] = c.stream.map({"pre": "VLM ", "suf": "AE "}) + c.group.map(
        {"text": "text", "cam1": "agentview", "cam2": "wrist", "act": "act"})

    def cs(g: pd.DataFrame) -> pd.Series:
        den = np.sqrt((g.dC**2).sum() * (g.dB**2).sum())
        return pd.Series(dict(cos=float(g.dC @ g.dB / den) if den > 0 else np.nan,
                              ratio=float(np.sqrt((g.dC**2).sum() / max((g.dB**2).sum(), 1e-24))),
                              massB=float(g.dB.abs().sum())))

    band = c.groupby(["fam", "cand", "block", "band"], observed=True).apply(cs, include_groups=False).reset_index()
    band.to_csv(out / "bands.csv", index=False)
    blk = c.groupby(["fam", "cand", "block"], observed=True).apply(cs, include_groups=False).reset_index()
    tot = c.groupby(["fam", "cand"]).apply(cs, include_groups=False).reset_index().assign(block="all")
    blk = pd.concat([blk, tot])
    blk.to_csv(out / "blocks.csv", index=False)
    fc = df.groupby(["fam", "cand"]).agg(follow_k0=("follow_k0", "mean"), ae_feat_cos=("ae_feat_cos", "mean"),
                                         ae_top50_CB=("ae_top50_CB", "mean"), ae_top50_CA=("ae_top50_CA", "mean"),
                                         vlm_feat_cos=("vlm_feat_cos", "mean")).reset_index()
    piv = blk.pivot_table(index=["fam", "cand"], columns="block", values="cos").reset_index()
    print(fc.merge(piv, on=["fam", "cand"]).round(2).to_string())
    print(band.pivot_table(index=["block", "band"], columns=["fam", "cand"], values="cos", observed=True)
          .round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prep", "summarize"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    (prep if args.mode == "prep" else summarize)(Path(args.run), Path(args.out))


if __name__ == "__main__":
    main()
