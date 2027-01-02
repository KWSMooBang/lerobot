"""Score kvpsg_check.py output: python kvpsg_tab.py <dir> [labels.csv]. Writes t_*.csv, prints the tables.
r_psg = <a - a_base, a_psg - a_base> / |a_psg - a_base|^2; rel = |a - a_psg| / |a_base - a_psg|; (b) also r against
vlin_g at the same g. Each on the first 5 actions and the full chunk (7 dims). Medians by subset x phase."""

import csv
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 260)
warnings.simplefilter("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)
O = Path(sys.argv[1])
A = dict(np.load(O / "actions.npz"))
F = pd.read_csv(O / "frames.csv")
F["grp"] = F.subset.replace({"PSG_in": "PSG_in", "PSG_out": "PSG_out"})
conds = [k for k in A if k not in ("visprobe",)]


def proj(a, ref, tgt, n):
    x, r, t = a[:, :n].reshape(len(a), -1), ref[:, :n].reshape(len(a), -1), tgt[:, :n].reshape(len(a), -1)
    d = t - r
    den = (d * d).sum(1)
    rr = ((x - r) * d).sum(1) / np.where(den > 0, den, np.nan)
    rel = np.linalg.norm(x - t, axis=1) / np.where(den > 0, np.sqrt(den), np.nan)
    return rr, rel


rows = []
for n, tag in ((5, "a5"), (50, "full")):
    for c in conds:
        r, rel = proj(A[c], A["base"], A["psg"], n)
        F[f"r_{tag}_{c}"] = r
        F[f"rel_{tag}_{c}"] = rel
    for g in (1, 2, 5):
        r, rel = proj(A[f"b_full_KV_g{g}"], A["base"], A[f"vlin_g{g}"], n)
        F[f"rlin_{tag}_b_full_KV_g{g}"] = r
        F[f"rellin_{tag}_b_full_KV_g{g}"] = rel
    # GUARD: how far each condition moves from base, relative to psg's move
    for c in conds:
        F[f"mv_{tag}_{c}"] = (np.linalg.norm((A[c] - A["base"])[:, :n].reshape(len(F), -1), axis=1)
                              / np.linalg.norm((A["psg"] - A["base"])[:, :n].reshape(len(F), -1), axis=1))
t0 = F[F.phase == "t0"]
psg_io = t0[t0.subset.isin(["PSG_in", "PSG_out"])]
guard = t0[t0.subset == "GUARD"]
out = []
for c in conds:
    out.append({"cond": c,
                "r_a5_PSGio": psg_io[f"r_a5_{c}"].median(), "r_full_PSGio": psg_io[f"r_full_{c}"].median(),
                "r_a5_PSG_in": t0[t0.subset == "PSG_in"][f"r_a5_{c}"].median(),
                "r_a5_PSG_out": t0[t0.subset == "PSG_out"][f"r_a5_{c}"].median(),
                "r_a5_VG_sel": t0[t0.subset == "VG_sel"][f"r_a5_{c}"].median(),
                "rel_a5_PSGio": psg_io[f"rel_a5_{c}"].median(),
                "mv_a5_GUARD": guard[f"mv_a5_{c}"].median(), "mv_full_GUARD": guard[f"mv_full_{c}"].median(),
                "onorm": t0[f"on_{c}"].median()})
T = pd.DataFrame(out).set_index("cond")
T.to_csv(O / "t_main_t0.csv")
print("== t=0 frames: medians (PSGio = PSG_in + PSG_out; mv = |a - base| / |psg - base| on GUARD)")
print(T.round(3).to_string())
B = pd.DataFrame([{"g": g, **{f"{k}_{tag}": F[F.phase == "t0"][f"{k}_{tag}_b_full_KV_g{g}"].median()
                              for k in ("rlin", "rellin") for tag in ("a5", "full")},
                   "r_psg_a5": psg_io[f"r_a5_b_full_KV_g{g}"].median(),
                   "r_psg_a5_vlin": psg_io[f"r_a5_vlin_g{g}"].median()} for g in (1, 2, 5)]).set_index("g")
B.to_csv(O / "t_b_linearity_t0.csv")
print("\n== (b) full-read KV edit vs vlin_g (t=0, all subsets; rlin = r against vlin_g; PSGio r_psg for both)")
print(B.round(3).to_string())
key = ["base", "kow_vg", "ko_wall", "vlin_g1", "vlin_g2", "vlin_g5", "b_full_KV_g1", "b_full_KV_g2", "b_full_KV_g5"]
key += sorted(T.r_a5_PSGio.drop(key + ["psg"], errors="ignore").nlargest(6).index)
S = F.groupby(["phase", "subset"])[[f"r_a5_{c}" for c in key]].median()
S.columns = [c[5:] for c in S.columns]
S.to_csv(O / "t_subset_phase_r_a5.csv")
print("\n== r_psg (first 5 actions) medians by phase x subset (best (a) conditions by PSGio)")
print(S.round(2).to_string())
print("\nn frames:", F.groupby(["phase", "subset"]).size().to_dict())
if len(sys.argv) > 2:  # wrist F vs t=0 visibility labels
    lab = {(r["block"], int(r["task"]), int(r["init"])): int(r["visible"]) for r in csv.DictReader(open(sys.argv[2]))}
    t0 = t0.copy()
    t0["vis"] = [lab.get((b, t, i), -1) for b, t, i in zip(t0.block, t0.task, t0.init)]
    t0 = t0[t0.vis >= 0]

    def auc(x, y):
        pos, neg = x[y == 1], x[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return np.nan
        r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
        return (r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

    a_all = auc(t0.wristF.values, t0.vis.values)
    per = [(auc(g.wristF.values, g.vis.values), len(g)) for _, g in t0.groupby(["block", "task"])]
    per = [(x, n) for x, n in per if not np.isnan(x)]
    wa = sum(x * n for x, n in per) / sum(n for _, n in per) if per else np.nan
    print(f"\n== wrist F vs visibility: n={len(t0)} AUC overall {a_all:.3f}, within-task (n-weighted over {len(per)} "
          f"mixed tasks) {wa:.3f}")
    pd.DataFrame([{"auc_overall": a_all, "auc_within_task": wa, "n_tasks_mixed": len(per), "n": len(t0)}]).to_csv(
        O / "t_vis_auc.csv")
