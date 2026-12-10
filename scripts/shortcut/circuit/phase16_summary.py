"""T076 summary of phase16_compose.py: one row per candidate, open-loop measures next to closed-loop outcomes.

Closed-loop references:
  cand31 (A100, 2026-11-12, C from the start): new / 10, object grasped first (events_Goal.csv)
  T043 (pi05lib, switch the sentence at the grasp): A→C and A→B new / 10 (A = the object's trained task; wine: a3 / a10)
Usage: python phase16_summary.py --run <phase16 run dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COMP = Path("/outputs/VLA-shortcut-exps/experiments/libero_goal_composition")
# T043 results.tsv (EXPERIMENTS.md): candidate -> {A task: (A→C, A→B)}
T043 = {"g08": {3: (9, 9), 10: (1, 9)}, "g09": {2: (0, 0)}, "g10": {7: (5, 10)}, "g14": {3: (2, 7), 10: (0, 0)},
        "g15": {3: (3, 5), 10: (0, 0)}, "g16": {7: (10, 9.5)}, "g26": {7: (5, 5)}, "g27": {7: (0, 0)}}
OBJ_NAME = {"bowl": "akita_black_bowl_1", "wine bottle": "wine_bottle_1", "cream cheese": "cream_cheese_1",
            "plate": "plate_1"}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 4:
        return float("nan")
    return float(np.corrcoef(a.argsort().argsort(), b.argsort().argsort())[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    d = pd.read_csv(run / "rows.csv")
    roles = pd.read_csv(COMP / "9_composition_traits/roles.csv").set_index("cand")
    ev = pd.read_csv(COMP / "8_phase_traj/events/events_Goal.csv")
    from phase16_compose import sentence_object

    # ---- closed-loop per candidate
    cl = []
    for c, r in roles.iterrows():
        X = sentence_object(str(r.instruction))
        e = ev[(ev.group == "cand") & (ev.task == c)]
        g1 = e.grasp_obj.fillna("").astype(str).str.split(";").str[0]
        cl.append(dict(cand=c, type=r.type, new10=int(r.new_of_10), success=int(r.success_ge3), excluded=int(r.excluded),
                       infeasible=int(r.infeasible_flag), obj=X,
                       obj_first=float((g1 == OBJ_NAME[X]).mean()) if X else np.nan))
    cl = pd.DataFrame(cl).set_index("cand")

    # ---- D1 (call 0)
    d1 = d[d.part == "d1"]
    agg1 = d1.groupby("cand").agg(d1_rel=("rel", "median"), d1_follow=("follow", "median"),
                                  d1_rel_src=("rel_src", "median"), d1_path_img=("path_img", "median"),
                                  d1_path_txt=("path_txt", "median"),
                                  d1_near_base=("nearest", lambda s: float((s == d1.loc[s.index, "ref"]).mean())),
                                  d1_nearest=("nearest", lambda s: int(s.mode().iloc[0])))
    # ---- D2 on trained frames (A→C analog), first post-grasp frame per episode and all
    d2 = d[d.part == "d2tr"].copy()
    d2["off"] = d2.call - d2.groupby(["task", "init"]).call.transform("min")
    d2["A"] = d2.ref.astype(int)
    g = d2[d2.off == 0].groupby(["cand", "A"])
    agg2 = g.agg(d2_follow=("follow", "median"), d2_cos=("cos_follow", "median"), d2_rel=("rel", "median"),
                 d2_rel_src=("rel_src", "median"), d2_code_src=("code_src", "median"),
                 d2_code_C=("code_C", "median"), d2_path_img=("path_img", "median"), d2_path_txt=("path_txt", "median"),
                 d2_path_w=("path_cam2_L12-14", "median"), d2_wcos=("write_cos_cam2_L12-14", "median"),
                 d2_wratio=("write_ratio_cam2_L12-14", "median"), d2_wcos_img=("write_cos_img_L9-17", "median"),
                 d2_wratio_img=("write_ratio_img_L9-17", "median"),
                 d2_near_src=("nearest", lambda s: float(s.astype(str).isin(
                     [x for v in d2.loc[s.index, "src"].astype(str) for x in v.split(";")]).mean())),
                 d2_nearest=("nearest", lambda s: int(s.mode().iloc[0])), n=("follow", "size")).reset_index()
    later = d2.groupby(["cand", "A", "off"]).follow.median().unstack("off")
    later.columns = [f"d2_follow_off{c}" for c in later.columns]
    agg2 = agg2.merge(later.reset_index(), on=["cand", "A"], how="left")
    # ---- D2 on the candidate's own episodes: split by outcome
    d3 = d[d.part == "d2own"].copy()
    d3["off"] = d3.call - d3.groupby(["task", "init"]).call.transform("min")
    d3["outcome"] = np.where(d3.judge == "new", "new", "other")
    agg3 = d3[d3.off == 0].groupby(["cand", "outcome"]).follow.median().unstack("outcome")
    agg3.columns = [f"own_follow_{c}" for c in agg3.columns]

    # ---- T043 join (per candidate × A)
    t43 = [dict(cand=c, A=a, AC=v[0], AB=v[1]) for c, m in T043.items() for a, v in m.items()]
    agg2 = agg2.merge(pd.DataFrame(t43), on=["cand", "A"], how="left")
    agg2 = agg2.merge(cl.reset_index(), on="cand", how="left")
    tab = cl.join(agg1, how="left").join(agg3, how="left")
    tab.to_csv(run / "per_candidate.csv")
    agg2.to_csv(run / "per_candidate_A.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    print("== per candidate (closed loop + D1 + own-episode D2)")
    print(tab.round(2).to_string())
    print("\n== D2 on trained post-grasp frames (A = frame task)")
    cols = ["cand", "A", "new10", "AC", "AB", "d2_follow", "d2_follow_off1", "d2_follow_off3", "d2_cos", "d2_rel",
            "d2_rel_src", "d2_code_src", "d2_code_C", "d2_path_img", "d2_path_txt", "d2_wcos", "d2_wratio",
            "d2_near_src", "d2_nearest", "n"]
    print(agg2[[c for c in cols if c in agg2]].round(2).to_string())

    # ---- correlations across candidates
    out = {}
    m = agg2[agg2.AC.notna()]
    for k in ("d2_follow", "d2_cos", "d2_code_src", "d2_code_C", "d2_wcos", "d2_wratio", "d2_rel"):
        out[f"T043 A→C vs {k}"] = spearman(m[k].to_numpy(float), m.AC.to_numpy(float))
        out[f"T043 A→B vs {k}"] = spearman(m[k].to_numpy(float), m.AB.to_numpy(float))
    main_ = agg2.groupby("cand").agg(d2_follow=("d2_follow", "max"), d2_code_src=("d2_code_src", "max"),
                                     d2_wcos=("d2_wcos", "max")).join(cl)
    main_ = main_[main_.excluded == 0]
    for k in ("d2_follow", "d2_code_src", "d2_wcos"):
        out[f"cand31 new vs {k} (max over A)"] = spearman(main_[k].to_numpy(float), main_.new10.to_numpy(float))
    t1 = tab[(tab.excluded == 0) & tab.d1_follow.notna()]
    out["cand31 obj_first vs d1_follow"] = spearman(t1.d1_follow.to_numpy(float), t1.obj_first.to_numpy(float))
    out["cand31 new vs d1_follow"] = spearman(t1.d1_follow.to_numpy(float), t1.new10.to_numpy(float))
    t2 = tab[(tab.excluded == 0)]
    out["cand31 new vs d1_rel"] = spearman(t2.d1_rel.to_numpy(float), t2.new10.to_numpy(float))
    print("\n== Spearman")
    for k, v in out.items():
        print(f"{k:45s} {v:+.2f}")
    (run / "summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
