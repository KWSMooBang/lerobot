"""Summarise the activation-patching runs (phase 6, T056): per job, how often the robot reaches the target goal
(its own instruction) vs. the source goal (the swapped word), where it carries the object, and how far it moves
from the unpatched baseline with the same init.

    python scripts/shortcut/circuit/phase6_summary.py <run dir> [--pair 1:8 ...]

A job on task t whose patch swaps t's goal word for the word of task s (default pairs 1<->8: stove / plate) counts
`target` = goal t reached, `source` = goal s reached. `redirect` = source rate rescaled between the unpatched
baseline (0) and the full prompt swap (1). Placement points are the mean end-effector position at the moment a
goal first holds, over every episode of the run that reaches it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from phase5_summary import divergence, load


def steps(root: Path, job: str, f: str) -> Any:
    return np.load(root / job / f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--pair", action="append", default=None, help="target:source task ids (default 1:8 and 8:1)")
    ap.add_argument("--obj", default="akita_black_bowl_1")
    a = ap.parse_args()
    root = Path(a.root)
    src_of = dict(tuple(int(x) for x in p.split(":")) for p in (a.pair or ["1:8", "8:1"]))
    jobs = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/job.json"))}
    data = {n: load(root / n) for n in jobs}
    data = {n: d for n, d in data.items() if not d.empty}

    # placement points: eef position when each goal first holds
    pts: dict[str, list] = {}
    for n, d in data.items():
        for _, e in d.iterrows():
            z = steps(root, n, e.steps_file)
            names = list(z["goal_track_names"])
            for g in (f"t{t}" for t in src_of):
                if g in names and z["goal_track"][:, names.index(g)].any():
                    pts.setdefault(g, []).append(z["eef_pos"][np.argmax(z["goal_track"][:, names.index(g)])])
    place = {g: np.mean(v, 0) for g, v in pts.items()}

    rows = []
    for n, job in jobs.items():
        if n not in data:
            continue
        d, t = data[n], int(job["tasks"])
        s = src_of[t]
        gt, gs = f"t{t}", f"t{s}"
        reached = pd.DataFrame(list(d.goals_reached)).notna()
        r: dict[str, Any] = dict(job=n, task=t, n=len(d), target=reached[gt].mean(), source=reached[gs].mean(),
                                 other=(reached.drop(columns=[gt, gs]).any(axis=1) & ~reached[gt] & ~reached[gs]).mean(),
                                 grasp_obj=(d.first_grasp_object == a.obj).mean())
        held_t, held_s, closer = [], [], []
        for _, e in d.iterrows():
            z = steps(root, n, e.steps_file)
            h = z["grasped"] == a.obj
            if not h.any():
                continue
            p = z["eef_pos"][h]
            dt = np.linalg.norm(p - place[gt], axis=1).min() * 100
            ds = np.linalg.norm(p - place[gs], axis=1).min() * 100
            held_t.append(dt)
            held_s.append(ds)
            closer.append(ds < dt)
        r["held_min_d_target_cm"] = np.mean(held_t) if held_t else np.nan
        r["held_min_d_source_cm"] = np.mean(held_s) if held_s else np.nan
        r["closer_to_source"] = np.mean(closer) if closer else np.nan
        bn = f"base_t{t}"
        if n != bn and bn in data:
            m = d.merge(data[bn], on=["task_id", "init_idx"], suffixes=("", "_b"))
            r["eef_div_cm"] = np.mean([divergence(root / n / e.steps_file, root / bn / e.steps_file_b)[0]
                                       for _, e in m.iterrows()])
        sp = root / n / "patch_stats.json"
        if sp.exists():
            st = json.loads(sp.read_text())["stats"]
            r["patch_diff_norm"] = "; ".join(f"{k}: {v.get('diff_norm', v.get('delta_norm', 0)) / max(v['n_pos'], 1):.1f}"
                                             for k, v in st.items() if k != "swap")
            feat = [v for k, v in st.items() if "feat" in k]
            if feat:  # transcoder-feature patches (T057): per site and call
                r["feats_differing"] = np.mean([v["n_diff_feats"] / v["calls"] for v in feat])
                r["feats_patched"] = np.mean([v["n_chosen"] / v["calls"] for v in feat])
                r["share_of_feat_delta"] = np.mean([v["captured"] / v["n_pos"] for v in feat])
        rows.append(r)
    tab = pd.DataFrame(rows)
    for t in tab.task.unique():
        b = tab[(tab.task == t) & (tab.job == f"base_t{t}")].source
        f = tab[(tab.task == t) & (tab.job == f"full_t{t}")].source
        if len(b) and len(f) and float(f.iloc[0]) > float(b.iloc[0]):
            sel = tab.task == t
            tab.loc[sel, "redirect"] = (tab.loc[sel, "source"] - float(b.iloc[0])) / (float(f.iloc[0]) - float(b.iloc[0]))
    tab.to_csv(root / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print("placement points (m):", {g: np.round(v, 3).tolist() for g, v in place.items()},
          {g: len(v) for g, v in pts.items()})
    print(tab.drop(columns=[c for c in ("patch_diff_norm",) if c in tab]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
