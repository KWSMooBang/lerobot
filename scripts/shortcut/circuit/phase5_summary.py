"""Summarise feat_edit.py runs (phase 5, T055): success vs. the matching baseline, goals reached, first grasp,
trajectory divergence from the baseline episode with the same init (same seed), and edited-feature statistics.

    python scripts/shortcut/circuit/phase5_summary.py <run dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, wilcoxon


def load(job_dir: Path) -> pd.DataFrame:
    p = job_dir / "episodes.jsonl"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_json(p, lines=True)
    d["ok"] = d.success_new.fillna(False).astype(bool) if (d.condition == "custom").all() else d.success_orig
    return d


def baseline_of(name: str, job: dict[str, Any]) -> str:
    if job.get("condition") == "custom":
        return f"base_t{int(job['tasks'])}"
    return "obj_base" if job.get("suite") == "libero_object" else "c0_base"


def divergence(fa: Path, fb: Path) -> tuple[float, float]:
    """mean ‖Δ eef‖ (cm) over the common prefix, first step with ‖Δ eef‖ > 2 cm (nan if never)."""
    za, zb = np.load(fa), np.load(fb)
    n = min(len(za["eef_pos"]), len(zb["eef_pos"]))
    dd = np.linalg.norm(za["eef_pos"][:n] - zb["eef_pos"][:n], axis=1) * 100
    far = np.nonzero(dd > 2)[0]
    return float(dd.mean()), float(far[0]) if len(far) else np.nan


def main() -> None:
    root = Path(sys.argv[1])
    jobs = {p.parent.name: json.loads(p.read_text()) for p in sorted(root.glob("*/job.json"))}
    data = {n: load(root / n) for n in jobs}
    rows, feat_rows = [], []
    for n, job in jobs.items():
        d = data[n]
        if d.empty:
            continue
        bn = baseline_of(n, job)
        base = data.get(bn, pd.DataFrame())
        if not base.empty:
            base = base[base.task_id.isin(d.task_id.unique())]
        r: dict[str, Any] = dict(job=n, baseline=bn, n=len(d), success=d.ok.mean(), steps=d.n_steps.mean())
        if not base.empty and n != bn:
            r["base_success"] = base.ok.mean()
            r["fisher_p"] = fisher_exact([[d.ok.sum(), (~d.ok).sum()], [base.ok.sum(), (~base.ok).sum()]])[1]
            m = d.merge(base, on=["task_id", "init_idx"], suffixes=("", "_b"))
            div = [divergence(root / n / a.steps_file, root / bn / a.steps_file_b) for _, a in m.iterrows()]
            r["eef_div_cm"] = np.mean([x[0] for x in div])
            r["t_split_median"] = np.nanmedian([x[1] for x in div]) if any(np.isfinite(x[1]) for x in div) else np.nan
            r["frac_split"] = np.mean([np.isfinite(x[1]) for x in div])
        if (d.condition == "custom").all():
            r["grasp"] = d.first_grasp_object.fillna("none").value_counts().to_dict()
            g = pd.DataFrame(list(d.goals_reached)).notna().mean()
            r["goals_reached"] = {k: round(v, 2) for k, v in g.items() if v > 0}
        rows.append(r)
        sp = root / n / "feat_edit_stats.json"
        if sp.exists():
            st = json.loads(sp.read_text())
            for uid, s in st["stats"].items():
                e = st["spec"]["edits"][int(uid)]
                feat_rows.append(dict(job=n, site=e["site"], feature=e["feature"], op=e["op"], value=e.get("value"),
                                      region=e.get("region", "all"), rand=e.get("rand", False),
                                      act_mean=s["act_sum"] / max(s["n_region"], 1),
                                      act_mean_active=s["act_sum"] / max(s["n_active"], 1),
                                      frac_active=s["n_active"] / max(s["n_region"], 1), act_max=s["act_max"],
                                      calls=s["calls"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(root / "summary.csv", index=False)
    # feature direction vs. random direction of the same size, paired by init (same baseline episode)
    pair_rows = []
    for n, job in jobs.items():
        rn = next((m for m in jobs if m != n and jobs[m]["edits"] and all(e.get("rand") for e in jobs[m]["edits"])
                   and [dict(e, rand=False) for e in jobs[m]["edits"]] == [dict(e, rand=False) for e in job["edits"]]
                   and jobs[m]["tasks"] == job["tasks"]), None)
        if not job["edits"] or any(e.get("rand") for e in job["edits"]) or rn is None or data[rn].empty:
            continue
        bn = baseline_of(n, job)
        m = data[n].merge(data[rn], on=["task_id", "init_idx"], suffixes=("", "_r")).merge(
            data[bn][["task_id", "init_idx", "steps_file"]].rename(columns={"steps_file": "steps_file_b"}),
            on=["task_id", "init_idx"])
        df = np.array([divergence(root / n / a.steps_file, root / bn / a.steps_file_b)[0] for _, a in m.iterrows()])
        dr = np.array([divergence(root / rn / a.steps_file_r, root / bn / a.steps_file_b)[0] for _, a in m.iterrows()])
        nz = df != dr
        pair_rows.append(dict(job=n, rand_job=rn, n=len(m), div_feat=df.mean(), div_rand=dr.mean(),
                              ratio=df.mean() / max(dr.mean(), 1e-9), frac_feat_gt_rand=float((df > dr).mean()),
                              wilcoxon_p=wilcoxon(df[nz], dr[nz])[1] if nz.sum() >= 5 else np.nan))
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty:
        pairs.to_csv(root / "feat_vs_rand.csv", index=False)
    ft = pd.DataFrame(feat_rows)
    if not ft.empty:
        ft.to_csv(root / "feature_stats.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(tab.drop(columns=[c for c in ("grasp", "goals_reached") if c in tab]).round(3).to_string(index=False))
    if "grasp" in tab:
        print("\ncustom jobs: first grasp / goals reached")
        for _, r in tab[tab.grasp.notna()].iterrows():
            print(f"  {r.job:24s} grasp {r.grasp}  goals {r.goals_reached}")
    if not pairs.empty:
        print("\nfeature direction vs. random direction (same inits): eef divergence from baseline, cm")
        print(pairs.round(3).to_string(index=False))
    if not ft.empty:
        print("\nedited features (activation on the edit region, over all forward calls):")
        print(ft.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
