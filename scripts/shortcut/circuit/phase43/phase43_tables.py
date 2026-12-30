"""T105 (phase 43) report tables from the finished runs (PROTOCOL.md §3; README numbers come from here).

  python phase43_tables.py            # -> <OUT>/tables.md, <OUT>/stats/res_curves.csv, <OUT>/stats/vlb_balanced.csv

1. Per benchmark and set: every condition's B rate [95% CI], normalized effect [CI], A and none rates, and the paired
   difference vs base_B with its Holm p (phase43_stats rates.csv / comparisons.csv; VLABench in scene units).
2. VLABench task-balanced average (PROTOCOL §2: per-task results and the task-balanced mean): mean over the six
   tasks of each task's pair mean; CI from a stratified two-level bootstrap (scenes resampled within each task, then
   episodes), 10,000 draws, seed 105.
3. Visual route ("화면 정보 third → 손목"): LIBERO closed-loop first-grasp rates (stats/vis_libero, phase43_stats on
   vis_episodes.csv: B = first grasp of the object the twin agentview shows at the instructed object's place) and the
   CALVIN / VLABench open-loop projections (vis_open/<bench>_stats.json, phase43_vis_open.py stats).
4. Secondary comparisons (README marks them as such): E3 conditions against the condition with the same action-expert
   read set (frz_* read only the wrist K/V from B -> vs kv_cam2; frzT_* / openT_* read the image K/V from B and
   the text K/V from A -> vs kv_img; PROTOCOL §4 fixes these read sets but names base_B as the only reference),
   plus two contrasts chosen after the main results (탐색): nec_cam1 − kv_cam2 (they differ only in the text K/V,
   B vs A) and rs_cam2 − nec_cam2 (the wrist K/V from C vs from A). Paired two-level bootstrap CI, Wilcoxon on unit
   means, Holm within each (benchmark, set) over these rows; VLABench also pooled over tasks (set 'all').
5. Residual curves (E3r): main split (init/trial 10–19) and held-out (20–29) B rates of the pairs the ℓs rule used
   (pooled over sets, as res-ho-plan), with CIs and the ratio to res_instr_s0_e17 (ratio CI from the same draws,
   units resampled jointly across conditions). VLABench physics-error episodes are left out (as the evaluator).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase43_stats import SEED, _resampled, _unit_index, boot_diff, holm, pair_matrix, unit_of, wilcoxon_p  # noqa: E402

OUT = Path("/outputs/VLA-MI/circuit_tracing/phase43_paper")
STATS = OUT / "stats"
DRAWS = 10000
BENCH_UNIT = {"libero": "pair", "calvin": "pair", "vlabench": "scene"}
FAMILY_ORDER = ["E0", "E1", "E1b", "E2", "E3", "E3r", "E4"]
REGION_NOTE = {
    "libero": "cam1 = agentview (third), cam2 = wrist.",
    "calvin": "cam1 = static (third), cam2 = gripper (wrist).",
    "vlabench": "condition names keep LIBERO's roles (phase43_paper._vlb_region): cam2 = wrist (VLABench cam3), "
                "cam1 = third = front + side (VLABench cam1 + cam2); kv_front / kv_side = front / side alone.",
}


def _km(d: pd.DataFrame, cond: str, pairs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    sub = d[d.cond == cond]
    g = sub.assign(b=(sub.cls == "B").astype(float)).groupby("pair").b
    k, n = g.sum(), g.size()
    missing = sorted(set(pairs) - set(k.index))
    assert not missing, f"{cond}: no episodes for {missing[:3]}"
    return k.loc[pairs].to_numpy(), n.loc[pairs].to_numpy()


def res_curves(bench: str, ho: bool) -> pd.DataFrame:
    """B rate [CI] and ratio to s0_e17 [CI] of every condition in the res plan's pair set."""
    from phase43_paper import RES_HO, _episodes

    plan = json.loads((RES_HO / f"{bench}_plan.json").read_text())
    df = _episodes(bench, ho=ho)
    pairs = sorted(plan["pairs"])
    conds = plan["conds"] if ho else [c for c in df.cond.unique() if c.startswith("res_instr_")] + ["base_B"]
    conds = sorted(set(conds), key=lambda c: (c != "base_B", c))
    unit = BENCH_UNIT[bench]
    u = _unit_index(pairs, unit)
    rng = np.random.default_rng(SEED)
    pick = u[rng.integers(0, len(u), (DRAWS, len(u)))]
    est, boot = {}, {}
    for c in conds:
        k, n = _km(df, c, pairs)
        est[c] = float(np.mean(k / n))
        boot[c] = _resampled(k, n, pick, rng)
    ref, bref = est["res_instr_s0_e17"], boot["res_instr_s0_e17"]
    rows = []
    for c in conds:
        ratio = np.where(bref > 0, boot[c] / np.where(bref > 0, bref, 1), np.nan)
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        rlo, rhi = np.nanpercentile(ratio, [2.5, 97.5])
        rows.append(dict(bench=bench, split="heldout" if ho else "main", cond=c, pairs=len(pairs), units=len(u),
                         B=est[c], B_lo=lo, B_hi=hi, ratio=est[c] / ref if ref > 0 else np.nan, ratio_lo=rlo,
                         ratio_hi=rhi, ell_s=plan["ell_s"]))
    return pd.DataFrame(rows)


def vlb_balanced() -> pd.DataFrame:
    """Task-balanced mean over the VLABench tasks per condition, stratified scene bootstrap."""
    df = pd.read_csv(OUT / "vlabench_episodes.csv")
    df = df[~(df.error.notna() & (df.error.astype(str).str.len() > 0))]
    rng = np.random.default_rng(SEED)
    rows = []
    for c in sorted(df.cond.unique()):
        d = df[df.cond == c]
        tasks = sorted(d.set.unique())
        est_t, boot_t = [], []
        for t in tasks:
            dt = d[d.set == t]
            pairs = sorted(dt.pair.unique())
            k, n = _km(dt, c, pairs)
            u = _unit_index(pairs, "scene")
            est_t.append(float(np.mean(k / n)))
            boot_t.append(_resampled(k, n, u[rng.integers(0, len(u), (DRAWS, len(u)))], rng))
        out = np.mean(boot_t, axis=0)
        lo, hi = np.percentile(out, [2.5, 97.5])
        rows.append(dict(cond=c, tasks=len(tasks), pairs=d.pair.nunique(),
                         scenes=len({unit_of(p, "scene") for p in d.pair.unique()}), B=float(np.mean(est_t)),
                         B_lo=lo, B_hi=hi))
    return pd.DataFrame(rows)


SECONDARY = ([(c, "kv_cam2", "E3 read set") for c in ("frz_WA", "frz_WT", "frz_AT")]
             + [(f"{k}_img_{w}", "kv_img", "E3 read set") for k in ("frzT", "openT")
                for w in ("L0-3", "L4-7", "L8-11", "L12-17")]
             + [("nec_cam1", "kv_cam2", "탐색: text K/V B vs A"), ("rs_cam2", "nec_cam2", "탐색: wrist C vs A")])


def secondary(bench: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / f"{bench}_episodes.csv")
    if "error" in df:
        df = df[~(df.error.notna() & (df.error.astype(str).str.len() > 0))]
    unit = BENCH_UNIT[bench]
    rng = np.random.default_rng(SEED)
    rows = []
    sets = [(st, df[df.set == st]) for st in sorted(df.set.unique())]
    if bench == "vlabench":  # also pooled over the six tasks (pair mean, scene bootstrap): per-task Wilcoxon has 3–5 scenes
        sets.append(("all", df))
    for st, d in sets:
        for c1, c2, why in SECONDARY:
            m1, m2 = pair_matrix(d, c1, "B"), pair_matrix(d, c2, "B")
            if not (set(m1) & set(m2)):
                continue
            est, lo, hi, n = boot_diff(m1, m2, DRAWS, rng, unit)
            rows.append(dict(bench=bench, set=st, cond=c1, ref=c2, why=why, pairs=n, diff=est, lo=lo, hi=hi,
                             p=wilcoxon_p(m1, m2, unit)))
    out = pd.DataFrame(rows)
    for st, g in out.groupby("set"):
        out.loc[g.index, "p_holm"] = holm(g.p.tolist())
    return out


def _ci(x: float, lo: float, hi: float) -> str:
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(x) else "—"


def _p(p: float) -> str:
    return "—" if not np.isfinite(p) else f"{p:.2g}"


def family_tables(bench: str) -> list[str]:
    from phase43_paper import LIBERO_FAMILIES, VLB_EXTRA

    rates = pd.read_csv(STATS / bench / "rates.csv")
    comp = pd.read_csv(STATS / bench / "comparisons.csv")
    meta = json.loads((STATS / bench / "stats_meta.json").read_text())
    lines = [f"## {bench} (bootstrap unit: {meta['unit']}; physics-error episodes dropped: "
             f"{meta['error_episodes_dropped']})", "", f"Regions: {REGION_NOTE[bench]}", ""]
    for st in sorted(rates.set.unique()):
        r = rates[rates.set == st].set_index("cond")
        c = comp[comp.set == st].set_index("cond")
        lines += [f"### {bench} · {st} (pairs {int(r.pairs.max())}, units {int(r.units.max())})", "",
                  "| family | cond | B [CI] | norm [CI] | A | none | − base_B [CI] | Holm p |",
                  "|---|---|---|---|---|---|---|---|"]
        for fam in FAMILY_ORDER:
            for cond in LIBERO_FAMILIES[fam] + VLB_EXTRA.get(fam, []):
                if cond not in r.index:
                    continue
                x = r.loc[cond]
                cc = c.loc[cond] if cond in c.index and fam in set(c.loc[[cond]].family) else None
                if isinstance(cc, pd.DataFrame):
                    cc = cc[cc.family == fam].iloc[0]
                diff = _ci(cc["diff"], cc["lo"], cc["hi"]) if cc is not None else "—"
                lines.append(f"| {fam} | {cond} | {_ci(x.B, x.B_lo, x.B_hi)} | {_ci(x.norm, x.norm_lo, x.norm_hi)} | "
                             f"{x.A:.3f} | {x.none:.3f} | {diff} | {_p(cc['p_holm']) if cc is not None else '—'} |")
        lines.append("")
    return lines


def vis_tables() -> list[str]:
    r = pd.read_csv(STATS / "vis_libero" / "rates.csv")
    lines = ["## Visual route: LIBERO closed-loop (twin agentview with the two objects swapped, before the first grasp)",
             "", "B = first grasp of the swapped-in object, A = of the instructed object (pair units, 10,000 draws).",
             "", "| set | cond | pairs | B [CI] | A [CI] | none |", "|---|---|---|---|---|---|"]
    for _, x in r.sort_values(["set", "cond"]).iterrows():
        lines.append(f"| {x.set} | {x.cond} | {x.pairs} | {_ci(x.B, x.B_lo, x.B_hi)} | {_ci(x.A, x.A_lo, x.A_hi)} | "
                     f"{x.none:.3f} |")
    for b in ("calvin", "vlabench"):
        d = json.loads((OUT / "vis_open" / f"{b}_stats.json").read_text())
        lines += ["", f"## Visual route: {b} open-loop (proj 0 = real chunk, 1 = swapped; clusters = {d['cluster']})", "",
                  f"frames {d['frames']} (pairs {d['pairs']}, clusters {d['clusters']}); median ‖a_S − a_T‖ "
                  f"{d['d_median']:.3f} vs noise floor median {d['noise_floor_median']:.3f}; frames above the floor "
                  f"{d['frames_big']}.", "", "| cond | pmed [CI] | wtd [CI] | pmed, frames above floor [CI] |",
                  "|---|---|---|---|"]
        for c, v in d["conds"].items():
            lines.append(f"| {c} | {_ci(v['pmed'], *v['pmed_ci'])} | {_ci(v['wtd'], *v['wtd_ci'])} | "
                         f"{_ci(v['pmed_big'], *v['pmed_big_ci'])} |")
        if "by_task" in d:
            conds = list(d["conds"])
            lines += ["", "Per task (pmed point estimates):", "", "| task | " + " | ".join(conds) + " |",
                      "|---|" + "---|" * len(conds)]
            for t, v in d["by_task"].items():
                lines.append(f"| {t} | " + " | ".join(f"{v[c]:.3f}" for c in conds) + " |")
    return lines + [""]


def main() -> None:
    curves = pd.concat([res_curves(b, ho) for b in ("libero", "calvin", "vlabench") for ho in (False, True)])
    curves.to_csv(STATS / "res_curves.csv", index=False)
    bal = vlb_balanced()
    bal.to_csv(STATS / "vlb_balanced.csv", index=False)
    lines = ["# T105 (phase 43) tables", "", "Generated by phase43_tables.py; CIs 95% two-level bootstrap, 10,000 "
             "draws, seed 105. norm = B / base_B B per pair (pairs with base_B B = 0 left out).", ""]
    lines += ["## Residual curves (E3r; pairs of the ℓs rule, pooled over sets)", "",
              "| bench | split | cond | pairs (units) | B [CI] | ratio to s0_e17 [CI] |", "|---|---|---|---|---|---|"]
    for _, x in curves.iterrows():
        lines.append(f"| {x.bench} | {x.split} | {x.cond} | {x.pairs} ({x.units}) | {_ci(x.B, x.B_lo, x.B_hi)} | "
                     f"{_ci(x.ratio, x.ratio_lo, x.ratio_hi)} |")
    lines += ["", "## VLABench task-balanced mean (stratified scene bootstrap)", "",
              "| cond | tasks | pairs | scenes | B [CI] |", "|---|---|---|---|---|"]
    for _, x in bal.iterrows():
        lines.append(f"| {x.cond} | {x.tasks} | {x.pairs} | {x.scenes} | {_ci(x.B, x.B_lo, x.B_hi)} |")
    lines.append("")
    lines += vis_tables()
    sec = pd.concat([secondary(b) for b in ("libero", "calvin", "vlabench")])
    sec.to_csv(STATS / "secondary.csv", index=False)
    lines += ["## Secondary comparisons (paired; Holm within benchmark × set)", "",
              "| bench | set | cond − ref | why | pairs | diff [CI] | Holm p |", "|---|---|---|---|---|---|---|"]
    for _, x in sec.iterrows():
        lines.append(f"| {x.bench} | {x.set} | {x.cond} − {x.ref} | {x.why} | {x.pairs} | "
                     f"{_ci(x['diff'], x.lo, x.hi)} | {_p(x.p_holm)} |")
    lines.append("")
    for b in ("libero", "calvin", "vlabench"):
        lines += family_tables(b)
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'tables.md'} ({len(lines)} lines), res_curves.csv, vlb_balanced.csv")


if __name__ == "__main__":
    main()
