"""T110 (phase 48) report tables from the finished runs (PROTOCOL.md §3; README numbers come from here).

  python phase48_tables.py     # -> <OUT>/tables.md, <OUT>/<model>/stats/{res_curves,secondary}.csv, <OUT>/overlap.csv

1. Reproduction: every suite × 10 tasks × 50 init (run_eval C0, seed 7) with a Wilson 95% interval, next to the
   reported numbers of PROTOCOL §1.
2. Pairs: candidates / follow / selected per set, and the overlap with π0.5's T105 LIBERO follow set (106 pairs).
3. Residual curves (E3r): main split (init 10–19) and held-out (20–29) B rates of the equal-length pairs the ℓs rule
   used (pooled over sets, as res_plan), with CIs and the ratio to the s0 / end condition (ratio CI from the same
   draws, pairs resampled jointly across conditions), as phase43_tables.res_curves. ℓe = the smallest e with held-out
   B(sℓs, e) ≥ 0.8 × held-out B(s0, end) (PROTOCOL §5).
4. Secondary comparisons (the README marks them as such): E3 conditions against the condition with the same
   read set of the action generator — GR00T frz_W* → vl_wrist, frzT_img / openT_img → vl_img; MolmoAct2
   frzT_post / openT_post → kv_post (PROTOCOL names base_B as the reference; as T105's secondary table). Paired
   two-level bootstrap, Wilcoxon on pair means, Holm within each (model, set).
5. Per model and set: every condition's B rate [CI], normalized effect [CI], A and none, and the paired difference vs
   base_B with its Holm p (phase48_paper stats → <model>/stats/rates.csv · comparisons.csv).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase48_paper as pp  # noqa: E402  (also puts phase43 on sys.path)
from phase43_stats import SEED, _resampled, _unit_index, boot_diff, holm, pair_matrix, wilcoxon_p  # noqa: E402
from phase48_models import MODELS, OUT, SUITES, candidates  # noqa: E402

DRAWS = 10000
REPORTED = {  # PROTOCOL §1 (2026-12-31): (successes, trials) where counts are given, else the percentage
    "groot": {"libero_spatial": (195, 200), "libero_goal": (195, 200), "libero_object": (197, 200),
              "libero_10": (189, 200)},
    "molmoact2": {"libero_spatial": 97.8, "libero_goal": 97.8, "libero_object": 100.0, "libero_10": 93.2},
}
SOURCE = {"groot": "Isaac-GR00T examples/LIBERO/README.md (counts)", "molmoact2": "arXiv 2605.02881 Table 8"}
SECONDARY = {
    "groot": [(c, "vl_wrist") for c in ("frz_WA", "frz_WT", "frz_AT")]
    + [(f"{k}_img_V{v}", "vl_img") for k in ("frzT", "openT") for v in range(pp.GROOT_VL)],
    "molmoact2": [(f"{k}_post_{w}", "kv_post") for k in ("frzT", "openT") for w in pp.MOLMO_W],
}


def _ci(x: float, lo: float, hi: float, f: str = ".3f") -> str:
    return f"{x:{f}} [{lo:{f}}, {hi:{f}}]" if np.isfinite(x) else "—"


def _p(p: float) -> str:
    return "—" if not np.isfinite(p) else f"{p:.2g}"


def wilson(k: int, n: int) -> tuple[float, float]:
    z = 1.959964
    c, h = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return c - h, c + h


def repro() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        r = pd.read_csv(OUT / m / "repro_episodes.csv")
        for s in SUITES:
            d = r[r.suite == s]
            k, n = int(d.success.sum()), len(d)
            lo, hi = wilson(k, n)
            rep = REPORTED[m][s]
            rows.append(dict(model=m, suite=s, ok=k, n=n, rate=k / n, lo=lo, hi=hi,
                             reported=rep[0] / rep[1] if isinstance(rep, tuple) else rep / 100,
                             reported_n=rep[1] if isinstance(rep, tuple) else np.nan))
    return pd.DataFrame(rows)


def pi05_follow() -> dict[str, str]:
    """T105's LIBERO follow pairs {id: set} (phase43_paper.libero_pairs, as phase47_closed.pairs)."""
    from phase43_paper import LONG_ROOT, libero_pairs

    return {p["id"]: p["set"] for p in libero_pairs("class:follow") + libero_pairs("class:follow", LONG_ROOT)}


def overlap() -> pd.DataFrame:
    pi = pi05_follow()
    cset = {c["id"]: c["set"] for c in candidates()}
    rows = []
    for m in MODELS:
        sel = {p["id"] for p in pp.selected_pairs(m)}
        sp = pd.read_csv(OUT / m / "select_pairs.csv").set_index("id")
        for st in ("train", "compose", "object", "long_nat", "long_90"):
            ids = [i for i, s in cset.items() if s == st]
            fol = {i for i in ids if i in sp.index and sp.loc[i, "pair_class"] == "follow"}
            s_ids = sel & set(ids)
            p_ids = {i for i in ids if i in pi}
            rows.append(dict(model=m, set=st, candidates=len(ids), follow=len(fol), selected=len(s_ids),
                             pi05_follow=len(p_ids), follow_both=len(fol & p_ids), selected_in_pi05=len(s_ids & p_ids),
                             selected_not_pi05=",".join(sorted(s_ids - p_ids))))
    return pd.DataFrame(rows)


def res_curves(m: str) -> tuple[pd.DataFrame, dict]:
    plan = pp.res_plan(m)
    assert plan is not None and plan["ls"] is not None, plan
    df = pd.read_csv(OUT / m / "paper_episodes.csv")
    pairs = sorted(plan["pairs"])
    end = pp.scan_name(m, 0)
    ls = plan["ls"]
    out = []
    ell_e = None
    for split in ("paper", "res_ho"):
        d = df[(df.split == split) & df.pair.isin(pairs)]
        conds = [c for c in d.cond.unique() if split == "res_ho" or c.startswith("res_instr_") or c == "base_B"]
        conds = sorted(conds, key=lambda c: (c != "base_B", c))
        u = _unit_index(pairs, "pair")
        rng = np.random.default_rng(SEED)
        pick = u[rng.integers(0, len(u), (DRAWS, len(u)))]
        est, boot = {}, {}
        for c in conds:
            g = d[d.cond == c].assign(b=lambda x: (x.cls == "B").astype(float)).groupby("pair").b
            k, n = g.sum().loc[pairs].to_numpy(), g.size().loc[pairs].to_numpy()
            est[c] = float(np.mean(k / n))
            boot[c] = _resampled(k, n, pick, rng)
        ref, bref = est[end], boot[end]
        for c in conds:
            ratio = np.where(bref > 0, boot[c] / np.where(bref > 0, bref, 1), np.nan)
            lo, hi = np.percentile(boot[c], [2.5, 97.5])
            rlo, rhi = np.nanpercentile(ratio, [2.5, 97.5]) if np.isfinite(ratio).any() else (np.nan, np.nan)
            out.append(dict(model=m, split="main" if split == "paper" else "heldout", cond=c, pairs=len(pairs), B=est[c],
                            B_lo=lo, B_hi=hi, ratio=est[c] / ref if ref > 0 else np.nan, ratio_lo=rlo, ratio_hi=rhi,
                            ell_s=ls))
        if split == "res_ho":
            es = [e for e in pp.HO_E[m] if e >= ls and pp.scan_name(m, ls, e) in est]
            ok = [e for e in es if est[pp.scan_name(m, ls, e)] >= 0.8 * est[end]]
            ell_e = min(ok) if ok else None
    t = pd.DataFrame(out)
    t["ell_e"] = ell_e
    return t, dict(plan, ell_e=ell_e, end=end)


def secondary(m: str) -> pd.DataFrame:
    df = pd.read_csv(OUT / m / "paper_episodes.csv")
    df = df[df.split == "paper"]
    rng = np.random.default_rng(SEED)
    rows = []
    for st in sorted(df.set.unique()):
        d = df[df.set == st]
        for c1, c2 in SECONDARY[m]:
            m1, m2 = pair_matrix(d, c1, "B"), pair_matrix(d, c2, "B")
            if not (set(m1) & set(m2)):
                continue
            est, lo, hi, n = boot_diff(m1, m2, DRAWS, rng, "pair")
            rows.append(dict(model=m, set=st, cond=c1, ref=c2, pairs=n, diff=est, lo=lo, hi=hi,
                             p=wilcoxon_p(m1, m2, "pair")))
    out = pd.DataFrame(rows)
    for _st, g in out.groupby("set"):
        out.loc[g.index, "p_holm"] = holm(g.p.tolist())
    return out


def family_tables(m: str) -> list[str]:
    rates = pd.read_csv(OUT / m / "stats" / "rates.csv")
    comp = pd.read_csv(OUT / m / "stats" / "comparisons.csv")
    lines = [f"## {m}: every condition (pair units)", ""]
    for st in sorted(rates.set.unique()):
        r = rates[rates.set == st].set_index("cond")
        c = comp[comp.set == st].set_index("cond")
        lines += [f"### {m} · {st} (pairs {int(r.pairs.max())})", "",
                  "| family | cond | pairs | B [CI] | norm [CI] | A | none | − base_B [CI] | Holm p |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for fam in pp.ORDER:
            for cond in pp.FAMILIES[m].get(fam, []):
                if cond not in r.index:
                    continue
                x = r.loc[cond]
                cc = c.loc[cond] if cond in c.index else None
                diff = _ci(cc["diff"], cc["lo"], cc["hi"]) if cc is not None else "—"
                lines.append(f"| {fam} | {cond} | {int(x.pairs)} | {_ci(x.B, x.B_lo, x.B_hi)} | "
                             f"{_ci(x.norm, x.norm_lo, x.norm_hi)} | {x.A:.3f} | {x.none:.3f} | {diff} | "
                             f"{_p(cc['p_holm']) if cc is not None else '—'} |")
        lines.append("")
    return lines


def main() -> None:
    lines = ["# T110 (phase 48) tables", "", "Generated by phase48_tables.py; CIs 95% two-level bootstrap (pairs, then "
             "episodes), 10,000 draws, seed 105. norm = B / base_B B per pair (pairs with base_B B = 0 left out).", ""]
    rp = repro()
    rp.to_csv(OUT / "repro.csv", index=False)
    lines += ["## Reproduction (10 tasks × 50 init per suite, own instruction, seed 7)", "",
              "| model | suite | ours (Wilson 95%) | reported | source |", "|---|---|---|---|---|"]
    for _, x in rp.iterrows():
        rep = f"{x.reported:.3f}" + (f" ({int(round(x.reported * x.reported_n))}/{int(x.reported_n)})"
                                     if np.isfinite(x.reported_n) else "")
        lines.append(f"| {x.model} | {x.suite} | {x.ok}/{x.n} = {_ci(x.rate, x.lo, x.hi)} | {rep} | {SOURCE[x.model]} |")
    for m in MODELS:
        d = rp[rp.model == m]
        lines.append(f"| {m} | mean of 4 | {d.rate.mean():.3f} | {d.reported.mean():.3f} | |")
    ov = overlap()
    ov.to_csv(OUT / "overlap.csv", index=False)
    lines += ["", "## Pairs and overlap with π0.5 (T105 LIBERO follow, 106)", "",
              "| model | set | candidates | follow | selected | π0.5 follow | follow in both | selected ∩ π0.5 | "
              "selected, not π0.5 follow |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in ov.iterrows():
        lines.append(f"| {x.model} | {x.set} | {x.candidates} | {x.follow} | {x.selected} | {x.pi05_follow} | "
                     f"{x.follow_both} | {x.selected_in_pi05} | {x.selected_not_pi05 or '—'} |")
    lines += ["", "## Residual curves (E3r; equal-length pairs of the ℓs rule, pooled over sets)", "",
              "| model | split | cond | pairs | B [CI] | ratio to s0 / end [CI] |", "|---|---|---|---|---|---|"]
    plans = {}
    for m in MODELS:
        t, plan = res_curves(m)
        plans[m] = plan
        t.to_csv(OUT / m / "stats" / "res_curves.csv", index=False)
        for _, x in t.iterrows():
            lines.append(f"| {m} | {x.split} | {x.cond} | {x.pairs} | {_ci(x.B, x.B_lo, x.B_hi)} | "
                         f"{_ci(x.ratio, x.ratio_lo, x.ratio_hi)} |")
    lines.append("")
    for m, p in plans.items():
        lines.append(f"- {m}: ℓs = {p['ls']} (main s0 {p['b0']:.3f}), ℓe = {p['ell_e']} "
                     f"({'no e-scan' if m == 'groot' and p['ls'] == 16 else 'held-out e-scan'}).")
    lines += ["", "## Secondary comparisons: E3 vs the condition with the same read set (paired; Holm within model × set)",
              "", "| model | set | cond − ref | pairs | diff [CI] | Holm p |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        sec = secondary(m)
        sec.to_csv(OUT / m / "stats" / "secondary.csv", index=False)
        for _, x in sec.iterrows():
            lines.append(f"| {m} | {x.set} | {x.cond} − {x.ref} | {x.pairs} | {_ci(x['diff'], x.lo, x.hi)} | "
                         f"{_p(x.p_holm)} |")
    lines.append("")
    for m in MODELS:
        lines += family_tables(m)
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")
    (OUT / "res_plans.json").write_text(json.dumps(plans, indent=1, default=str))
    print(f"wrote {OUT / 'tables.md'} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
