"""T105 statistics (PROTOCOL.md §3) over an episodes table (one row per episode: pair, cond, set, cls ∈ B/A/other/none).

Per (set, condition):
  B, A, none rates — mean over pairs of the per-pair rate (10 episodes each), with a 95% CI from a two-level
  bootstrap (resample pairs, then episodes within each resampled pair; 10,000 draws, percentile);
  norm — mean over pairs of (pair's B rate) / (pair's base_B B rate), pairs with base_B B = 0 left out (counted);
  null — "no effect" when the B-rate CI upper bound < 0.05 and so is the pooled Clopper–Pearson upper bound (the
  bootstrap interval degenerates to [0, 0] when every episode is 0).
Paired comparisons (condition vs reference, per set): mean per-pair difference with the same two-level bootstrap
(pairs resampled jointly for both conditions), Wilcoxon signed-rank p over pairs, Holm-adjusted within a family.

  python phase43_stats.py --episodes <csv> --out <dir> [--families E1,E2] [--draws 10000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

NULL_BOUND = 0.05
SEED = 105


def pair_matrix(df: pd.DataFrame, cond: str, cls: str) -> dict[str, np.ndarray]:
    """{pair: 0/1 array over its episodes} of outcome cls under cond."""
    d = df[df.cond == cond]
    return {p: (g.cls.values == cls).astype(float) for p, g in d.groupby("pair")}


def boot_mean(m: dict[str, np.ndarray], draws: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean over pairs of per-pair means; two-level bootstrap percentile CI."""
    pairs = list(m)
    if not pairs:
        return (np.nan, np.nan, np.nan)
    est = float(np.mean([m[p].mean() for p in pairs]))
    arrs = [m[p] for p in pairs]
    n = len(arrs)
    out = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        out[i] = np.mean([arrs[j][rng.integers(0, len(arrs[j]), len(arrs[j]))].mean() for j in idx])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi)


def boot_diff(m1: dict[str, np.ndarray], m2: dict[str, np.ndarray], draws: int,
              rng: np.random.Generator) -> tuple[float, float, float, int]:
    """Mean per-pair difference (cond1 − cond2) over the pairs both have; pairs resampled jointly."""
    pairs = sorted(set(m1) & set(m2))
    if not pairs:
        return (np.nan, np.nan, np.nan, 0)
    a = [m1[p] for p in pairs]
    b = [m2[p] for p in pairs]
    est = float(np.mean([x.mean() - y.mean() for x, y in zip(a, b, strict=True)]))
    n = len(pairs)
    out = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        out[i] = np.mean([a[j][rng.integers(0, len(a[j]), len(a[j]))].mean()
                          - b[j][rng.integers(0, len(b[j]), len(b[j]))].mean() for j in idx])
    lo, hi = np.percentile(out, [2.5, 97.5])
    return est, float(lo), float(hi), n


def wilcoxon_p(m1: dict[str, np.ndarray], m2: dict[str, np.ndarray]) -> float:
    from scipy.stats import wilcoxon

    pairs = sorted(set(m1) & set(m2))
    d = np.array([m1[p].mean() - m2[p].mean() for p in pairs])
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def summarize(df: pd.DataFrame, draws: int, families: dict[str, list[str]] | None = None,
              refs: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (set, cond) rates with CIs; paired comparisons vs a reference condition per family."""
    rng = np.random.default_rng(SEED)
    rows = []
    for st, d in df.groupby("set"):
        base_b = pair_matrix(d, "base_B", "B")
        for c in sorted(d.cond.unique()):
            r = dict(set=st, cond=c, pairs=d[d.cond == c].pair.nunique(), eps=int((d.cond == c).sum()))
            for cls in ("B", "A", "none"):
                est, lo, hi = boot_mean(pair_matrix(d, c, cls), draws, rng)
                r |= {cls: est, f"{cls}_lo": lo, f"{cls}_hi": hi}
            mb = pair_matrix(d, c, "B")
            ratios = [mb[p].mean() / base_b[p].mean() for p in mb if p in base_b and base_b[p].mean() > 0]
            r["norm"] = float(np.mean(ratios)) if ratios else np.nan
            r["norm_pairs"] = len(ratios)
            r["norm_dropped"] = sum(1 for p in mb if p in base_b and base_b[p].mean() == 0)
            from scipy.stats import beta

            k, n = int(sum(x.sum() for x in mb.values())), int(sum(len(x) for x in mb.values()))
            r["B_hi_cp"] = float(beta.ppf(0.975, k + 1, n - k)) if n and k < n else 1.0  # Clopper–Pearson, pooled
            r["null"] = bool(r["B_hi"] < NULL_BOUND and r["B_hi_cp"] < NULL_BOUND)  # bootstrap degenerates at 0
            rows.append(r)
    rates = pd.DataFrame(rows)
    comp = []
    for fam, conds in (families or {}).items():
        ref = (refs or {}).get(fam, "base_B")
        for st, d in df.groupby("set"):
            mref = pair_matrix(d, ref, "B")
            block = []
            for c in conds:
                if c == ref or c not in set(d.cond):
                    continue
                mc = pair_matrix(d, c, "B")
                est, lo, hi, n = boot_diff(mc, mref, draws, rng)
                block.append(dict(family=fam, set=st, cond=c, ref=ref, diff=est, lo=lo, hi=hi, pairs=n,
                                  p=wilcoxon_p(mc, mref)))
            for b, pa in zip(block, holm([b["p"] for b in block]), strict=True):
                b["p_holm"] = pa
            comp += block
    return rates, pd.DataFrame(comp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--families", default="")
    a = ap.parse_args()
    from phase43_paper import LIBERO_FAMILIES

    df = pd.read_csv(a.episodes)
    fams = {f: LIBERO_FAMILIES[f] for f in a.families.split(",") if f}
    rates, comp = summarize(df, a.draws, fams)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rates.to_csv(out / "rates.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(rates.round(3).to_string())
        if len(comp):
            print(comp.round(4).to_string())
    (out / "stats_meta.json").write_text(json.dumps(dict(draws=a.draws, seed=SEED, null_bound=NULL_BOUND)))


if __name__ == "__main__":
    main()
